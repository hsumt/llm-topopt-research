"""The process-flow view model: a formulation's trace, approval and run as flowchart nodes and edges.

Each node carries what the flow drawer shows: a short description with code citations
(ABOUT, resolved by citations.py), the recorded items and the rules that decided them,
model prompts and replies, and run results.
"""
import base64
import io
import json
from pathlib import Path

from project.agents import prompts
from project.evidence import trace
from project.formulation.validation import MAX_QUESTIONS
from project.services import formulations as api
from project.services import runs as run_api
from project.ui import citations


RULES = {
    "assess.merge_patch_load": "Load area and load distribution are one decision, so their two questions were merged.",
    "assess.cap_questions_4": f"The code check asks at most {MAX_QUESTIONS} questions per round.",
    "merge.drop_solver_prefix": "The reviewer used a key reserved for code checks; code issues come only from the code check.",
    "merge.relabel_material_data": "A named material's missing constants are source data, not an engineering decision.",
    "merge.dedupe_question_key": "A question with this key is already being asked.",
    "merge.q_requires_decision_link": "Reviewer questions are asked only when they resolve a blocking decision.",
    "merge.cap_4": f"At most {MAX_QUESTIONS} questions are shown per round; code-check questions come first.",
    "ui.blocking_only": "Only blocking items are shown to the engineer.",
    "ui.questions_needs_input_only": "Questions are shown only while the formulation needs input.",
    "ui.failed_shows_failure_only": "After a failure, only the failure and the retry are shown.",
    "apply.atomic": "Edits apply all or nothing; another edit in the set was invalid.",
    "apply.path_exists": "The edit points at a field that does not exist.",
    "apply.index_bounds": "The edit points at a list position that does not exist.",
    "apply.new_key_value_maps_only": "New keys are allowed only in geometry parameters and material properties.",
    "apply.revalidate": "The edited specification failed validation.",
    "apply.empty_path": "The edit has no target path.",
}


def _rule_text(rule: str | None) -> str | None:
    if not rule:
        return None
    if rule.startswith("assess.") and "@" in rule:
        return f"Code check rule at {rule.split('@')[1]}."
    return RULES.get(rule)


def _convergence_png(info: dict) -> str | None:
    """Convergence history as a small base64 PNG for the flow drawer."""
    rows = info.get("history") or []
    if not rows:
        return None
    from matplotlib.figure import Figure
    config = info.get("config") or {}
    figure = Figure(figsize=(5.2, 4.2), dpi=96)
    axes = figure.subplots(3, 1, sharex=True)
    it = [r["iteration"] for r in rows]
    axes[0].plot(it, [r["volume_fraction"] for r in rows], color="#0b6bcb")
    if config.get("volume_fraction"):
        axes[0].axhline(config["volume_fraction"], color="#c62828", linestyle="--", linewidth=1)
    axes[0].set_ylabel("volume")
    axes[1].plot(it, [r["compliance"] for r in rows], color="#6d4fc2")
    axes[1].set_ylabel("compliance")
    axes[2].plot(it, [r["stress_pnorm_pa"] / 1e6 for r in rows], color="#b7791f")
    if config.get("stress_limit_pa"):
        axes[2].axhline(config["stress_limit_pa"] / 1e6, color="#c62828", linestyle="--", linewidth=1)
    axes[2].set_ylabel("p-norm MPa")
    axes[2].set_xlabel("iteration")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _items(node: dict) -> list[dict]:
    return [{k: item.get(k) for k in ("type", "key", "text", "kind", "origin", "fate", "fate_rule", "rule",
                                      "why", "detail")}
            | {"rule_text": _rule_text(item.get("fate_rule") or item.get("rule")),
               "rule_cite": citations.rule(item.get("fate_rule") or item.get("rule"))} for item in node.get("items", [])]


def _blob_text(folder, ref) -> str | None:
    data = trace.read_blob(folder, ref)
    if data is None:
        return None
    return data["text"] if isinstance(data, dict) and set(data) == {"text"} else json.dumps(data, indent=2)


# Step descriptions for the flow drawer: (summary, summary anchor, [(bullet, anchor), ...]).
# Anchors are resolved by project/ui/citations.py into the code that implements each claim.
ABOUT = {
    "Design brief": ("What the engineer asked for, in their own words.", "project.services.formulations:start_formulation", [
        ("Free text plus optional references and conventions; empty outline headings are dropped.", "project.services.formulations:clean_brief"),
        ("Stored once and never changed; every later value must trace back to it or to an answer.", "project.services.formulations:start_formulation"),
    ]),
    "Parse brief": ("A model turns the brief into a structured specification.", "project.agents.client:parse_problem", [
        ("Prompt parts: Parse rules and the Solver contract (hover the chips).", "project/agents/prompts.py#\"parse\": ((\"Parse rules\""),
        ("Records only what is stated; anything unstated stays empty.", "project/agents/prompts.py#Leave every decision missing"),
        ("The reply must match the ProblemSpec schema or the step fails.", "project.agents.client:_validate_response"),
    ]),
    "Parsed?": ("Code checks that the model returned a schema-valid specification.", "project.formulation.workflow:start_session", [
        ("YES: the specification is stored as version 0.", "project/formulation/workflow.py#trace.parsed(spec)"),
        ("NO: the failure is recorded and the engineer can retry.", "project.formulation.workflow:_failed"),
    ]),
    "Specification": ("The structured problem at this point in the formulation.", "project.formulation.models:ProblemSpec", [
        ("Geometry, material, supports, loads, objective and constraints.", "project.formulation.models:ProblemSpec"),
        ("Version 0 comes from the parse; later versions come from applied edits.", "project.formulation.workflow:apply_resolution"),
    ]),
    "Code check": ("Deterministic rules compare the specification with what the connected solver can run.", "project.formulation.validation:assess_spec", [
        ("Each rule raises a decision, data or unsupported item, tagged with its rule id.", "project/formulation/validation.py#def add(key, field, description"),
        (f"Decisions get fixed question templates; at most {MAX_QUESTIONS} questions per round.", "project/formulation/validation.py#\"assess.cap_questions_4\""),
        ("The solver configuration is built only when nothing blocks.", "project/formulation/validation.py#config = Structural2DConfig.from_dict(config_values)"),
    ]),
    "Reviewer": ("A model looks for engineering decisions the code check cannot see.", "project.agents.client:review_problem", [
        ("Prompt parts: Review rules and Issue kinds (hover the chips).", "project/agents/prompts.py#\"review\": ((\"Review rules\""),
        ("Sees the code's issues and how many question slots are free.", "project.formulation.workflow:_code_check"),
        ("Cannot mark anything unsupported; its items are merged, not trusted.", "project/agents/prompts.py#Do not use \"unsupported\""),
    ]),
    "Merge": ("Code combines the code check and the reviewer into one review.", "project.formulation.validation:combine_review", [
        ("Code issues always survive; reviewer items with code keys are dropped.", "project/formulation/validation.py#\"merge.drop_solver_prefix\""),
        ("A named material's missing constants become data, not decisions.", "project/formulation/validation.py#\"merge.relabel_material_data\""),
        ("Reviewer questions need a blocking decision and a free slot (max 4).", "project/formulation/validation.py#\"merge.q_requires_decision_link\""),
    ]),
    "Review": ("The blocking items after the merge.", "project.services.formulations:precheck", [
        ("Blockers are grouped as decisions, missing data or unsupported.", "project.services.formulations:precheck"),
        ("Non-blocking observations are hidden from the engineer.", "project/services/formulations.py#\"ui.blocking_only\""),
    ]),
    "Ready to try?": ("Can the connected solver run this exact specification?", "project.formulation.workflow:ready_to_try", [
        ("YES only when no blocking item remains and the solver configuration builds.", "project.formulation.workflow:ready_to_try"),
        ("NO: the open questions go to the engineer.", "project/services/formulations.py#\"ui.questions_needs_input_only\""),
    ]),
    "Questions shown": ("What the engineer is asked this round.", "project.services.formulations:_record_present", [
        ("Code-check questions come first, then reviewer questions.", "project/formulation/validation.py#questions = list(assessment.questions)"),
        ("No model call happens here; this is the merge's output.", "project.services.formulations:_record_present"),
        ("Example answers are illustrations only and are never applied by themselves.", "project/agents/prompts.py#example_answer texts are illustrations"),
    ]),
    "Engineer answers": ("The engineer's answers, recorded verbatim.", "project.services.formulations:answer", [
        ("Notes whether an example answer or an 'Other' choice was used.", "project.services.formulations:_record_answers"),
    ]),
    "Resolve answers": ("A model turns the answers into edits to the specification.", "project.agents.client:resolve_answers", [
        ("Prompt parts: Resolve rules and the Solver contract (hover the chips).", "project/agents/prompts.py#\"resolve\": ((\"Resolve rules\""),
        ("Edits are proposals: paths and values that code checks next.", "project/agents/prompts.py#proposal; code applies and checks it"),
    ]),
    "Edits valid?": ("Code applies the edits all or nothing and revalidates the specification.", "project.formulation.workflow:apply_resolution", [
        ("Paths must exist; new keys only in geometry parameters and material properties.", "project.formulation.workflow:_apply"),
        ("YES: a new specification version. NO: the edits are rejected and kept for review.", "project/formulation/workflow.py#trace.applied(session.spec, resolution, None, error)"),
    ]),
    "Edits rejected": ("The proposed edits could not be applied.", "project/formulation/workflow.py#trace.applied(session.spec, resolution, None, error)", [
        ("The engineer's answers are kept; retry asks the model again.", "project/formulation/workflow.py#\"pending_answers\": dict(answers)"),
    ]),
    "Load benchmark": ("A documented benchmark specification; no model call.", "project.formulation.validation:reference_spec", [
        ("Every input is stated in the benchmark.", "project.solver.structural2d.config:reference_config"),
    ]),
    "Approval": ("The engineer approves the exact plan.", "project.services.runs:approve", [
        ("The plan hash covers the specification, block config, solver inputs and budget.", "project.services.runs:plan_entry"),
        ("Changing anything afterwards needs a new approval.", "project/services/runs.py#changed after it was shown"),
    ]),
    "Approval record": ("The stored record of what was approved.", "project/services/runs.py#\"approver\": approver, \"approved_at\": storage.utc_now()", [
        ("Specification, block config, solver inputs, budget and plan hash.", "project/services/runs.py#\"plan\": {\"spec\": e.spec"),
    ]),
    "Run": ("The solver runs the approved plan.", "project.services.execution:_worker", [
        ("2D plane-stress level-set optimization (DOLFINx + ParaLeSTO), ported from mfrto.", "project.solver.structural2d.main:run"),
        ("The worker re-checks the approval before starting the solver.", "project/services/execution.py#raise _ApprovalMismatch()"),
        ("Reaching the iteration budget does not establish convergence.", "project/solver/structural2d/main.py#\"convergence\": \"not assessed\""),
    ]),
    "ParaView render": ("ParaView renders the run's element densities as part of the run.", "project.services.execution:_render_paraview", [
        ("Reads states/density.xdmf as cell data: one value per element.", "project/solver/structural2d/render_paraview.py#Xdmf3ReaderS(FileName"),
        ("Draws one cube per element with material; no interpolation or smoothing.", "project/solver/structural2d/render_paraview.py#cubes = Glyph(Input=centers"),
        ("Frames every 50 iterations and the final design, saved under paraview/.", "project/solver/structural2d/render_paraview.py#range(50, last, 50)"),
    ]),
    "Results": ("What the run produced.", "project/solver/structural2d/main.py#\"last_evaluated_design\": last_metrics", [
        ("Final volume fraction, compliance and stress p-norm.", "project/solver/structural2d/main.py#last_metrics = {\"iteration\""),
        ("The final design is viewable in 3D on the formulation page.", "project.services.runs:run_info"),
    ]),
}


def _about(label: str) -> dict | None:
    key = next((k for k in ABOUT if label == k or label.startswith(k)), None)
    if key is None and label.startswith("Failed"):
        return {"text": "A step failed. The reason is recorded with a controlled error code.",
                "cite": citations.cite("project.formulation.workflow:_failed"),
                "points": [{"text": "Nothing was sent to the solver.", "cite": citations.cite("project.formulation.workflow:ready_to_try")},
                           {"text": "The engineer can retry the failed step.", "cite": citations.cite("project.formulation.workflow:retry_failure")}]}
    if key is None:
        return None
    text, anchor, points = ABOUT[key]
    return {"text": text, "cite": citations.cite(anchor),
            "points": [{"text": point, "cite": citations.cite(point_anchor)} for point, point_anchor in points]}


def flow(fid: str) -> dict:
    """The formulation's process as flowchart nodes and edges: the pre-solve steps from its trace,
    then approval, run, render and results from the approval record and run folder.

    Shapes: process (a step that does work), data (inputs and specifications), document
    (tagged review), decision (diamond), folder (stored record). Positions are grid cells.
    """
    formulation = api.get(fid)
    if formulation is None:
        return {"nodes": [], "edges": []}
    folder = api._dir(fid)
    nodes, edges, placed = [], [], {}
    nodes_in_trace = [n for n in trace.read(folder) if not n.get("interim")]

    def add(key, shape, label, col, row, actor, detail, status="ok", sub=None):
        # Boxes are up to 150 px wide in 190 px columns and up to 92 px tall in 150 px rows,
        # so anything closer than one column and half a row would overlap.
        while any(abs(c - col) < 1 and abs(r - row) < 0.5 for c, r in placed.values()):
            row += 0.55
        placed[key] = (col, row)
        nodes.append({"id": key, "shape": shape, "label": label, "sub": sub, "col": col, "row": row,
                      "actor": actor, "status": status, "order": len(nodes),
                      "detail": {**detail, "about": _about(label)}})
        return key

    def link(a, b, label=None, dashed=False, exit=None):
        if a and b:
            edges.append({"from": a, "to": b, "label": label, "dashed": dashed, "exit": exit})

    def model_detail(node):
        model = node.get("model") or {}
        same = (node.get("actor") or {}).get("version") == trace.source_version()
        parts = prompts.PARTS.get(trace.MODEL_STEPS.get(node["step"]), ())
        return {"actor": "model", "model": model.get("model"), "cache_hit": model.get("cache_hit"),
                "tokens": model.get("tokens"), "latency_ms": node.get("latency_ms"),
                "prompts": [{"name": name, "text": text.strip()} for name, text in parts],
                "prompt_note": None if same else "This step ran with an earlier version of the prompts; "
                                                 "the text shown is the current version.",
                "payload": _blob_text(folder, node["in"].get("payload")),
                "reply": _blob_text(folder, node["out"].get("reply")),
                "items": _items(node), "claimed_resolved": node.get("claimed_resolved")}

    prev = add("brief", "data", "Design brief", 0, 0, "engineer",
               {"text": formulation.brief, "context": formulation.context})
    spec_version, spec_ref = 0, None
    ready = assess_ref = critic_ref = None
    for node in nodes_in_trace:
        step, r = node["step"], node["round"]
        base = 2 * r
        if step == "parse":
            p = add(node["id"], "process", "Parse brief", 1, base, "model", model_detail(node), sub="model")
            link(prev, p)
            d = add(node["id"] + ":ok", "decision", "Parsed?", 2, base, "code", {"text": "Did the model return a valid specification?"})
            link(p, d)
            s = add(node["id"] + ":spec", "data", "Specification v0", 3, base, "model",
                    {"spec": _blob_text(folder, node["out"].get("spec"))})
            link(d, s, "YES")
            prev = spec_ref = s
        elif step == "benchmark":
            p = add(node["id"], "process", "Load benchmark", 1, base, "code", {"text": f"Benchmark {node.get('benchmark_id')}: every input documented; no model call."})
            link(prev, p)
            s = add(node["id"] + ":spec", "data", "Specification v0", 3, base, "code", {"spec": _blob_text(folder, node["out"].get("spec"))})
            link(p, s)
            prev = spec_ref = s
        elif step == "assess":
            # The code check and the reviewer both read the spec and both feed the merge.
            assess_ref = add(node["id"], "process", "Code check", 4.5, base - 0.45, "code",
                             {"actor": "code", "items": _items(node), "config_built": node.get("config_built")}, sub="rules")
            link(spec_ref or prev, assess_ref)
        elif step == "critic":
            critic_ref = add(node["id"], "process", "Reviewer", 4.5, base + 0.45, "model", model_detail(node), sub="model")
            link(spec_ref or prev, critic_ref)
        elif step == "merge":
            m = add(node["id"], "process", "Merge", 6, base, "code",
                    {"actor": "code", "items": _items(node), "resolved_check": node.get("resolved_check")}, sub="rules")
            link(assess_ref, m)
            link(critic_ref, m)
            prev, critic_ref = m, None
        elif step == "present":
            shown = [i for i in node.get("items", []) if i.get("fate") == "shown"]
            questions = [i for i in shown if i["type"] == "question"]
            doc = add(node["id"], "document", "Review", 7, base, "code",
                      {"items": _items(node), "state": node.get("state")},
                      sub=f"{len(shown) - len(questions)} blockers · {len(questions)} questions")
            link(prev, doc)
            ready = add(node["id"] + ":ready", "decision", "Ready to try?", 8, base, "code",
                        {"text": f"State after this round: {node.get('state')}."})
            link(doc, ready)
            prev = ready
            if questions:
                from_code = sum(1 for i in questions if i.get("origin") == "code")
                q = add(node["id"] + ":questions", "document", "Questions shown", 8, base + 1, "code",
                        {"items": _items({"items": questions})},
                        sub=f"{from_code} code · {len(questions) - from_code} reviewer")
                link(ready, q, "NO")
                prev = q
        elif step == "answer":
            a = add(node["id"], "data", "Engineer answers", 7, base + 1, "engineer", {"items": _items(node)})
            link(prev, a)
            prev = a
        elif step == "resolve":
            res = add(node["id"], "process", "Resolve answers", 6, base + 1, "model", model_detail(node), sub="model")
            link(prev, res)
            prev = res
        elif step == "apply":
            ok = node["status"] == "ok"
            d = add(node["id"], "decision", "Edits valid?", 5, base + 1, "code", {"items": _items(node)})
            link(prev, d)
            if ok:
                spec_version += 1
                s = add(node["id"] + ":spec", "data", f"Specification v{spec_version}", 3, base + 2, "code",
                        {"spec": _blob_text(folder, node["out"].get("spec"))})
                link(d, s, "YES", exit="left")
                prev = spec_ref = s
            else:
                bad = add(node["id"] + ":rejected", "process", "Edits rejected", 4, base + 1, "code",
                          {"items": _items(node), "rejected": _blob_text(folder, node["out"].get("rejected"))}, status="failed")
                link(d, bad, "NO")
                prev = bad
        elif step == "failure":
            f = add(node["id"], "process", f"Failed: {node.get('failure_code')}", placed.get(prev, (1, base))[0],
                    placed.get(prev, (1, base))[1] + 0.55, "code",
                    {"text": f"Stage {node.get('stage')} failed with {node.get('failure_code')} "
                             f"({node.get('request_state')}). The engineer can retry.",
                     "reply": _blob_text(folder, (node.get("out") or {}).get("reply"))}, status="failed")
            link(prev, f, "error", dashed=True)
            prev = f
    if formulation.approval_id and ready:
        record = run_api.get_approval(formulation.approval_id)
        entry = next((e for e in record.entries if e.fid == fid), None) if record else None
        _, row = placed[ready]
        a = add("approval", "process", "Approval", 9, row, "engineer",
                {"text": f"Approved by {record.approver} at {record.approved_at}." if record else None}, sub="engineer")
        link(ready, a, "YES")
        f = add("record", "folder", "Approval record", 10, row, "code",
                {"plan_hash": entry.plan_hash if entry else None,
                 "block_config": entry.block_config if entry else None,
                 "solver_inputs": entry.solver_inputs if entry else None, "budget": entry.budget if entry else None})
        link(a, f)
        info = run_api.run_info(fid)
        if info is not None and info["pending"]:
            info = None   # that run belongs to an earlier approval
        if info is None:
            run = add("run", "process", "Run", 11, row, "code",
                      {"text": "Not started yet. Run the approved plan from the formulation page."}, status="pending",
                      sub="not started")
            link(f, run, dashed=True)
        else:
            done = len(info["history"])
            state = info["state"]
            run = add("run", "process", "Run", 11, row, "code",
                      {"text": f"Run {info['run']}: {state}." + (f" {info['reason']}" if info.get("reason") else ""),
                       "metrics": (info["summary"] or {}).get("level_set") or {},
                       "history_tail": info["history"][-5:], "solver_inputs": info["config"]},
                      status="failed" if state in ("failed", "interrupted") else "ok" if state == "completed" else "pending",
                      sub=f"{state} · {done} it")
            link(f, run)
            render = None
            pv = info["paraview"]
            if pv["frames"] or (pv["status"] or {}).get("state"):
                final = pv["frames"][-1]["path"] if pv["frames"] else None
                image = ("data:image/png;base64," + base64.b64encode(Path(final).read_bytes()).decode()) if final else None
                render = add("paraview", "process", "ParaView render", 12, row, "code",
                             {"text": f"Rendered by ParaView (pvbatch) from the run's cell-data density: "
                                      f"{len(pv['frames'])} frames, one cube per element, no smoothing.",
                              "metrics": pv["status"] or {}, "image": image},
                             status="ok" if pv["frames"] else "failed", sub=f"{len(pv['frames'])} frames")
                link(run, render)
            if info["summary"]:
                last = (info["summary"] or {}).get("last_evaluated_design") or {}
                results = add("results", "data", "Results", 13 if render else 12, row, "code",
                              {"metrics": last, "summary_notes": info["summary"].get("notes"),
                               "image": _convergence_png(info)},
                              sub=f"vf {last.get('volume_fraction', 0):.3f} · C {last.get('compliance', 0):.3g}")
                link(render or run, results)
    return {"nodes": nodes, "edges": edges, "title": formulation.title, "origin": formulation.origin,
            "state": formulation.state}
