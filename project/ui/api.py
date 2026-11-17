"""The module the UI pages call for formulations, approvals and runs.

It owns formulation storage and the background formulation steps (threads inside the
Streamlit process), the pre-solve check, approvals, and launching an approved plan and
reading its run. The process-flow view model is project.ui.flow_model. Pages import nothing
from project/ outside project.ui.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import logging
import re
import threading
import uuid
import zipfile
from pathlib import Path

from project import execution, storage, trace
from project.ai import MODEL   # re-exported for the pages, like EXAMPLES and the constants below
from project.drawing import geometry_preview, problem_graph
from project.examples import EXAMPLES
from project.execution import ARTIFACTS, MAX_ITERATIONS, MAX_RANKS, run_plan
from project.lbracket import (DOMAIN, LOAD_REGION, REFERENCE_REGION, SUPPORT_COMPONENTS, SUPPORT_REGION, assess_spec,
                              combine_review, reference_spec)
from project.models import Review, Session
from project.spec_normalization import normalize_spec, source_alignment_issues
from project.solver.lbracket2d.config import LBracket2DConfig, reference_config
from project.solver.lbracket2d.config import case_config, case_spec, CASE_DESCRIPTIONS
from project.workflow import (UNPARSED_NAME, answer_questions, parse_succeeded, ready_to_try, retry_failure,
                              start_session, refresh_review)

FORMULATIONS = ARTIFACTS / "formulations"
APPROVALS = ARTIFACTS / "approvals"
KINDS = ("decision", "data", "unsupported")
STATES = ("working", "needs_input", "ready", "unsupported", "failed", "approved", "abandoned")
ADDED_INFORMATION_KEY = "additional_information"   # answer key for free-text information or corrections
_ID = re.compile(r"[0-9a-f]{32}")

# Optional section headings for the problem text, in the order TO tools use.
OUTLINE = (
    ("Part and purpose", ""),
    ("Design space", "size, shape, areas to keep solid or keep clear"),
    ("Material and data source", ""),
    ("Supports", "where and how it is attached, and which motions that prevents"),
    ("Loads", ""),
    ("Objective and limits", ""),
    ("Manufacturing", ""),
    ("Method requirements", ""),
)
_HEADING = re.compile(r"^\s*(?:" + "|".join(re.escape(label) for label, _ in OUTLINE) + r")\b[^:\n]*:\s*",
                      re.IGNORECASE)

_log = logging.getLogger(__name__)
_lock = threading.RLock()
_threads: dict[str, threading.Thread] = {}

def _benchmark_description() -> str:
    c = reference_config()
    mm = lambda metres: f"{metres * 1e3:g}"
    return (f"Equal-arm {mm(c.lx_m)} mm L plate, {mm(c.thickness_m)} mm thick (plane stress), "
            f"{mm(c.cut_length_m)} mm corner cut, {len(c.hole_centers_m)} movable initial holes of radius "
            f"{mm(c.hole_radius_m)} mm; E = {c.youngs_modulus_pa / 1e9:g} GPa, ν = {c.poisson_ratio:g}; "
            f"[{c.force_n[0]:g}, {c.force_n[1]:g}] N on the tip band; at most {c.volume_fraction:.0%} material; "
            f"p = {c.p_norm:g} stress norm ≤ {c.stress_limit_pa / 1e6:g} MPa. Inputs of mfrto simplified_2D_holes.")


_BENCHMARKS = {
    "simplified_2D_holes": {
        "title": "2D L-bracket plate with five initial holes",
        "description": _benchmark_description(),
        "request": "Use all documented inputs of the simplified_2D_holes benchmark.",
        "context": "Explicit selection of the five-hole reference; calibrated p6 limit, not yield.",
    },
}

for _case_id, _description in CASE_DESCRIPTIONS.items():
    if _case_id != "simplified_2D_holes":
        _BENCHMARKS[_case_id] = {
            "title": _case_id.replace("_", " ").title(), "description": _description,
            "request": f"Use the complete, reviewed { _case_id } reference configuration.",
            "context": "Explicit documented benchmark selection; initial holes are level-set seeds.",
        }


@dataclass(frozen=True)
class Benchmark:
    id: str
    title: str
    description: str


@dataclass(frozen=True)
class Blocker:
    key: str
    description: str
    kind: str          # decision | data | unsupported
    origin: str        # code | model
    field: str | None


@dataclass(frozen=True)
class Precheck:
    ready: bool
    blockers: dict[str, list[Blocker]]   # always has every key in KINDS
    questions: list                      # list[models.Question]
    block_config: list[dict] | None      # [{"kind", "name", "params"}], only when ready


@dataclass(frozen=True)
class Formulation:
    fid: str
    title: str
    origin: str        # brief | benchmark | simulation
    state: str         # one of STATES
    step: str | None   # what is running while state == "working"
    error: str | None  # app-side problem; model failures are on session.failure
    created_at: str
    updated_at: str
    brief: str
    context: str | None
    session: Session | None
    approval_id: str | None


@dataclass(frozen=True)
class PlanEntry:
    fid: str
    title: str
    spec: dict
    block_config: list[dict]
    solver_inputs: dict
    budget: dict
    plan_hash: str


@dataclass(frozen=True)
class Approval:
    approval_id: str
    kind: str          # single | batch
    approver: str
    approved_at: str
    entries: list[PlanEntry]


def _heading(line: str) -> str | None:
    """The outline label a line starts with, lower-cased, or None."""
    match = _HEADING.match(line)
    return match.group(0).split("(")[0].split(":")[0].strip().lower() if match else None


def with_outline(text: str) -> str:
    """Append the outline headings that the text does not already contain."""
    present = {_heading(line) for line in text.splitlines()}
    missing = [f"{label} ({hint}):" if hint else f"{label}:"
               for label, hint in OUTLINE if label.lower() not in present]
    return "\n\n".join([text.rstrip()] * bool(text.strip()) + missing) + "\n"


def clean_brief(text: str) -> str:
    """Drop outline headings left empty; keep everything the engineer wrote."""
    kept, pending = [], None
    for line in text.splitlines():
        if _HEADING.match(line):
            pending = None if _HEADING.sub("", line, count=1).strip() else line
            if pending is None:
                kept.append(line)
        elif pending is not None:
            if line.strip():
                kept += [pending, line]
                pending = None
        else:
            kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def _title(brief: str) -> str:
    """List title before a parse: the 'Part and purpose' text, else the first written line."""
    first = purpose = section = None
    for line in brief.splitlines():
        section = _heading(line) or section
        text = _HEADING.sub("", line, count=1).strip()
        if text:
            first = first or text
            if section == "part and purpose":
                purpose = purpose or text
    text = purpose or first or ""
    return text if len(text) <= 70 else text[:67] + "…"


def _read(path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _dir(fid: str):
    if not _ID.fullmatch(fid or ""):
        raise ValueError("Unknown formulation.")
    return FORMULATIONS / fid


def _set_status(fid: str, **updates) -> None:
    with _lock:
        path = _dir(fid) / "status.json"
        storage.write_json(path, {**(_read(path) or {}), **updates, "updated_at": storage.utc_now()})


def _save_session(fid: str, session: Session) -> None:
    storage.write_json(_dir(fid) / "session.json", session.model_dump(mode="json"))


def _load_session(fid: str) -> Session | None:
    data = _read(_dir(fid) / "session.json")
    if data is None:
        return None
    try:
        return Session.model_validate(data)
    except ValueError:
        return None


def _run(fid: str, step: str, work, round_: int) -> None:
    with trace.recording(trace.recorder_for(_dir(fid), fid, round_)):
        trace.start(step)
        try:
            session = work()
            _save_session(fid, session)
        except Exception:
            # workflow.py records model failures on the session; anything raised here is a code fault.
            _log.exception("Formulation %s: step raised", fid)
            trace.abort("code_fault")
            _set_status(fid, state=None, step=None,
                        error="The last step stopped unexpectedly. Your last saved state is kept.")
            return
        _record_present(session)
        trace.commit()
    _set_status(fid, state=None, step=None, error=None)


def _spawn(fid: str, step: str, work, round_: int = 0) -> None:
    with _lock:
        thread = _threads.get(fid)
        if thread is not None and thread.is_alive():
            raise RuntimeError("This formulation is already working on a step.")
        _set_status(fid, state="working", step=step, error=None)
        thread = threading.Thread(target=_run, args=(fid, step, work, round_), name=f"formulation-{fid}",
                                  daemon=True)
        _threads[fid] = thread
        thread.start()


@trace.guarded
def _record_present(session: Session) -> None:
    """Trace what the engineer is shown: blocking issues, and questions only while input is needed."""
    recorder = trace.current()
    if not recorder.enabled:
        return
    state, _ = _state({}, False, session)
    # A run whose model step failed wrote no merge; the session still holds the last committed one.
    own_merge = recorder.last.get("merge")
    merge = own_merge or recorder.before.get("merge")
    origins = recorder.origins if own_merge else []

    def origin(n: int, key: str) -> str:
        return origins[n] if n < len(origins) else trace.origin_of(key)

    def fate(shown: bool, rule: str) -> tuple[str, str | None]:
        if state == "failed":
            return "hidden", "ui.failed_shows_failure_only"
        return ("shown", None) if shown else ("hidden", rule)

    items = []
    for n, issue in enumerate(session.review.issues):
        shown, rule = fate(issue.blocking, "ui.blocking_only")
        items.append(trace.item("issue", issue, origin=origin(n, issue.key), fate=shown, fate_rule=rule,
                                sources=[f"{merge}#{n}"] if merge else []))
    offset = len(session.review.issues)
    for n, question in enumerate(session.review.questions):
        shown, rule = fate(state == "needs_input", "ui.questions_needs_input_only")
        items.append(trace.item("question", question, origin=origin(offset + n, question.key), fate=shown,
                                fate_rule=rule, sources=[f"{merge}#{offset + n}"] if merge else []))
    recorder.node("present", "code", "ui.api.precheck", parents=[own_merge or recorder.latest], items=items,
                  extra={"state": state, "ready": state == "ready"})


@trace.guarded
def _record_answers(session: Session, answers: dict[str, str]) -> None:
    """Trace the engineer's answers, noting where an example answer or an "Other" text was used."""
    recorder = trace.current()
    if not recorder.enabled:
        return
    present = recorder.before.get("present")
    questions = {q.key: (n, q) for n, q in enumerate(session.review.questions)}
    offset = len(session.review.issues)
    items = []
    for key, value in answers.items():
        n, question = questions.get(key, (None, None))
        detail = {"question": question.prompt if question else None,
                  "added_information": question is None and key == ADDED_INFORMATION_KEY}
        if question is not None:
            detail["via_example"] = bool(question.example_answer) and value.strip() == question.example_answer.strip()
            detail["other_choice"] = (question.answer_type == "single_choice" and bool(question.options)
                                      and value not in question.options)
        items.append({"type": "answer", "origin": "engineer", "fate": "created", "key": key, "text": value,
                      "from": [f"{present}#{offset + n}"] if present and n is not None else [], "detail": detail})
    recorder.node("answer", "engineer", "ui", parents=[present], items=items)


def _answered(session: Session, answers: dict[str, str]) -> Session:
    _record_answers(session, answers)
    return answer_questions(session, answers)


def _state(status: dict, alive: bool, session: Session | None) -> tuple[str, str | None]:
    state, error = status.get("state"), status.get("error")
    if state in ("approved", "abandoned"):
        return state, error
    if state == "working":
        if alive:
            return "working", None
        return "failed", "The app restarted while a step was running. Retry the step."
    if error:
        return "failed", error
    if session is None:
        return "failed", "No specification was produced. Retry the step."
    if session.failure is not None:
        return "failed", None
    if not parse_succeeded(session):
        return "failed", "The brief has not been read successfully. Retry the step."
    if ready_to_try(session):
        return "ready", None
    if not session.review.questions and any(
            i.blocking and i.kind == "unsupported" for i in session.review.issues):
        return "unsupported", None
    return "needs_input", None


def _refuse_keys(*texts: str | None) -> None:
    # Engineer text is saved and sent to the model, so a pasted credential must never get that far.
    if any(trace.looks_like_key(text) for text in texts):
        raise ValueError("The text contains something that looks like an API key. Remove it, then try again.")


def _open_session(fid: str) -> Session:
    formulation = get(fid)
    if formulation is None:
        raise ValueError("Unknown formulation.")
    if formulation.state == "failed":
        raise ValueError("Retry the failed step first.")
    if formulation.state in ("working", "approved", "abandoned"):
        raise ValueError(f"This formulation is {formulation.state} and cannot change.")
    if formulation.session is None:
        raise ValueError("This formulation has no specification yet. Retry the step.")
    return formulation.session


def list_benchmarks() -> list[Benchmark]:
    return [Benchmark(bid, item["title"], item["description"]) for bid, item in _BENCHMARKS.items()]


def start_benchmark(benchmark_id: str) -> str:
    """Create a ready formulation from a documented benchmark; no model call."""
    item = _BENCHMARKS.get(benchmark_id)
    if item is None:
        raise ValueError("Unknown benchmark.")
    fid = uuid.uuid4().hex
    spec = case_spec(benchmark_id)
    storage.write_json(_dir(fid) / "meta.json", {"fid": fid, "origin": "benchmark", "benchmark_id": benchmark_id,
                                     "brief": item["request"], "context": item["context"], "created_at": storage.utc_now()})
    with trace.recording(trace.recorder_for(_dir(fid), fid)):
        trace.start("Loading the benchmark")
        trace.benchmark(spec, benchmark_id)
        session = Session(original_request=item["request"], context=item["context"], spec=spec,
                          review=combine_review(spec, Review()), parse_completed=True)
        _save_session(fid, session)
        _record_present(session)
        trace.commit()
    _set_status(fid, state=None, step=None, error=None)
    return fid


def start_formulation(brief: str, context: str | None = None) -> str:
    """Start parsing and reviewing a brief in the background; returns its id at once."""
    brief, context = clean_brief(brief), (context or "").strip() or None
    if not brief:
        raise ValueError("Describe the problem first. Empty outline headings are not counted.")
    _refuse_keys(brief, context)
    fid = uuid.uuid4().hex
    storage.write_json(_dir(fid) / "meta.json", {"fid": fid, "origin": "brief", "brief": brief,
                                     "context": context, "created_at": storage.utc_now()})
    _spawn(fid, "Reading and reviewing the brief", lambda: start_session(brief, context))
    return fid


def answer(fid: str, answers: dict[str, str]) -> None:
    answers = {key: value.strip() for key, value in answers.items() if value and value.strip()}
    if not answers:
        raise ValueError("Answer at least one question.")
    _refuse_keys(*answers.values())
    session = _open_session(fid)
    _spawn(fid, "Applying your answers", lambda: _answered(session, answers), len(session.revisions))


def add_information(fid: str, text: str) -> None:
    text = text.strip()
    if not text:
        raise ValueError("Enter the information to add.")
    _refuse_keys(text)
    session = _open_session(fid)
    _spawn(fid, "Applying the added information",
           lambda: _answered(session, {ADDED_INFORMATION_KEY: text}), len(session.revisions))


def _recheck_session(session: Session) -> Session:
    """Refresh deterministic checks on an existing formulation without a model call.

    Keep previously recorded model issues/questions instead of declaring a fresh
    engineering review passed. Code issues are recomputed using current rules.
    """
    spec, changes = normalize_spec(session.spec, original_request=session.original_request)
    if changes:
        trace.normalized(spec, changes)
    model_review = Review(
        issues=[item for item in session.review.issues if not item.key.startswith("solver_")],
        questions=[item for item in session.review.questions if not item.key.startswith("solver_")],
    )
    return session.model_copy(update={"spec": spec, "review": combine_review(spec, model_review)})


def recheck(fid: str) -> None:
    """Revalidate a saved unapproved formulation, without charging an LLM call."""
    session = _open_session(fid)
    _spawn(fid, "Rechecking formulation locally", lambda: _recheck_session(session),
           len(session.revisions))


def refresh_reviewer(fid: str) -> None:
    """Request a fresh model assessment of an existing unapproved specification."""
    session = _open_session(fid)
    _spawn(fid, "Refreshing engineering review (AI call)",
           lambda: refresh_review(session), len(session.revisions))


def walkthrough_answers(fid: str) -> dict[str, str]:
    """Prepared answers when the formulation's brief is a walkthrough example."""
    formulation = get(fid)
    if formulation is None:
        return {}
    for example in EXAMPLES.values():
        if example.get("answers") and clean_brief(example["request"]) == formulation.brief:
            return dict(example["answers"])
    return {}


def retry(fid: str) -> None:
    formulation = get(fid)
    if formulation is None or formulation.state != "failed":
        raise ValueError("Only a failed step can be retried.")
    session = formulation.session
    if session is None:
        brief, context = formulation.brief, formulation.context
        _spawn(fid, "Retrying: reading and reviewing the brief", lambda: start_session(brief, context))
    else:
        _spawn(fid, "Retrying the failed step", lambda: retry_failure(session), len(session.revisions))


def abandon(fid: str) -> None:
    formulation = get(fid)
    if formulation is None or formulation.state in ("working", "approved", "abandoned"):
        raise ValueError("This formulation cannot be abandoned now.")
    _set_status(fid, state="abandoned")


def get(fid: str) -> Formulation | None:
    try:
        folder = _dir(fid)
    except ValueError:
        return None
    meta = _read(folder / "meta.json")
    if meta is None or not isinstance(meta.get("brief"), str):
        return None
    with _lock:
        # Read together: a step that finishes between two separate reads would look like a crash.
        status = _read(folder / "status.json") or {}
        thread = _threads.get(fid)
        alive = thread is not None and thread.is_alive()
    session = _load_session(fid)
    state, error = _state(status, alive, session)
    title = _title(meta["brief"])
    if session is not None and parse_succeeded(session) and session.spec.name:
        title = session.spec.name
    return Formulation(fid=fid, title=title, origin=meta.get("origin", "brief"), state=state,
                       step=status.get("step") if state == "working" else None, error=error,
                       created_at=meta.get("created_at", ""), updated_at=status.get("updated_at", ""),
                       brief=meta["brief"], context=meta.get("context"), session=session,
                       approval_id=status.get("approval_id"))


def list_formulations() -> list[Formulation]:
    items = [get(path.parent.name) for path in FORMULATIONS.glob("*/meta.json")]
    return sorted((f for f in items if f is not None), key=lambda f: f.updated_at, reverse=True)


def _block_config(config) -> list[dict]:
    """Physical blocks derived from the exact approved solver input, all geometries."""
    nx, ny = config.mesh_shape
    blocks = [
        {"kind":"geometry", "name":config.domain_kind,
         "params":{"lx_m":config.lx_m,"ly_m":config.ly_m,"thickness_m":config.thickness_m,
                   "cut_length_m":config.cut_length_m}},
        {"kind":"initial_design", "name":"level_set_void_seeds",
         "params":{"radius_m":config.hole_radius_m,
                   "centers_m":[list(c) for c in config.hole_centers_m]}},
        {"kind":"materials", "name":"linear_isotropic",
         "params":{"youngs_modulus_pa":config.youngs_modulus_pa,
                   "poisson_ratio":config.poisson_ratio}},
    ]
    blocks += [{"kind":"supports", "name":"edge_zero_displacement",
                "params":{"edge":edge,"start_m":start,"end_m":end,
                          "components":list(comps)}}
               for edge,start,end,comps in config.resolved_edge_supports]
    blocks += [{"kind":"supports", "name":"point_zero_displacement",
                "params":{"x_m":x,"y_m":y,"components":list(comps)}}
               for x,y,comps in config.point_supports_m or ()]
    patches = config.traction_patches_m
    if patches is None:
        patches = ((config.traction_edge, *config.resolved_traction_interval, config.force_n),)
    blocks += [
        {"kind": "loads", "name": "uniform_total_force_on_edge_interval",
         "params": {"edge": edge, "interval_m": [start, end], "total_force_n": list(force),
                    "load_case": "simultaneous" if config.traction_patches_m is not None else "single"}}
        for edge, start, end, force in patches
    ]
    blocks += [
        {"kind":"objectives", "name":"compliance", "params":{"sense":"minimize"}},
        {"kind":"constraints", "name":"volume",
         "params":{"reference":"L domain" if config.domain_kind=="lbracket" else "rectangle",
                   "max_fraction":config.volume_fraction}},
    ]
    if config.stress_limit_pa is not None:
        blocks.append({"kind":"constraints", "name":"stress_pnorm",
                       "params":{"p":config.p_norm,"limit_pa":config.stress_limit_pa}})
    blocks.append({"kind":"discretization", "name":"structured_quad",
                   "params":{"cells":[nx,ny],"element":"CG1","model":"plane stress"}})
    return blocks


def precheck(session: Session | None) -> Precheck:
    blockers: dict[str, list[Blocker]] = {kind: [] for kind in KINDS}
    if session is None:
        return Precheck(False, blockers, [], None)
    for issue in session.review.issues:
        if issue.blocking:
            origin = trace.origin_of(issue.key)
            blockers.setdefault(issue.kind, []).append(
                Blocker(issue.key, issue.description, issue.kind, origin, issue.field))
    assessment = assess_spec(session.spec) if parse_succeeded(session) else None
    # Independent original-brief fidelity check; retained even if the reviewer
    # has no issue for a missing BC interval.
    for issue in source_alignment_issues(session.spec, session.original_request) if parse_succeeded(session) else []:
        blockers[issue.kind].append(Blocker(issue.key, issue.description, issue.kind, 'code', issue.field))
    ready = ready_to_try(session) and assessment is not None and assessment.ready
    if not ready:
        return Precheck(False, blockers, list(session.review.questions), None)
    return Precheck(True, blockers, [], _block_config(assessment.config))


def trace_nodes(fid: str) -> list[dict]:
    """Every recorded trace node of a formulation, in order (see project/trace.py)."""
    try:
        return trace.read(_dir(fid))
    except ValueError:
        return []


def preview(spec):
    """Geometry figure for a spec, or None when there is too little geometry."""
    return geometry_preview(spec)


def graph(spec) -> str:
    """Graphviz source for the problem structure."""
    return problem_graph(spec)


def element_preview(session: Session | None) -> dict | None:
    """The starting design in element form, computed by ParaLeSTO from the spec's solver config.

    None until the spec is complete enough for the code check to build a solver configuration.
    """
    if session is None or not parse_succeeded(session):
        return None
    config = assess_spec(session.spec).config
    if config is None:
        return None
    from project.solver.lbracket2d.levelset import initial_densities
    densities, _ = initial_densities(config)
    return {"density": densities.round(3).tolist(), "cut_cells": config.cut_cells, "mesh": list(config.mesh_shape)}


# ---- simulated run (local demo) ----------------------------------------------------------------

def simulation_available() -> bool:
    """True where the local presentation demo (project/ui/demo.py, not in the repository) exists."""
    return importlib.util.find_spec("project.ui.demo") is not None


def start_simulation() -> str:
    """Run the pre-solve pipeline on the demo's scripted model replies and approve the result."""
    from project.ui import demo
    return demo.start_simulation()


# Compatible public interface for Streamlit pages; implementation in run_api.
from project.ui.run_api import (
    flow_version, run_actions, run_info, plan_entry, approve, approve_and_run, launch, get_approval, list_approvals,
    _run_dir, _run_state, _active_run, _run_pending, _plan_body
)
