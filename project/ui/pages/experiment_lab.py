
"""ATO Experiment Lab: multi-model, multi-case formulation matrix.

Save as project/ui/pages/experiment_lab.py.
Uses the project.experiments benchmark and model-matrix worker.
"""
from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import csv
import json
import os
import subprocess
import sys
import uuid

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from project.experiments import benchmark as bench
from project.experiments.model_matrix_worker import read, stamp
from project import storage, trace
from project.ui import routes
from project.solver.lbracket2d.config import CASE_DESCRIPTIONS

TEST_CASES = list(CASE_DESCRIPTIONS) + list(bench.NEGATIVE)

load_dotenv(ROOT / ".env", override=False)

LAB = ROOT / "artifacts" / "model_matrix"
LAB.mkdir(parents=True, exist_ok=True)

MODELS = {
    letter: os.getenv(
        f"FORMULATION_MODEL_{letter}", ""
    ).strip()
    for letter in "ABCDEFGHIJ"
}
MODELS = {k: v for k, v in MODELS.items() if v}


def pricing_from_text(value):
    """Optional verified USD per million tokens."""
    rates = json.loads(value or "{}")
    if not isinstance(rates, dict):
        raise ValueError("Pricing must be a JSON object")

    for deployment, pair in rates.items():
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(
                not isinstance(x, (int, float))
                or isinstance(x, bool)
                or x < 0
                for x in pair
            )
        ):
            raise ValueError(
                f"Pricing for {deployment} must be "
                "[input_rate, output_rate]"
            )

    return rates


def start_batch(
    model_keys, cases, repeats, parallel, pricing,
    custom=None, numerical=None,
):
    batch_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
        + uuid.uuid4().hex[:6]
    )

    folder = LAB / batch_id
    (folder / "jobs").mkdir(parents=True)
    job_ids = []

    for letter in model_keys:
        for case in cases:
            for rep in range(1, repeats + 1):
                job_id = (
                    f"{letter}_{case}_r{rep}_"
                    f"{uuid.uuid4().hex[:5]}"
                )

                brief = (
                    custom if custom is not None
                    else bench.prompt_for(case)
                )

                job = {
                    "id": job_id,
                    "model": MODELS[letter],
                    "slot": letter,
                    "case": case,
                    "repeat": rep,
                    "brief": brief,
                    "started_at": stamp(),
                    "edited": custom is not None,
                }

                dest = folder / "jobs" / job_id
                dest.mkdir()

                storage.write_json(
                    dest / "job.json", job
                )
                (dest / "brief.txt").write_text(
                    brief, encoding="utf-8"
                )
                job_ids.append(job_id)

    storage.write_json(
        folder / "batch.json",
        {
            "batch_id": batch_id,
            "started_at": stamp(),
            "models": [
                MODELS[x] for x in model_keys
            ],
            "cases": cases,
            "repeats": repeats,
            "parallel": parallel,
            "pricing": pricing,
            "numerical": numerical or {"enabled": False},
            "job_ids": job_ids,
            "method": (
                "production api.start_formulation; "
                "isolated process per trial; "
                "fresh local cache"
            ),
        },
    )

    with (folder / "coordinator.log").open("w") as log:
        subprocess.Popen(
            [
                sys.executable,
                "-m", "project.experiments.model_matrix_worker",
                "batch", str(folder), str(parallel),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    
    if numerical and numerical.get("enabled"):
        with (folder / "numerical_queue.log").open("w") as log:
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "project.experiments.numerical_queue",
                    str(folder),
                ],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

    return batch_id


def all_rows(folder, batch):
    rows = []

    for job_id in batch["job_ids"]:
        job_dir = folder / "jobs" / job_id
        job = read(job_dir / "job.json")
        progress = read(job_dir / "progress.json")
        result = read(job_dir / "result.json")

        status = (
            result.get("status")
            or progress.get("state", "queued")
        )

        rate = batch.get("pricing", {}).get(
            job.get("model")
        )

        cost = (
            (
                result.get("input_tokens", 0) * rate[0]
                + result.get("output_tokens", 0) * rate[1]
            ) / 1e6
            if rate and result else None
        )

        rows.append({
            "Trial": job_id,
            "Model": job.get("model"),
            "Case": job.get("case"),
            "Repeat": job.get("repeat"),
            "Status": status,
            "Expected": result.get("expected_behavior"),
            "Ready": result.get("ready"),
            "Fidelity": result.get("fidelity"),
            "Input": result.get("input_tokens", 0),
            "Output": result.get("output_tokens", 0),
            "Calls": result.get("model_calls", 0),
            "Cache": result.get("cache_hits", 0),
            "Seconds": result.get("latency_s"),
            "Cost USD": (
                round(cost, 6)
                if cost is not None else None
            ),
            "Failure": result.get("failure", ""),
            "Mismatches": ", ".join(
                result.get("mismatches", [])
            ),
            "FID": (
                result.get("fid")
                or progress.get("fid")
            ),
        })

    return rows


def csv_text(rows):
    if not rows:
        return ""

    out = StringIO()
    writer = csv.DictWriter(
        out, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

    return out.getvalue()


st.title("ATO · Multi-model Experiment Lab")

st.caption(
    "Actual Azure/Foundry formulation calls · "
    "Persistent saved ATO records · "
    "No numerical solver changes"
)

st.info(
    "The trace shows observed stages, outputs, and "
    "deterministic decisions—not the model's private thoughts. "
    "Engineer changes are supported after each formulation pass; "
    "no automatic approval or solver execution."
)

if not MODELS:
    st.error(
        "No FORMULATION_MODEL_A ... FORMULATION_MODEL_J "
        "entries found in the process environment or .env"
    )
    st.stop()


with st.expander("1 · Design experiment", expanded=True):
    keys = list(MODELS)

    selected = st.multiselect(
        "Azure deployment slots",
        keys,
        default=keys[:min(2, len(keys))],
        format_func=lambda k: f"{k} — {MODELS[k]}",
    )

    cases = st.multiselect(
        "Engineering benchmark scenarios",
        TEST_CASES,
        default=TEST_CASES[:2],
    )

    c1, c2 = st.columns(2)

    repeats = c1.number_input(
        "Fresh repeats per model/case",
        1, 5, 1,
    )

    parallel = c2.slider(
        "Maximum simultaneous Azure trials",
        1, 4, 2,
    )
    
    st.markdown("**Optional FEniCSx numerical execution**")

    run_numerically = st.checkbox(
        "Run FEniCSx after a successful, reference-matching formulation",
        value=False,
        key="matrix_run_numerically",
    )

    numerical = {"enabled": False}

    if run_numerically:
        s1, s2 = st.columns(2)

        numerical_iterations = int(s1.number_input(
            "Maximum optimization evaluations per run",
            min_value=1,
            max_value=500,
            value=10,
            step=1,
        ))

        numerical_parallel = int(s2.slider(
            "Maximum simultaneous numerical solvers",
            min_value=1,
            max_value=2,
            value=1,
        ))

        numerical_approver = st.text_input(
            "Engineer preauthorizing canonical benchmark runs",
            placeholder="Enter your name",
        )

        preauthorized = st.checkbox(
            "I authorize execution only when the entire "
            "approved solver configuration matches the "
            "documented benchmark reference.",
            value=False,
        )

        numerical = {
            "enabled": True,
            "preauthorized": preauthorized,
            "approver": numerical_approver.strip(),
            "iterations": numerical_iterations,
            "parallel": numerical_parallel,
        }

        st.caption(
            "This does not run incorrect, incomplete, edited, "
            "or unsupported formulations. They remain available "
            "for individual engineering review."
        )

    n = len(selected) * len(cases) * repeats

    st.write(
        f"**{n} independent trials**, typically up to "
        f"**{2*n} AI stage calls**. "
        "Requests are queued automatically and run in parallel "
        "up to the selected limit."
    )

    if any(
        MODELS[k].lower().startswith("claude-")
        for k in selected
    ):
        st.warning(
            "Claude models require the Foundry Anthropic API surface. "
            "Set AZURE_CLAUDE_ENDPOINT (ending /anthropic); "
            "the normal AZURE_OPENAI_ENDPOINT will not work for them."
        )

    rates_text = st.text_area(
        "Optional verified prices: "
        "JSON model → [input USD / 1M, output USD / 1M]",
        value="{}",
        height=65,
        help=(
            'Example: {"deployment-name": [10.0, 50.0]}. '
            "Leave {} for token-only comparisons."
        ),
    )

    st.caption(
        "Use standardized benchmark prompts for fair model comparison. "
        "Each trial has a private empty local cache "
        "and saves its full trace."
    )

    with st.expander("Preview standardized benchmark prompts"):
        show_case = st.selectbox(
            "Prompt to inspect",
            TEST_CASES,
        )
        st.code(
            bench.prompt_for(show_case),
            language="text",
        )

    accept = st.checkbox(
        "I approve launching these paid model calls "
        "(and accept possible rate limits)",
        value=False,
    )

    authorized = (
        not run_numerically
        or (
            numerical["preauthorized"]
            and bool(numerical["approver"])
        )
    )

    if st.button(
        "Launch complete matrix",
        type="primary",
        disabled=not (n and accept and authorized),
    ):
        try:
            pricing = pricing_from_text(rates_text)

            batch_id = start_batch(
                selected, cases,
                repeats, parallel, pricing,
                numerical=numerical,
            )

            st.session_state["matrix_batch"] = batch_id

            st.success(
                f"Started batch {batch_id} "
                f"with {n} trials."
            )

        except Exception as exc:
            st.error(
                f"Could not launch batch: "
                f"{type(exc).__name__}: {exc}"
            )


with st.expander("Optional · One editable, interactive trial"):
    case_one = st.selectbox(
        "Reference case",
        TEST_CASES,
        key="custom_case",
    )

    if st.session_state.get("custom_loaded_case") != case_one:
        st.session_state["custom_prompt"] = (
            bench.prompt_for(case_one)
        )
        st.session_state["custom_loaded_case"] = case_one

    custom_prompt = st.text_area(
        "Editable prompt",
        key="custom_prompt",
        height=140,
    )

    model_one = st.selectbox(
        "Deployment",
        list(MODELS),
        format_func=lambda k: f"{k} — {MODELS[k]}",
    )

    if st.button("Launch one edited trial"):
        if not custom_prompt.strip():
            st.error("Prompt cannot be empty")
        else:
            try:
                batch_id = start_batch(
                    [model_one], [case_one],
                    1, 1, {}, custom_prompt,
                )

                st.session_state["matrix_batch"] = batch_id
                st.success(
                    f"Started interactive trial {batch_id}"
                )

            except Exception as exc:
                st.error(str(exc))

    st.caption(
        "Edited prompts are recorded as separate experiments. "
        "Compare their fields manually. Do not claim reference "
        "fidelity when engineering requirements have changed."
    )


@st.fragment(run_every="3s")
def dashboard():
    batches = sorted(
        LAB.glob("*/batch.json"),
        reverse=True,
    )

    if not batches:
        st.info("No model-matrix experiments yet.")
        return

    ids = [path.parent.name for path in batches]

    chosen = st.session_state.get("matrix_batch")
    index = ids.index(chosen) if chosen in ids else 0

    batch_id = st.selectbox(
        "2 · Inspect saved experiment",
        ids,
        index=index,
        key="matrix_selected",
    )

    folder = LAB / batch_id
    batch = read(folder / "batch.json")
    rows = all_rows(folder, batch)

    ended = sum(
        x["Status"] in ("completed", "error", "skipped")
        for x in rows
    )

    st.progress(
        ended / len(rows),
        text=f"{ended}/{len(rows)} trial workers finished",
    )

    if (folder / "done.json").exists():
        st.success("Batch coordinator finished")

    elif (folder / "STOP").exists():
        st.warning(
            "Stop requested: running requests finish; "
            "queued jobs are skipped."
        )

    else:
        if st.button(
            "Stop scheduling new trials",
            key=f"stop_{batch_id}",
        ):
            (folder / "STOP").write_text(
                stamp(), encoding="utf-8"
            )
            st.rerun()

    st.dataframe(
        rows,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Export full matrix CSV",
        csv_text(rows),
        file_name=f"ato_matrix_{batch_id}.csv",
        mime="text/csv",
    )
    
    if (batch.get("numerical") or {}).get("enabled"):
        st.subheader("Numerical execution")

        if (folder / "numerical_done.json").exists():
            st.success("Numerical queue finished")
        else:
            st.info(
                "Numerical queue active. Eligible FEniCSx "
                "runs are limited by the configured concurrency."
            )

        numeric_rows = []

        for trial in rows:
            job_dir = folder / "jobs" / trial["Trial"]

            numerical_result = read(
                job_dir / "numerical.json"
            )
            numerical_progress = read(
                job_dir / "numerical_progress.json"
            )

            state = (
                numerical_result.get("state")
                or numerical_progress.get("state")
                or "queued"
            )

            stress = numerical_result.get(
                "last_logged_stress_pnorm_pa"
            )

            numeric_rows.append({
                "Model": trial["Model"],
                "Benchmark": trial["Case"],
                "Trial": trial["Trial"],
                "AI fidelity": trial["Fidelity"],
                "Solver status": state,
                "Evaluations": numerical_result.get(
                    "evaluations_recorded"
                ),
                "Compliance": numerical_result.get(
                    "last_logged_compliance"
                ),
                "Volume fraction": numerical_result.get(
                    "last_logged_volume_fraction"
                ),
                "Volume target": numerical_result.get(
                    "volume_target"
                ),
                "Volume excess": numerical_result.get(
                    "volume_excess"
                ),
                "Stress p-norm (MPa)": (
                    round(stress / 1e6, 3)
                    if stress is not None else None
                ),
                "Run ID": (
                    numerical_result.get("run_id")
                    or numerical_progress.get("run_id")
                ),
                "Reason": numerical_result.get(
                    "reason", ""
                ),
                "FID": trial["FID"],
            })

        st.dataframe(
            numeric_rows,
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            "Export numerical comparison CSV",
            csv_text(numeric_rows),
            file_name=f"ato_numerical_{batch_id}.csv",
            mime="text/csv",
            key=f"numerical_csv_{batch_id}",
        )

        st.caption(
            "The table reports raw solver history. "
            "Completed means the numerical worker terminated "
            "successfully, not that optimization converged or "
            "passed independent physics verification. "
            "Compare compliance only for identical physical "
            "problems and numerical settings."
        )


    models = sorted({
        x["Model"] for x in rows
    })

    summary = []

    for model in models:
        rr = [
            r for r in rows
            if r["Model"] == model
        ]

        done = [
            r for r in rr
            if r["Status"] in ("completed", "error")
        ]

        passes = sum(
            r["Expected"] is True
            for r in done
        )

        priced = (
            all(
                r["Cost USD"] is not None
                for r in done
            )
            and bool(done)
        )

        summary.append({
            "Model": model,
            "Completed": len(done),
            "Passes": passes,
            "Success %": (
                round(
                    100 * passes / len(done), 1
                ) if done else None
            ),
            "Input tokens": sum(
                r["Input"] for r in done
            ),
            "Output tokens": sum(
                r["Output"] for r in done
            ),
            "Mean latency s": (
                round(
                    sum(
                        r["Seconds"] or 0
                        for r in done
                    ) / len(done),
                    1,
                ) if done else None
            ),
            "Estimated cost USD": (
                round(
                    sum(
                        r["Cost USD"] for r in done
                    ), 4
                ) if priced else None
            ),
        })

    st.subheader("Model comparison")

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
    )
    
    # Detailed comparison: one row per model and benchmark.
    from statistics import median

    groups = {}
    for row in rows:
        key = (row["Model"], row["Case"])
        groups.setdefault(key, []).append(row)

    comparison = []

    for (model, case), trials in sorted(groups.items()):
        finished = [
            r for r in trials
            if r["Status"] in ("completed", "error")
        ]

        if not finished:
            continue

        measured = [
            r for r in finished
            if r["Status"] == "completed"
        ]

        passes = sum(
            r["Expected"] is True for r in finished
        )

        latencies = [
            r["Seconds"] for r in measured
            if r["Seconds"] is not None
        ]

        priced = (
            bool(measured)
            and all(r["Cost USD"] is not None for r in measured)
        )

        total_cost = (
            sum(r["Cost USD"] for r in measured)
            if priced else None
        )

        comparison.append({
            "Model": model,
            "Benchmark": case,
            "Attempts": len(finished),
            "Passes": passes,
            "Pass rate (%)": round(
                100 * passes / len(finished), 1
            ),
            "Mean input tokens": round(
                sum(r["Input"] for r in measured)
                / len(measured)
            ) if measured else None,
            "Mean output tokens": round(
                sum(r["Output"] for r in measured)
                / len(measured)
            ) if measured else None,
            "Median latency (s)": round(
                median(latencies), 2
            ) if latencies else None,
            "Total cost (USD)": (
                round(total_cost, 6)
                if total_cost is not None else None
            ),
            "Cost per pass (USD)": (
                round(total_cost / passes, 6)
                if total_cost is not None and passes
                else None
            ),
        })

    st.subheader("Benchmark-by-benchmark comparison")
    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Export benchmark comparison CSV",
        csv_text(comparison),
        file_name=f"ato_comparison_{batch_id}.csv",
        mime="text/csv",
        key=f"comparison_export_{batch_id}",
    )


    st.caption(
        "Success means matching benchmark fields or correct "
        "rejection, NOT FEA validity. API/transport failures "
        "are included in attempts; inspect Failure separately. "
        "Costs require verified per-deployment rates. "
        "Failed-call usage may be underreported."
    )

    choices = {
        r["Trial"]: r for r in rows
    }

    trial_id = st.selectbox(
        "3 · Inspect activity, output, and intervene",
        list(choices),
        format_func=lambda k: (
            f"{choices[k]['Model']} · "
            f"{choices[k]['Case']} · "
            f"{choices[k]['Status']}"
        ),
    )

    entry = choices[trial_id]
    job_dir = folder / "jobs" / trial_id
    result = read(job_dir / "result.json")

    if entry["Failure"]:
        st.error(entry["Failure"])

    if result.get("mismatches"):
        st.warning(
            "Reference-field mismatches: "
            + ", ".join(result["mismatches"])
        )

    fid = entry["FID"]

    if fid:
        form_dir = (
            ROOT / "artifacts" / "formulations" / fid
        )

        nodes = trace.read(form_dir)

        st.markdown(
            "**Observable stage trace** "
            "(updates during and after calls)"
        )

        for node in nodes[-18:]:
            name = node.get("step", "?")
            actor = node.get("actor") or {}

            actor_kind = (
                actor.get("kind", "?")
                if isinstance(actor, dict)
                else str(actor)
            )

            with st.expander(
                f"{name} · {actor_kind} · "
                f"{node.get('status', 'recorded')}"
            ):
                model = node.get("model") or {}

                if model:
                    st.write(
                        "Model usage/metadata:",
                        model.get("model"),
                        model.get("tokens"),
                    )

                for item in (
                    node.get("items") or []
                )[:12]:
                    st.write(
                        item.get("type"),
                        item.get("field")
                        or item.get("key"),
                        item.get("text")
                        or item.get("why")
                        or "",
                    )

                if node.get("failure_code"):
                    st.error(
                        node["failure_code"]
                    )

        session_file = form_dir / "session.json"

        if session_file.exists():
            with st.expander(
                "Exact saved parsed specification and model usage"
            ):
                st.json(read(session_file))

        if result:
            st.page_link(
                routes.FORMULATION,
                label="Open saved formulation (inspect / approve)",
                query_params={"fid": fid},
            )

            st.page_link(
                routes.FLOW,
                label="Open full evidence / process flow",
                query_params={"fid": fid},
            )

            progress = read(
                job_dir / "clarification_progress.json"
            )

            if progress.get("state") == "running":
                st.info(
                    "Applying your correction "
                    "using the SAME selected model…"
                )

            elif result.get("status") == "completed":
                st.markdown(
                    "**Engineer intervention — same model, "
                    "saved formulation**"
                )

                correction = st.text_area(
                    "Add missing information or "
                    "correct an engineering field",
                    key=f"correction_{trial_id}",
                )

                if st.button(
                    "Apply correction with selected model",
                    key=f"apply_{trial_id}",
                ):
                    if correction.strip():
                        request_file = job_dir / (
                            f"correction_{uuid.uuid4().hex[:8]}.json"
                        )

                        storage.write_json(
                            request_file,
                            {"text": correction},
                        )

                        with (
                            job_dir / "clarification.log"
                        ).open("w") as log:
                            subprocess.Popen(
                                [
                                    sys.executable,
                                    "-m",
                                    "project.experiments.model_matrix_worker",
                                    "clarify",
                                    str(job_dir),
                                    str(request_file),
                                ],
                                cwd=ROOT,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL,
                                start_new_session=True,
                            )

                        st.rerun()
                    else:
                        st.error(
                            "Enter the correction first"
                        )

            update = read(
                job_dir / "clarification_result.json"
            )

            if update:
                st.caption(
                    f"Latest correction: "
                    f"{update.get('status')} — "
                    f"{update.get('formulation_state', update.get('error', ''))}. "
                    "The original first-pass benchmark score "
                    "is unchanged."
                )

    else:
        st.caption(
            "The worker has not yet created a saved formulation. "
            "Check its status above."
        )


dashboard()
