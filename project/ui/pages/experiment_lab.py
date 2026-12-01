
"""ATO Experiment Lab: multi-model, multi-case formulation matrix.

The presentation layer delegates experiment management and reporting to
project.experiments.matrix.
"""
from __future__ import annotations

from pathlib import Path
import os
import sys

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from project.experiments import benchmark as bench
from project.experiments import matrix
from project.storage import read_json_record as read, utc_now as stamp
from project.evidence import trace
from project.ui import routes
from project.solver.structural2d.config import CASE_DESCRIPTIONS

TEST_CASES = list(CASE_DESCRIPTIONS) + list(bench.NEGATIVE)

load_dotenv(ROOT / ".env", override=False)

LAB = matrix.LAB
LAB.mkdir(parents=True, exist_ok=True)

MODELS = {
    letter: os.getenv(
        f"FORMULATION_MODEL_{letter}", ""
    ).strip()
    for letter in "ABCDEFGHIJ"
}
MODELS = {k: v for k, v in MODELS.items() if v}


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
            pricing = matrix.pricing_from_text(rates_text)

            batch_id = matrix.start_batch(
                selected, cases,
                repeats, parallel, pricing,
                numerical=numerical, models=MODELS,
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
                batch_id = matrix.start_batch(
                    [model_one], [case_one],
                    1, 1, {}, custom_prompt, models=MODELS,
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


def render_numerical(folder, batch, rows, batch_id):
    if (batch.get("numerical") or {}).get("enabled"):
        st.subheader("Numerical execution")

        if (folder / "numerical_done.json").exists():
            st.success("Numerical queue finished")
        else:
            st.info(
                "Numerical queue active. Eligible FEniCSx "
                "runs are limited by the configured concurrency."
            )

        numeric_rows = matrix.numerical_rows(folder, rows)

        st.dataframe(
            numeric_rows,
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            "Export numerical comparison CSV",
            matrix.csv_text(numeric_rows),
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


def render_comparison(rows, batch_id):
    summary = matrix.model_summary(rows)

    st.subheader("Model comparison")

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
    )

    comparison = matrix.benchmark_comparison(rows)

    st.subheader("Benchmark-by-benchmark comparison")
    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Export benchmark comparison CSV",
        matrix.csv_text(comparison),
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


def render_trial(folder, rows):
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
                        matrix.start_clarification(job_dir, correction)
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
    rows = matrix.all_rows(folder, batch)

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
        matrix.csv_text(rows),
        file_name=f"ato_matrix_{batch_id}.csv",
        mime="text/csv",
    )

    render_numerical(folder, batch, rows, batch_id)
    render_comparison(rows, batch_id)
    render_trial(folder, rows)


dashboard()
