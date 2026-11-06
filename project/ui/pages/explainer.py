
"""ATO evidence-backed decision explanation interface."""

from __future__ import annotations

import streamlit as st

from meeting import explainer_core as core
from project import trace
from project.ui import api, routes

st.title("ATO · Explain decisions")
st.caption(
    "Evidence-backed engineering dialogue "
    "· zero additional tokens by default"
)


# Searchable formulation picker with experiment separation.
# Does not delete or change any saved formulation.

import json

from project import storage

LAB = core.ROOT / "artifacts" / "model_matrix"
PINS_FILE = core.ROOT / "artifacts" / "ui_state" / "explainer_pins.json"


def read_record(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


@st.cache_data(ttl=15, show_spinner=False)
def experiment_index():
    """Map saved formulation IDs to experiment metadata."""
    found = {}

    for job_file in LAB.glob("*/jobs/*/job.json"):
        job_dir = job_file.parent
        result = read_record(job_dir / "result.json")
        progress = read_record(job_dir / "progress.json")

        fid = result.get("fid") or progress.get("fid")

        if isinstance(fid, str) and len(fid) == 32:
            job = read_record(job_file)
            found[fid] = {
                "model": job.get("model", "?"),
                "case": job.get("case", "?"),
                "batch": job_dir.parent.parent.name,
            }

    return found


forms = api.list_formulations()

if not forms:
    st.info("Create a formulation first.")
    st.stop()

by_id = {f.fid: f for f in forms}
research = experiment_index()
pins = set(read_record(PINS_FILE).get("ids", []))

requested = str(st.query_params.get("fid", "")).strip()

categories = [
    "Engineering",
    "Experiment trials",
    "Pinned",
    "All",
]

default_category = (
    "Experiment trials"
    if requested in research
    else "Engineering"
)

category = st.radio(
    "Show formulations",
    categories,
    index=categories.index(default_category),
    horizontal=True,
)

search = st.text_input(
    "Search formulations",
    placeholder="Title, model, benchmark, batch or ID",
)

if category == "Engineering":
    options = [f for f in forms if f.fid not in research]
elif category == "Experiment trials":
    options = [f for f in forms if f.fid in research]
elif category == "Pinned":
    options = [f for f in forms if f.fid in pins]
else:
    options = forms

if search.strip():
    query = search.strip().casefold()

    options = [
        f for f in options
        if query in " ".join([
            f.fid,
            f.title,
            f.state,
            research.get(f.fid, {}).get("model", ""),
            research.get(f.fid, {}).get("case", ""),
            research.get(f.fid, {}).get("batch", ""),
        ]).casefold()
    ]

# Favorites first; then most recently updated.
options.sort(
    key=lambda f: (f.fid in pins, f.updated_at),
    reverse=True,
)

# Avoid an enormous dropdown while retaining global search.
visible = options[:40]

# Honor direct links, even if the current filter excludes them.
if (
    requested in by_id
    and not any(f.fid == requested for f in visible)
):
    visible.insert(0, by_id[requested])

st.caption(
    f"{len(options)} matching records · "
    f"{len(visible)} shown · "
    f"{len(research)} experiment formulations · "
    f"{len(pins)} pinned"
)

if not visible:
    st.info("No matches. Change the filter or search term.")
    st.stop()


def display_name(fid):
    f = by_id[fid]
    info = research.get(fid)

    experiment_label = (
        f" · {info['model']} / {info['case']}"
        if info else ""
    )

    favorite = "★ " if fid in pins else ""

    return (
        f"{favorite}{f.title} · {fid[:8]} "
        f"· {f.state}{experiment_label}"
    )


ids = [f.fid for f in visible]

index = (
    ids.index(requested) if requested in ids else 0
)

fid = st.selectbox(
    "Formulation",
    ids,
    index=index,
    format_func=display_name,
)

if st.button(
    "Unpin selection ★" if fid in pins
    else "Pin selection ☆"
):
    if fid in pins:
        pins.remove(fid)
    else:
        pins.add(fid)

    storage.write_json(
        PINS_FILE,
        {"ids": sorted(pins)},
    )
    st.rerun()

form = api.get(fid)

if form is None:
    st.warning("Saved formulation not available.")
    st.stop()


st.page_link(
    routes.FORMULATION,
    label="Open original formulation",
    query_params={"fid": fid},
)

st.page_link(
    routes.FLOW,
    label="Open complete process-flow evidence",
    query_params={"fid": fid},
)

session = form.session

items = core.catalog(fid, session)
choices = {key: label for key, label in items}

focus = st.selectbox(
    "Decision or question to discuss",
    choices,
    format_func=lambda key: choices[key],
    key=f"explain_focus_{fid}",
)

try:
    ctx = core.evidence(fid, session, focus)
except ValueError as exc:
    st.error(str(exc))
    st.stop()


st.markdown("#### What ATO has on record")

st.write(ctx["title"])

if ctx.get("why"):
    st.write(ctx["why"])

if ctx.get("field"):
    st.caption(
        f"Affected field: `{ctx['field']}`"
    )

for finding in ctx.get("related", []):
    st.markdown(
        f"- `{finding['key']}` · "
        f"`{finding.get('field') or 'unspecified field'}` · "
        f"{finding['text']}"
    )

st.caption(
    "Origin: "
    + str(ctx.get("origin") or "unknown")
    + " · Trace: "
    + (
        ", ".join(
            filter(None, ctx.get("sources", []))
        )
        or "not recorded"
    )
)


@st.fragment(run_every="3s")
def activity(formulation_id: str):
    nodes = trace.read(
        core.folder_for(formulation_id)
    )

    with st.expander(
        f"Live observed workflow events ({len(nodes)})"
    ):
        if not nodes:
            st.caption(
                "No trace events recorded yet."
            )

        for node in nodes[-14:]:
            actor = node.get("actor") or {}
            model = node.get("model") or {}

            line = (
                f"#{node.get('seq', '?')} "
                f"{node.get('step', '?')} · "
                f"{actor.get('kind', '?')} · "
                f"{node.get('status', '?')}"
            )

            if model.get("tokens"):
                line += (
                    f" · tokens {model['tokens']}"
                )

            st.text(line)

            if node.get("failure_code"):
                st.caption(
                    f"Recorded failure: "
                    f"{node['failure_code']}"
                )


activity(fid)


notes = core.notes_for(fid)

turns = [
    t for t in notes.get("turns", [])
    if t.get("focus") == focus
]

extra = notes.get("turns", [])

st.caption(
    "Explanation-only usage for this formulation: "
    f"{sum(int(t.get('input_tokens', 0)) for t in extra):,} "
    "input / "
    f"{sum(int(t.get('output_tokens', 0)) for t in extra):,} "
    "output tokens. "
    "These are separate from original benchmark calls."
)

for item in turns[-16:]:
    with st.chat_message("user"):
        st.write(item["question"])

    with st.chat_message("assistant"):
        st.write(item["response"])

        if item["mode"] == "evidence":
            st.caption(
                "Recorded evidence · "
                "0 additional tokens"
            )
        else:
            st.caption(
                f"Optional model explanation · "
                f"{item.get('model')} · "
                f"{item.get('input_tokens', 0)} in / "
                f"{item.get('output_tokens', 0)} out"
            )


source_model = None

if session is not None:
    source_model = next(
        (
            u.model
            for u in reversed(session.usage)
            if u.model and u.model != "scripted"
        ),
        None,
    )

mode = st.radio(
    "Response mode",
    [
        "Recorded evidence (0 tokens)",
        "Ask model (paid)",
    ],
    horizontal=True,
    key=f"explanation_mode_{fid}",
)

paid = mode.startswith("Ask")

if paid:
    st.warning(
        "This sends only the selected evidence "
        "and your question to Azure. "
        f"Target deployment: "
        f"{source_model or 'unavailable'}. "
        "This is a new explanation, not the "
        "model's private internal reasoning."
    )

    allow = st.checkbox(
        "Authorize this additional model call",
        value=False,
        key=f"explanation_consent_{fid}",
    )
else:
    allow = True


question = st.chat_input(
    "Ask why, where it came from, "
    "or what happens if you don't know...",
    key=f"explanation_chat_{fid}",
    disabled=(
        not allow
        or (paid and not source_model)
    ),
)


if question:
    if trace.looks_like_key(question):
        st.error(
            "Do not include API keys in explanation questions."
        )

    elif paid:
        try:
            response, input_tokens, output_tokens = (
                core.azure_explanation(
                    ctx,
                    question,
                    source_model,
                )
            )
        except Exception as exc:
            st.error(
                "Explanation request failed "
                f"({type(exc).__name__}); "
                "no specification changes were made."
            )
        else:
            core.append_turn(
                fid,
                focus,
                question,
                response,
                mode="model",
                model=source_model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            st.rerun()

    else:
        response = core.explain_from_evidence(
            ctx,
            question,
        )

        core.append_turn(
            fid,
            focus,
            question,
            response,
            mode="evidence",
        )
        st.rerun()


st.divider()

st.markdown(
    "#### Engineer correction"
)

st.caption(
    "Corrections change the specification. "
    "Explanations do not."
)


if form.state not in {
    "ready", "needs_input", "unsupported"
}:
    st.info(
        f"This formulation is {form.state}; "
        "no specification edits are allowed here."
    )

else:
    from project import ai

    if (
        source_model
        and source_model != ai.MODEL
    ):
        st.warning(
            f"This formulation used {source_model}; "
            "the main application is configured for "
            f"{ai.MODEL}. "
            "Use Experiment Lab's same-model "
            "intervention controls for this formulation."
        )

    else:
        st.caption(
            "Applying a correction invokes the existing "
            "resolution/review workflow and may use "
            "additional model tokens. "
            "Original benchmark scores remain unchanged."
        )

        with st.form(
            key=f"explanation_correction_{fid}_{focus}"
        ):
            correction = st.text_area(
                "Engineering fact or correction",
                placeholder=(
                    "For example: Fy = -1000 N"
                ),
            )

            submitted = st.form_submit_button(
                "Apply correction to saved formulation"
            )

        if submitted:
            try:
                if focus.startswith("q:"):
                    api.answer(
                        fid,
                        {focus[2:]: correction},
                    )
                else:
                    api.add_information(
                        fid, correction
                    )

            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))

            else:
                st.success(
                    "Correction submitted. "
                    "Open the saved formulation "
                    "to review its outcome."
                )
                st.rerun()
