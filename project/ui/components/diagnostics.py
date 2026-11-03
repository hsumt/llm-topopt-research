"""Formulation diagnostics in one location: issues, unsupported capabilities, model failures and cost."""
import streamlit as st
from project.ui.components.spec_view import md


GROUPS = (
    ("decision", "Decisions needed"),
    ("data", "Missing data"),
)
ORIGINS = {
    "code": ":gray-badge[:material/code: checked by code]",
    "model": ":gray-badge[:material/smart_toy: raised by the reviewer model]",
}


def render_issues(blockers: dict[str, list]) -> None:
    for kind, heading in GROUPS:
        items = blockers.get(kind) or []
        if not items:
            continue
        st.markdown(f"**{heading}** ({len(items)})")
        st.markdown("\n".join(f"- {md(item.description)} {ORIGINS.get(item.origin, '')}" for item in items))



def _field(path: str | None) -> str:
    return f"field `{path.replace('`', '')}`" if path else "field not identified"


def render_gaps(blockers: list) -> None:
    if not blockers:
        return
    st.markdown(f"**Not supported by the connected solver** ({len(blockers)})")
    st.markdown("\n".join(f"- {md(b.description)} ({_field(b.field)}) {ORIGINS.get(b.origin, '')}"
                          for b in blockers))
    st.caption("The connected solver cannot run these requirements. "
               "In a later version each one becomes a gap record for the codebase.")

STEPS = {"parse": "Parsing", "review": "Reviewer check", "resolve": "Applying answers"}


def render_usage(usage: list) -> None:
    if not usage:
        st.caption("No model calls were made for this formulation.")
        return
    cached = sum(1 for u in usage if u.cache_hit)
    columns = st.columns(4)
    columns[0].metric("Input tokens", f"{sum(u.input_tokens for u in usage):,}")
    columns[1].metric("Output tokens", f"{sum(u.output_tokens for u in usage):,}")
    columns[2].metric("Model calls", len(usage))
    columns[3].metric("From local cache", f"{cached} of {len(usage)}")
    st.dataframe(
        [{"Step": STEPS.get(u.step, u.step), "Model": u.model, "Input tokens": u.input_tokens,
          "Output tokens": u.output_tokens, "From cache": u.cache_hit} for u in usage],
        hide_index=True,
        column_config={"From cache": st.column_config.CheckboxColumn(
            "From cache", help="Reused a saved response; no request was sent.")},
    )
    if cached:
        st.caption("Cached calls reused a saved response, so no request was sent and no tokens were spent.")

REQUEST_STATES = {
    "not_sent": "No request reached Anthropic.",
    "attempted": "A request to Anthropic was attempted, but no response came back.",
    "response_received": "Anthropic received the request and responded.",
    "unknown": "It is not known whether a request reached Anthropic.",
}
KEY_CODES = ("missing_api_key", "authentication_failed")


def _key_help() -> None:
    with st.expander("How the API key reaches the app"):
        st.markdown(
            "The key is read from the repository's `.env` file by `./docker/compose` when the "
            "container is created. Editing `.env` does not reach a running container: recreate it "
            "from the repository root, then press Retry.")
        st.code("./docker/compose up -d --force-recreate", language="bash")
        st.warning("Recreating the container stops any formulation that is still working. Those "
                   "show as failed afterwards and can be retried.", icon=":material/warning:")


def render_failure(failure, error: str | None) -> None:
    if error:
        st.error(error, icon=":material/error:")
    if failure is not None:
        stage = STEPS.get(failure.stage, failure.stage)
        st.error(md(failure.message), title=f"{stage} failed", icon=":material/error:")
        st.caption(f"{REQUEST_STATES.get(failure.request_state, REQUEST_STATES['unknown'])} "
                   f"Error code: `{failure.code}`.")
        st.markdown(f"**What to do:** {md(failure.next_step)}")
        if failure.code in KEY_CODES:
            _key_help()
    if not error and failure is None:
        st.error("This step failed without a recorded reason. Retry the step.", icon=":material/error:")


# Status / date labels shared across pages.
"""The state badges, origin labels and timestamps used on every page."""
from datetime import datetime



LABELS: dict[str, tuple[str, str]] = {
    "working": ("Working", "blue"),
    "needs_input": ("Needs your input", "orange"),
    "ready": ("Ready for approval", "green"),
    "unsupported": ("Not supported", "violet"),
    "failed": ("Failed", "red"),
    "approved": ("Approved", "gray"),
    "abandoned": ("Abandoned", "gray"),
}

_ICONS = {
    "working": ":material/progress_activity:",
    "needs_input": ":material/help:",
    "ready": ":material/check_circle:",
    "unsupported": ":material/block:",
    "failed": ":material/error:",
    "approved": ":material/verified:",
    "abandoned": ":material/archive:",
}


def status_label(state: str) -> str:
    return LABELS.get(state, (state.replace("_", " ").capitalize(), "gray"))[0]


def status_badge(state: str) -> None:
    st.badge(status_label(state), icon=_ICONS.get(state), color=LABELS.get(state, ("", "gray"))[1])


def run_badge(run_state: str) -> None:
    """A solver run's state, shown with the formulation badge of the same meaning."""
    status_badge({"completed": "approved", "failed": "failed", "interrupted": "failed"}.get(run_state, "working"))


ORIGINS = {"brief": ("From a brief", ":material/edit_note:"),
           "benchmark": ("Benchmark", ":material/science:"),
           "simulation": ("Simulated", ":material/slideshow:")}


def status_origin(kind: str) -> tuple[str, str]:
    """(label, icon) for a formulation's origin."""
    return ORIGINS.get(kind, (kind, ":material/description:"))


def status_when(stamp: str) -> str:
    try:
        return datetime.fromisoformat(stamp).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return stamp or "unknown time"


# Reviewer clarification controls.
"""The reviewer's questions for one round, answered in place."""





def answer_key(fid: str, round_index: int, question_key: str) -> str:
    """Session-state key of one answer box; the walkthrough fills boxes through it."""
    return f"answer_{fid}_{round_index}_{question_key}"


def _other(options: list[str]) -> str | None:
    return next((o for o in options if o.strip().lower().startswith("other")), None)


def _example_target(question, key: str) -> dict[str, str] | None:
    """Widget values that put th7629e example answer in place, or None when it cannot be."""
    example = question.example_answer
    if question.answer_type != "single_choice" or not question.options:
        return {key: example}
    match = next((o for o in question.options if o.strip().lower() == example.strip().lower()), None)
    if match is not None:
        return {key: match}
    other = _other(question.options)
    return {key: other, f"{key}_other": example} if other else None


def _use_example(values: dict[str, str]) -> None:
    st.session_state.update(values)


def _question(fid: str, round_index: int, index: int, question) -> str | None:
    key = answer_key(fid, round_index, question.key)
    with st.container(border=True):
        st.markdown(f"**{index}. {md(question.prompt)}**")
        if question.why:
            st.caption(md(question.why))
        if question.answer_type == "single_choice" and question.options:
            choice = st.radio("Your answer", question.options, index=None, key=key, format_func=md,
                              label_visibility="collapsed")
            other = _other(question.options)
            if choice is not None and choice == other:
                text = st.text_input("Describe your answer", key=f"{key}_other")
                answer = text.strip()
            else:
                answer = choice or ""
        else:
            answer = st.text_area("Your answer", key=key, height=90, label_visibility="collapsed",
                                  placeholder="Type your answer").strip()
        if question.example_answer:
            target = _example_target(question, key)
            with st.container(border=True):
                st.caption(f"Example answer: {md(question.example_answer)}")
                if target is not None:
                    st.button("Use this example", key=f"example_{key}", on_click=_use_example, args=(target,))
    return answer or None


def render_questions(fid: str, questions: list, round_index: int) -> dict[str, str] | None:
    answers = {}
    for index, question in enumerate(questions, 1):
        answer = _question(fid, round_index, index, question)
        if answer:
            answers[question.key] = answer
    st.caption("Answer what you can. The reviewer then checks the updated specification "
               "and asks again about anything still missing.")
    if st.button("Submit answers", type="primary", key=f"submit_{fid}_{round_index}"):
        return answers
    return None
