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
