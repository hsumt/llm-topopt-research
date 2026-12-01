"""Process flow: how a formulation went from brief to approved plan, step by step."""
import importlib.util
import streamlit as st

from project.services import formulations as api
from project.services import runs as run_api
from project.ui import flow_model, routes
from project.ui.components import flow_canvas, diagnostics

def simulation_available() -> bool:
    """True where the local presentation demo (project/ui/demo.py, not in the repository) exists."""
    return importlib.util.find_spec("project.ui.demo") is not None


def start_simulation() -> str:
    """Run the pre-solve pipeline on the demo's scripted model replies and approve the result."""
    from project.ui import demo
    return demo.start_simulation()


st.title("Process flow")
st.write("Every step of a formulation, from the brief through approval to its run and results. "
         "Click a symbol to see exactly what ran; press Play to step through it.")

formulations = api.list_formulations()
fid = st.query_params.get("fid")
with st.container(horizontal=True, vertical_alignment="bottom"):
    options = {f.fid: f for f in formulations}
    choice = st.selectbox("Formulation", list(options), index=list(options).index(fid) if fid in options else None,
                          format_func=lambda k: f"{options[k].title} · {diagnostics.status_label(options[k].state)}"
                                                 f"{' · simulated' if options[k].origin == 'simulation' else ''}",
                          placeholder="Choose a formulation", width=560)
    # Only where the local presentation demo (project/ui/demo.py) is present.
    if simulation_available() and st.button(
            "Create a simulated run", icon=":material/slideshow:",
            help="Runs the real pre-solve code on scripted model replies. No API call is made."):
        st.query_params["fid"] = start_simulation()
        st.rerun()
if choice and choice != fid:
    st.query_params["fid"] = choice
    st.rerun()

if not fid or fid not in options:
    st.info("Choose a formulation.")
    st.stop()


@st.fragment(run_every=3)
def _watch(fid: str, version: tuple) -> None:
    if run_api.flow_version(fid) != version:
        st.rerun()


live = options[fid].state == "working" or run_api.run_actions(fid)["active"]
if live:
    # Redraw only when a step or the run changes state, so the canvas stays usable meanwhile.
    _watch(fid, run_api.flow_version(fid))
    st.caption(":material/autorenew: Updates as steps and the run progress.")
flow = flow_model.flow(fid)
if len(flow["nodes"]) <= 1:
    st.info("This formulation has no recorded steps yet.")
    st.stop()
flow_canvas.render(flow, fid)
st.caption("Drag to pan, scroll to zoom. Purple outlines are model steps, black are code, amber are the engineer. "
           "Model reasoning shown here is the model's own output, not verified fact.")
st.page_link(routes.FORMULATION, label="Open this formulation", icon=":material/description:", query_params={"fid": fid})
