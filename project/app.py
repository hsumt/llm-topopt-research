"""ATO Streamlit entry point. Pages live in project/ui/pages and call project.services.formulations (and project.ui.flow_model)."""
import streamlit as st

from project.ui import routes

st.set_page_config(page_title="ATO", page_icon="⚙️", layout="wide")

st.navigation([
    routes.HOME,
    routes.NEW_PROBLEM,
    routes.BENCHMARKS,
    st.Page(
        "ui/pages/experiment_lab.py",
        title="Experiment lab",
        icon=":material/science:",
    ),
    st.Page(
        "ui/pages/explainer.py",
        title="Explain decisions",
        icon=":material/forum:",
    ),
    st.Page(
        "ui/pages/composer_lab.py",
        title="FEniCSx Composer",
        icon=":material/account_tree:",
    ),
    routes.BATCH,
    routes.JOBS,
    st.Page(routes.FLOW, title="Process flow", icon=":material/account_tree:"),
    st.Page(routes.FORMULATION, title="Formulation", visibility="hidden"),
    st.Page(routes.APPROVAL, title="Approval", visibility="hidden"),
]).run()
