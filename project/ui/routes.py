"""Registered Streamlit destinations shared by navigation and page links.

Tiny utility pages use callables in entry.py; the three substantial workflows
remain independent page scripts. URLs are held stable explicitly.
"""
import streamlit as st
from project.ui.pages import entry

HOME = st.Page(entry.home, title="Home", icon=":material/home:", default=True)
NEW_PROBLEM = st.Page(entry.new_problem, title="New problem", icon=":material/edit_note:", url_path="new_problem")
BENCHMARKS = st.Page(entry.benchmark, title="Benchmarks", icon=":material/science:", url_path="benchmark")
BATCH = st.Page(entry.batch, title="Batch", icon=":material/stacks:", url_path="batch")
JOBS = st.Page(entry.jobs, title="Jobs", icon=":material/list_alt:", url_path="jobs")
FLOW = "ui/pages/flow.py"
FORMULATION = "ui/pages/formulation.py"
APPROVAL = "ui/pages/approval.py"
