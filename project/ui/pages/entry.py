"""Small navigation pages. One function per page; no top-level Streamlit side effects.

Streamlit executes only the selected callable. Pages keep the same URL paths.
"""



def home():
    """Home: what ATO does and where to start."""
    from collections import Counter

    import streamlit as st

    from project.services import formulations as api
    from project.ui import routes
    from project.ui.components import diagnostics

    CARDS = [
        ("Run a benchmark", ":material/science:", routes.BENCHMARKS, "Choose a benchmark",
         "Use a documented case: no model calls, straight to approval."),
        ("New problem", ":material/edit_note:", routes.NEW_PROBLEM, "Describe a problem",
         "Describe a design problem; the system builds a specification and asks for what is missing. "
         "Runs in the background."),
        ("Batch", ":material/stacks:", routes.BATCH, "Open batch",
         "Approve several ready formulations together."),
        ("Jobs", ":material/list_alt:", routes.JOBS, "Open jobs",
         "Formulations in progress, waiting for you, ready, or approved."),
    ]

    st.title("Agentic Topology Optimization")
    st.write("Turn a design problem into an explicit specification and approved solver inputs. "
             "Choose where to start below.")

    for row in (CARDS[:2], CARDS[2:]):
        for column, (title, icon, page, action, description) in zip(st.columns(2), row):
            with column, st.container(border=True, height="stretch"):
                st.subheader(title, icon=icon)
                st.write(description)
                kind = "primary" if page == routes.NEW_PROBLEM else "secondary"
                if st.button(action, key=f"home_{page}", type=kind, icon=":material/arrow_forward:"):
                    st.switch_page(page)

    st.subheader("Your formulations")
    counts = Counter(f.state for f in api.list_formulations())
    if not counts:
        st.caption("None yet. Run a benchmark or describe a new problem to create one.")
    else:
        with st.container(horizontal=True, gap="medium"):
            for state in api.STATES:
                if counts[state]:
                    with st.container(width="content", gap="xsmall"):
                        diagnostics.status_badge(state)
                        st.page_link(routes.JOBS, label=f"{counts[state]} in Jobs",
                                     icon=":material/arrow_forward:", query_params={"show": state})

    st.caption("Approved plans run from their approval record or formulation page. "
               "Post-solve diagnosis is not connected yet.")


def new_problem():
    """New problem: describe a design problem and start a formulation."""
    import streamlit as st

    from project.services import formulations as api
    from project.ui import routes


    def _fill_example() -> None:
        example = api.EXAMPLES.get(st.session_state.get("new_example"))
        if example:
            st.session_state.new_brief = example["request"]
            st.session_state.new_context = example["context"] or ""


    def _insert_outline() -> None:
        st.session_state.new_brief = api.with_outline(st.session_state.get("new_brief") or "")


    if st.session_state.pop("new_started", False):
        st.session_state.new_brief = st.session_state.new_context = ""

    st.title("New problem")
    st.write("Describe the problem in your own words. Leave out what you do not know; "
             "the system asks instead of guessing.")

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.selectbox("Start from an example (optional)", list(api.EXAMPLES), index=None,
                     placeholder="Choose an example", key="new_example", width=480)
        st.button("Fill in example", on_click=_fill_example, disabled=not st.session_state.get("new_example"),
                  help="Replaces the design problem and references below with the chosen example.")

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.markdown("**Design problem**")
        st.button("Insert outline", on_click=_insert_outline, icon=":material/format_list_bulleted:",
                  help="Adds section headings to the box. Fill in what you know and leave the rest empty; "
                       "empty headings are ignored.")
    headings = " · ".join(label for label, _ in api.OUTLINE)
    brief = st.text_area("Design problem", key="new_brief", height=260, persist_state="session",
                         label_visibility="collapsed",
                         placeholder=f"Write in any order. Useful topics: {headings}.")

    with st.expander("References and conventions (optional)", expanded=bool(st.session_state.get("new_context"))):
        context = st.text_area("References and conventions", key="new_context", height=110, persist_state="session",
                               label_visibility="collapsed",
                               placeholder="Coordinate axes and origin, the drawing or CAD that sets the dimensions, "
                                           "material datasheets, interfaces with other parts.")

    st.caption("Method: level set (ParaLeSTO, provisional), the only method connected. "
               "Its settings appear on the approval page.")

    if st.button("Start formulation", type="primary", icon=":material/play_arrow:"):
        try:
            fid = api.start_formulation(brief or "", context)
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
        else:
            st.session_state.new_started = True
            st.switch_page(routes.FORMULATION, query_params={"fid": fid})

    st.caption(f"Uses {api.MODEL}. Each formulation runs in the background, so you can start several and track them in Jobs.")


def benchmark():
    """Browse documented benchmark cases, without calling an LLM."""
    import streamlit as st

    from project.services import formulations as api
    from project.ui import routes


    def _family(case_id: str) -> str:
        name = case_id.lower()
        if "mbb" in name:
            return "MBB"
        if "cantilever" in name:
            return "Cantilever"
        return "L-bracket"


    st.title("Benchmark library")
    st.caption("10 deterministic starting cases · one shared structural solver · no model calls")
    benchmarks = api.list_benchmarks()
    if not benchmarks:
        st.info("No benchmarks have been configured.")
        st.stop()

    search_col, family_col = st.columns([2, 1], gap="medium")
    with search_col:
        query = st.text_input("Find a case", placeholder="Search geometry, loads or supports...")
    with family_col:
        family = st.selectbox("Problem family", ("All", "L-bracket", "Cantilever", "MBB"))

    visible = [case for case in benchmarks
               if (family == "All" or _family(case.id) == family)
               and (not query.strip() or query.lower().strip() in
                    f"{case.id} {case.title} {case.description}".lower())]
    st.caption(f"{len(visible)} of {len(benchmarks)} cases")

    if not visible:
        st.info("No matching configurations. Try another search or family.")

    for offset in range(0, len(visible), 2):
        for column, case in zip(st.columns(2, gap="medium"), visible[offset:offset + 2]):
            with column, st.container(border=True):
                st.caption(f"{_family(case.id)} · `{case.id}`")
                st.markdown(f"**{case.title}**")
                st.write(case.description)
                if st.button("Review configuration", key=f"benchmark_{case.id}",
                             icon=":material/arrow_forward:", use_container_width=True):
                    try:
                        fid = api.start_benchmark(case.id)
                    except (ValueError, RuntimeError) as error:
                        st.error(str(error))
                    else:
                        st.switch_page(routes.APPROVAL, query_params={"fids": fid})


def batch():
    """Batch: choose several ready formulations and review them for one approval."""
    import hashlib

    import streamlit as st

    from project.services import formulations as api
    from project.ui import routes
    from project.ui.components import diagnostics

    st.title("Batch")
    st.write("Select the ready formulations to approve together, then review them.")

    ready = [f for f in api.list_formulations() if f.state == "ready"]

    if not ready:
        st.info("No formulation is ready for approval. A formulation becomes ready once every "
                "decision and value it needs is settled.")
        with st.container(horizontal=True):
            st.page_link(routes.BENCHMARKS, label="Use a benchmark", icon=":material/science:")
            st.page_link(routes.NEW_PROBLEM, label="Describe a new problem", icon=":material/edit_note:")
            st.page_link(routes.JOBS, label="Formulations waiting for your input", icon=":material/list_alt:",
                         query_params={"show": "needs_input"})
    else:
        rows = [{"Title": f.title, "Source": diagnostics.status_origin(f.origin)[0], "Updated": diagnostics.status_when(f.updated_at),
                 "Id": f.fid[:8]} for f in ready]
        # The key follows the list, so a changed list starts with a clean selection.
        listing = hashlib.sha1(",".join(f.fid for f in ready).encode()).hexdigest()[:12]
        event = st.dataframe(rows, hide_index=True, on_select="rerun", selection_mode="multi-row",
                             key=f"batch_{listing}", column_config={"Id": st.column_config.TextColumn(width="small")})
        selected = [ready[i].fid for i in event.selection.rows]
        label = f"Review {len(selected)} selected for approval" if selected else "Review selected for approval"
        if st.button(label, type="primary", disabled=not selected, icon=":material/fact_check:"):
            st.switch_page(routes.APPROVAL, query_params={"fids": ",".join(selected)})

    benchmarks = api.list_benchmarks()
    if benchmarks:
        with st.expander("Add a benchmark to this list", icon=":material/add:"):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                choice = st.selectbox("Benchmark", benchmarks, format_func=lambda b: b.title, key="batch_benchmark")
                add = st.button("Add", key="batch_add")
            if add:
                try:
                    api.start_benchmark(choice.id)
                except (ValueError, RuntimeError) as error:
                    st.error(str(error))
                else:
                    st.rerun()

    st.caption("Sweeps (one plan expanded into several variants) are not built yet.")


def jobs():
    """Jobs: every formulation with its state, and every recorded approval."""
    import streamlit as st

    from project.services import formulations as api
    from project.services import runs as run_api
    from project.ui import routes
    from project.ui.components import diagnostics
    from project.ui.components.spec_view import md

    FILTERS = {
        "all": ("All", api.STATES),
        "working": ("Working", ("working",)),
        "needs_input": ("Needs your input", ("needs_input",)),
        "ready": ("Ready", ("ready",)),
        "problems": ("Not supported / Failed", ("unsupported", "failed")),
        "closed": ("Closed", ("approved", "abandoned")),
    }


    def _plain(text: str, limit: int = 90) -> str:
        """Model- or user-written text shown literally in a Markdown label."""
        return md(text if len(text) <= limit else text[:limit - 1] + "…")


    def _signature(items: list) -> tuple:
        return tuple((f.fid, f.state, f.step) for f in items)


    @st.fragment(run_every=3)
    def _watch(signature: tuple) -> None:
        st.caption(":material/autorenew: This list refreshes while a formulation is working.")
        if _signature(api.list_formulations()) != signature:
            st.rerun()


    st.title("Jobs")
    st.write("Every formulation and its state. Open one to answer its questions, fix it, or approve it.")

    formulations = api.list_formulations()
    counts = {key: sum(f.state in states for f in formulations) for key, (_, states) in FILTERS.items()}
    shown = st.query_params.get("show", "all")
    initial = shown if shown in FILTERS else next(
        (key for key, (_, states) in FILTERS.items() if key != "all" and shown in states), "all")
    choice = st.segmented_control("Show", list(FILTERS), default=initial, required=True, key="jobs_filter",
                                  format_func=lambda key: f"{FILTERS[key][0]} ({counts[key]})") or "all"
    if choice == "all":
        st.query_params.pop("show", None)
    else:
        st.query_params["show"] = choice

    if any(f.state == "working" for f in formulations):
        _watch(_signature(formulations))

    items = [f for f in formulations if f.state in FILTERS[choice][1]]
    if not formulations:
        st.info("No formulations yet. Describe a new problem, or use a benchmark to go straight to approval.")
        with st.container(horizontal=True):
            st.page_link(routes.NEW_PROBLEM, label="Describe a new problem", icon=":material/edit_note:")
            st.page_link(routes.BENCHMARKS, label="Use a benchmark", icon=":material/science:")
    elif not items:
        st.caption("No formulations in this group.")
    for f in items:
        origin, icon = diagnostics.status_origin(f.origin)
        with st.container(border=True):
            left, middle, right = st.columns([6, 2, 3], vertical_alignment="center")
            with left:
                st.page_link(routes.FORMULATION, label=_plain(f.title), icon=icon, query_params={"fid": f.fid})
                if f.step:
                    st.caption(f.step)
            with middle:
                diagnostics.status_badge(f.state)
            right.caption(f"{origin} · updated {diagnostics.status_when(f.updated_at)} · id {f.fid[:8]}")

    st.subheader("Approvals")
    approvals = run_api.list_approvals()
    if not approvals:
        st.caption("No approvals recorded yet. Approve a ready formulation from its page, or several together in Batch.")
    for approval in approvals:
        titles = [e.title for e in approval.entries] or ["Approval"]
        title = _plain(titles[0], 70) + (f" and {len(titles) - 1} more" if len(titles) > 1 else "")
        kind = "Single plan" if approval.kind == "single" else f"Batch of {len(approval.entries)} plans"
        with st.container(border=True):
            left, right = st.columns([6, 5], vertical_alignment="center")
            left.page_link(routes.APPROVAL, label=title, icon=":material/verified:",
                           query_params={"aid": approval.approval_id})
            right.caption(f"{kind} · approved by {_plain(approval.approver)} · {diagnostics.status_when(approval.approved_at)}")
    if approvals:
        st.caption("Each approved plan starts at most one solver run.")

