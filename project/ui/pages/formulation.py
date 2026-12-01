"""One formulation: its specification, the pre-solve check, and what it needs next."""
import matplotlib.pyplot as plt
import streamlit as st

from project.services import formulations as api
from project.services import runs as run_api
from project.ui import routes
from project.ui.components import (diagnostics, spec_view, result_view)
from project.ui.components.spec_view import md

NEXT = {
    "working": "The system is working on this formulation in the background; this page updates by itself.",
    "needs_input": "The specification is incomplete: answer the questions below or add information.",
    "ready": "The pre-solve check passed: check the specification and solver blocks below, then review and approve.",
    "unsupported": ("The connected solver cannot run this specification as stated: change the requirement under "
                    "\"Add information or a correction\" below, or abandon it."),
    "failed": "The last step did not finish: read what happened below, then retry.",
    "approved": "This formulation is approved; its approval record holds the exact plan.",
    "abandoned": "This formulation was abandoned and is kept for reference only.",
}
NO_QUESTIONS = "The specification is incomplete: add the missing information below."
EDITABLE = ("needs_input", "unsupported", "ready")


def _label(key: str, prompts: dict[str, str]) -> str:
    return "Added information or correction" if key == api.ADDED_INFORMATION_KEY else prompts.get(key, key)


@st.fragment(run_every=2)
def _watch(fid: str, updated_at: str) -> None:
    current = api.get(fid)
    if current is None or current.state != "working" or current.updated_at != updated_at:
        st.rerun()


def _geometry(fid: str, session) -> None:
    spec = session.spec
    st.subheader("Geometry preview")
    preview = api.element_preview(session)
    if preview is not None:
        result_view.render(preview["density"], cut_cells=preview["cut_cells"], key=f"preview_{fid}",
                           title=f"Starting design · {preview['mesh'][0]} × {preview['mesh'][1]} elements")
        st.caption("One cube per element: the design the solver starts from, computed by ParaLeSTO from the "
                   "solver inputs (identical to the run's iteration 0).")
    else:
        try:
            figure = api.preview(spec)
        except Exception:
            figure = None
        if figure is None:
            st.caption("Not enough geometry is stated to draw a preview.")
        else:
            st.pyplot(figure, width="stretch")
            plt.close(figure)
    with st.expander("Problem structure"):
        st.graphviz_chart(api.graph(spec), width="stretch")
    st.page_link(routes.FLOW, label="See how this was derived (process flow)", icon=":material/account_tree:",
                 query_params={"fid": fid})
    st.page_link(
        "ui/pages/explainer.py",
        label="Ask why this decision was made",
        icon=":material/forum:",
        query_params={"fid": fid},
    )


def _precheck(formulation, check) -> None:
    fid, state, session = formulation.fid, formulation.state, formulation.session
    st.subheader("Pre-solve check")
    if check.ready:
        st.success("Every required input is stated and the connected solver can run this specification.")
        spec_view.block_table(check.block_config)
        if state == "ready" and st.button("Review and approve", type="primary", icon=":material/task_alt:"):
            st.switch_page(routes.APPROVAL, query_params={"fids": fid})
        return
    diagnostics.render_issues(check.blockers)
    diagnostics.render_gaps(check.blockers.get("unsupported") or [])
    issues = any(check.blockers.values())
    if not issues and not check.questions:
        st.info("The check did not pass, but no specific issue was recorded."
                + (" Add information or a correction below." if state in EDITABLE else ""))
    if state in ("needs_input", "unsupported"):
        st.caption("If the solver contract was recently updated, refresh deterministic checks "
                   "without another model request.")
        if st.button("Recheck locally (no AI call)", key=f"recheck_{fid}", icon=":material/refresh:"):
            try:
                api.recheck(fid)
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
            else:
                st.rerun()
    # A local recheck retains prior reviewer concerns. Offer one explicit paid
    # re-review rather than hiding unresolved engineering questions.
    model_blockers = any(item.origin == "model" for group in check.blockers.values() for item in group)
    if state in ("needs_input", "unsupported") and model_blockers:
        st.caption("Local recheck does not clear existing AI reviewer questions. "
                   "After the numerical fields are corrected, refresh the review explicitly if needed.")
        if st.button("Refresh engineering reviewer (AI call)", key=f"refresh_review_{fid}"):
            try:
                api.refresh_reviewer(fid)
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
            else:
                st.rerun()
    if state != "needs_input":
        return
    if not check.questions:
        if issues:
            st.caption("No questions were generated for these issues. "
                       "Use \"Add information or a correction\" below to resolve them.")
        return
    st.subheader("Questions")
    _walkthrough(fid, check.questions, len(session.revisions))
    answers = diagnostics.render_questions(fid, check.questions, len(session.revisions))
    if answers is not None:
        try:
            api.answer(fid, answers)
        except (ValueError, RuntimeError) as error:
            st.error(str(error))
        else:
            st.rerun()


def _walkthrough(fid: str, questions, round_index: int) -> None:
    """Prepared answers for walkthrough examples: fill the matching answer boxes in one click."""
    prepared = api.walkthrough_answers(fid)
    if not prepared:
        return
    matching = {q.key: prepared[q.key] for q in questions if q.key in prepared}

    def fill() -> None:
        for key, value in matching.items():
            st.session_state[diagnostics.answer_key(fid, round_index, key)] = value

    with st.expander("Walkthrough: prepared answers", expanded=True, icon=":material/school:"):
        st.caption("This brief is a walkthrough example with answers prepared in advance. "
                   "Answers for code-check questions can be filled automatically; reviewer questions vary, "
                   "so their prepared answers are shown for you to copy if they fit.")
        for key, value in prepared.items():
            st.markdown(f"**{md(key)}**: {md(value)}")
        st.button("Fill prepared answers", on_click=fill, disabled=not matching, icon=":material/edit:",
                  help="Puts the prepared answers into the matching boxes below. Review them before submitting.")


def _run(fid: str, record) -> None:
    """Run the approved plan and show its live status and results."""
    st.subheader("Run")
    notice = st.session_state.get("run_notices", {}).pop(fid, None)
    if notice:
        st.error(f"Approved, but the run did not start: {notice}")
    actions = run_api.run_actions(fid)
    info = run_api.run_info(fid)
    if actions["can_run"]:
        entry = next((e for e in record.entries if e.fid == fid), None) if record else None
        budget = entry.budget if entry else {}
        st.write(f"The approved plan has not run yet: {spec_view.budget_text(budget)}.")
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button("Run approved plan", type="primary", icon=":material/play_arrow:"):
                try:
                    run_api.launch(fid)
                except (ValueError, RuntimeError, OSError) as error:
                    st.error(str(error))
                else:
                    st.rerun()
            _approve_again(fid, "Change the budget (approve again)")
    if info is None:
        return
    st.page_link(routes.FLOW, label="Follow this run in the process flow", icon=":material/account_tree:",
                 query_params={"fid": fid})
    if info["pending"]:
        st.caption("Previous run, from an earlier approval:")
    if info["state"] in ("starting", "running"):
        _run_live(fid)
    else:
        _run_result(fid, info)
        if not info["pending"] and actions["can_reapprove"]:
            _approve_again(fid, "Approve another run")


def _approve_again(fid: str, label: str) -> None:
    st.page_link(routes.APPROVAL, label=label, icon=":material/task_alt:", query_params={"fids": fid})


@st.fragment(run_every=3)
def _run_live(fid: str) -> None:
    info = run_api.run_info(fid)
    if info is None or info["state"] not in ("starting", "running"):
        st.rerun()   # the whole page: a finished run is drawn once, without refreshing
    _run_result(fid, info)
    st.caption(("ParaView is rendering the result. " if info["paraview"]["rendering"] else "")
               + "Refreshing every 3 s while the run is active.")


def _history_csv(rows: list[dict]) -> str:
    """Export exactly the recorded evaluation history; no convergence claim."""
    import csv
    from io import StringIO

    output = StringIO()
    columns = ("iteration", "volume_fraction", "compliance", "stress_pnorm_pa")
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _run_result(fid: str, info: dict) -> None:
    rows = info["history"]
    budget = info.get("budget")
    with st.container(horizontal=True, vertical_alignment="center"):
        diagnostics.run_badge(info["state"])
        st.caption(f"{len(rows)}{f' / {budget}' if budget else ''} evaluations · run {info['run']}")
    if info.get("reason"):
        st.warning(info["reason"])
    if info.get("log_tail") and info["state"] in ("failed", "interrupted"):
        with st.expander("Failure details", expanded=True):
            st.code(info["log_tail"], language=None)

    if rows:
        last = rows[-1]
        volume_limit = info.get("config", {}).get("volume_fraction")
        metrics = st.columns(3)
        metrics[0].metric("Material fraction", f"{last['volume_fraction']:.4f}",
                          help=f"Constraint: ≤ {volume_limit}" if volume_limit is not None else None)
        metrics[1].metric("Compliance", f"{last['compliance']:.5g}")
        stress_limit = info.get("config", {}).get("stress_limit_pa")
        metrics[2].metric("Stress p-norm", f"{last['stress_pnorm_pa'] / 1e6:.2f} MPa",
                          help=f"Constraint: ≤ {stress_limit / 1e6:g} MPa" if stress_limit else "Diagnostic only; no active stress limit")

    frames = info.get("frames") or []
    if frames:
        options = [frame["iteration"] for frame in frames]
        picked = st.select_slider("Design iteration", options, value=options[-1], key=f"frame_{fid}",
                                  help="Saved densities from the evaluated design, not necessarily the post-update geometry.")
        frame = frames[options.index(picked)]
        title = f"Iteration {picked} · {frame['boundary_points']} boundary points"
        # A 2D view is the faithful default for a 2D plane-stress problem and avoids
        # spawning a 1,000+-cube browser component on every page load.
        result_view.render_density(frame["density"], cut_cells=info["cut_cells"], title=title)
        with st.expander("Interactive 3D element view (optional)"):
            if st.checkbox("Load 3D viewer", key=f"show_3d_{fid}", value=False,
                           help="Extrudes each 2D cell to unit display thickness; does not represent a 3D FE model."):
                result_view.render(frame["density"], cut_cells=info["cut_cells"],
                                   key=f"{fid}_{picked}", title=title)
        paraview = info.get("paraview") or {}
        pv_frames = paraview.get("frames") or []
        if pv_frames:
            pv_options = [frame["iteration"] for frame in pv_frames]
            nearest = min(pv_options, key=lambda iteration: abs(iteration - picked))
            with st.expander("ParaView render"):
                st.image(pv_frames[pv_options.index(nearest)]["path"],
                         caption=f"Element densities from iteration {nearest}; no smoothing.")
        # No warning for a missing OPTIONAL renderer when the 2D plot works.

    if rows:
        with st.expander("Convergence history and numerical evidence"):
            metric = st.radio("Metric", ("Volume fraction", "Compliance", "Stress p-norm (MPa)"),
                              horizontal=True, key=f"metric_{fid}")
            measure = {"Volume fraction": "volume_fraction", "Compliance": "compliance",
                       "Stress p-norm (MPa)": "stress_pnorm_pa"}[metric]
            scale = 1e-6 if measure == "stress_pnorm_pa" else 1.0
            st.line_chart({metric: [row[measure] * scale for row in rows]}, height=220)
            st.download_button("Download recorded history (CSV)", data=_history_csv(rows),
                               file_name=f"{info['run']}_history.csv", mime="text/csv",
                               key=f"download_history_{fid}")
            st.caption("These values describe evaluated designs. An exhausted iteration budget does not prove convergence.")
    if info.get("log_tail") and info["state"] not in ("failed", "interrupted"):
        with st.expander("Solver log"):
            st.code(info["log_tail"], language=None)
    if info["state"] == "completed":
        st.caption("Execution completed. Numerical verification and optimization convergence are separate checks.")


def _add_information(fid: str, expanded: bool) -> None:
    with st.expander("Add information or a correction", expanded=expanded):
        st.caption("State a fact or correct the specification in plain language. "
                   "The system applies it and checks the specification again.")
        text = st.text_area("Information or correction", key=f"information_{fid}", label_visibility="collapsed",
                            placeholder="For example: the load acts in the negative y direction.")
        if st.button("Apply", key=f"apply_information_{fid}", icon=":material/edit:"):
            try:
                api.add_information(fid, text)
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
            else:
                st.rerun()


def _history(formulation) -> None:
    session = formulation.session
    with st.expander("History"):
        st.markdown("**Brief**")
        st.text(formulation.brief)
        st.markdown("**Context**")
        if formulation.context:
            st.text(formulation.context)
        else:
            st.caption("None given.")
        if session is None:
            return
        for number, revision in enumerate(session.revisions, 1):
            st.divider()
            st.markdown(f"**Round {number}**")
            prompts = {question.key: question.prompt for question in revision.questions}
            for question in revision.questions:
                st.markdown(md(question.prompt))
                answer = revision.answers.get(question.key)
                if answer:
                    st.text(answer)
                else:
                    st.caption("Not answered.")
            for key, answer in revision.answers.items():
                if key not in prompts:
                    st.markdown(md(_label(key, prompts)))
                    st.text(answer)
            changed = [".".join(str(part) for part in update.path) for update in revision.resolution.updates]
            st.caption(f"Changed in the specification: {', '.join(changed)}" if changed
                       else "No specification fields changed.")
        if session.pending_answers:
            st.divider()
            st.markdown("**Waiting to be applied**")
            st.caption("The step that applies these answers did not finish; Retry applies them again.")
            prompts = {question.key: question.prompt for question in session.review.questions}
            for key, answer in session.pending_answers.items():
                st.markdown(md(_label(key, prompts)))
                st.text(answer)


def _usage(session) -> None:
    with st.expander("Model usage"):
        diagnostics.render_usage(session.usage)


def _abandon(fid: str) -> None:
    st.divider()
    with st.popover("Abandon", icon=":material/block:"):
        st.warning("Abandon this formulation? It stays in Jobs for reference but can no longer be answered, "
                   "retried or approved.")
        if st.button("Yes, abandon it", key=f"abandon_yes_{fid}"):
            try:
                api.abandon(fid)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()


fid = st.query_params.get("fid")
formulation = api.get(fid) if fid else None
if formulation is None:
    st.title("Formulation")
    st.write("Open a formulation from Jobs or start a benchmark.")
    if fid:
        st.warning("No formulation with this id was found.")
    st.page_link(routes.JOBS, label="Go to Jobs", icon=":material/list_alt:")
    st.stop()

state, session = formulation.state, formulation.session
check = api.precheck(session) if session is not None and state not in ("working", "failed", "approved") else None
st.title(md(formulation.title))
with st.container(horizontal=True, vertical_alignment="center"):
    diagnostics.status_badge(state)
    st.caption(f"{diagnostics.status_origin(formulation.origin)[0]} · updated {diagnostics.status_when(formulation.updated_at)}")

# Navigation is lazy: only the selected view builds widgets. This prevents full
# specification, 3D geometry and provenance from crowding or slowing down Run.
view = st.radio("Formulation view", ("Overview", "Full specification", "Evidence"),
                horizontal=True, label_visibility="collapsed", key=f"form_view_{fid}")

if state == "working":
    _watch(fid, formulation.updated_at)

if view == "Overview":
    if state == "working":
        st.info(f"{formulation.step or 'Working'}…", icon=":material/progress_activity:")
    elif state == "failed":
        diagnostics.render_failure(session.failure if session else None, formulation.error)
        if st.button("Retry", type="primary", icon=":material/refresh:"):
            try:
                api.retry(fid)
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
            else:
                st.rerun()
    elif state == "approved":
        record = run_api.get_approval(formulation.approval_id) if formulation.approval_id else None
        if record:
            st.caption(f"Approved by {md(record.approver)} · {diagnostics.status_when(record.approved_at)}")
            st.page_link(routes.APPROVAL, label="Approved plan and parameters",
                         icon=":material/receipt_long:", query_params={"aid": record.approval_id})
        _run(fid, record)
    elif state == "abandoned":
        st.info(NEXT[state])

    if session is not None and session.parse_completed:
        st.divider()
        st.subheader("Problem at a glance")
        spec_view.render_summary(session.spec)
        if state == "working":
            st.caption("Showing the last saved specification; checks resume when the current step finishes.")
        elif state == "failed":
            st.caption("The pre-solve check will run again after a successful retry.")
        elif check is not None:
            _precheck(formulation, check)
            if state in EDITABLE:
                _add_information(fid, state == "unsupported" or
                                 (state == "needs_input" and not check.questions))
        st.caption("For all parameters, supports, and geometry, open **Full specification** above.")
    elif state != "working":
        st.caption("The brief has not been parsed into a saved specification yet.")
    if state not in ("working", "approved", "abandoned"):
        _abandon(fid)

elif view == "Full specification":
    if session is not None and session.parse_completed:
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.subheader("Engineering specification")
            spec_view.render(session.spec)
        with right:
            _geometry(fid, session)
    else:
        st.info("No parsed specification is available for this formulation yet.")

else:  # Evidence and provenance
    st.caption(f"Formulation id: `{fid}` · Created {diagnostics.status_when(formulation.created_at)}")
    st.page_link(routes.FLOW, label="Process flow and decision trace",
                 icon=":material/account_tree:", query_params={"fid": fid})
    _history(formulation)
    if session is not None:
        _usage(session)
    if state == "approved":
        info = run_api.run_info(fid)
        if info:
            with st.expander("Run receipt"):
                st.json({key: info.get(key) for key in ("run", "state", "budget", "config")})
