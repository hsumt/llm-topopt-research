# Packet 5 — Detailed, behavior-preserving repository refactor

## Why this scope?

The October 27 uploaded bundle has 51 Python source files, including obsolete duplicate widgets. Packet 4 removed four obsolete widgets (47). Packet 5 reduces it further to **41** by consolidating small Streamlit pages and widgets, while extracting the run/approval API from the 846-line formulation API. This changes organization rather than physics.

## Exact changes

1. **Navigation pages:** The five ~25–85-line page scripts (`home`, `new_problem`, `benchmark`, `batch`, `jobs`) are functions in `project/ui/pages/entry.py`. Former page bodies were moved with their callbacks and controls intact. `routes.py` registers them as Streamlit callable `Page` objects with their previous URL pathnames. `app.py` uses those existing objects. The three long workflows (`formulation`, `approval`, `flow`) remain separate page scripts. This avoids one giant UI script.
2. **Status and diagnostics:** `job_status.py` is retired. Its state-to-label mapping, badge colors, origin, run badge and timestamp formatting live with the existing diagnostics in `components/diagnostics.py`. Only call-site names changed (`status_badge`, `status_label`, `status_origin`, `status_when`). State values and badge colors are identical.
3. **Questions:** `questions_form.py` is retired; the question widgets and session-state answer keys live in `components/diagnostics.py` as `render_questions()` and `answer_key()`. The question text, answer handling, and submission behavior were moved without changing the model or review rules.
4. **Specification/approval display:** `plan_view.py` is retired. It used the same units/formatting helpers as `spec_view.py`; the plan table, budget text, solver inputs and hash are now beside that code in `spec_view.render_plan()`. No approval data were modified.
5. **API separation:** `ui/api.py` retains formulation state, background parsing, corrections and prechecks. The former `flow_version()`, `run_actions()`, `run_info()`, `plan_entry()`, `approve()`, `approve_and_run()`, `launch()`, `get_approval()` and `list_approvals()` implementations now live in `ui/run_api.py`. `ui/api.py` re-exports these names exactly, so callers, plan hashes, and saved-session formats are unchanged. The same thread lock and storage functions are used to protect approval and launching.
6. **Process-flow code links:** Three source anchors in `ui/flow_model.py` were redirected from the old API file to `run_api.py`, so the approval/audit evidence still links to the implementation.
7. **Packet 4 UI carried forward:** Compact Overview/Full specification/Evidence views, grouped benchmark cards, 2D density default and optional interactive 3D retained. Four redundant widgets from before Packet 4 are retired if still present.
8. **Preservation:** `project/solver/`, `project/models.py`, `project/lbracket.py`, `project/ai.py`, `project/prompts.py`, `project/workflow.py`, `project/trace.py`, and `project/execution.py` are not edited. No FEM weak form, material interpolation, sensitivities, operator, or level-set initialization is changed.

## Files deleted

- `project/ui/components/failure_view.py`, `gap_report.py`, `issues_view.py`, `usage_view.py` — obsolete after Packet 3 diagnostics consolidation.
- `project/ui/components/job_status.py`, `plan_view.py`, `questions_form.py` — merged as described above.
- `project/ui/pages/home.py`, `new_problem.py`, `benchmark.py`, `batch.py`, `jobs.py` — moved to callable functions.

## Files added

- `project/ui/pages/entry.py`
- `project/ui/run_api.py`
- `docs/PACKET5_CHANGELOG.md`, `verify_packet5.py` (documentation/tests only).

## Verification evidence

The offline tests exercise all ten case specifications and `run_plan()` as one-iteration approvals, the persisted single approval and run-action state, and the callable page routing. Python syntax checks apply to all files. The installer verifies old checksums and preserves full backups. No native DOLFINx or browser test was possible in the authoring environment, so a one-time app navigation check remains. Do not interpret this refactor as new evidence of numerical convergence.

## Why not consolidate further yet?

`project/trace.py` and `project/ui/flow_model.py` preserve the project's research-grade provenance evidence. `project/solver/lbracket2d/pyfea.py` contains literature-derived sensitivities. Further merges would obscure the mathematical/verification boundaries; deleting or rewriting them without a golden numerical suite would be counterproductive. The remaining large `lbracket.py` capability checker should be optimized for clarity only after equivalence tests exist for supported and rejected specifications.

## Known risk

Callable pages replace file-backed small pages. Streamlit officially supports callable `st.Page` destinations in navigation, `st.switch_page`, and `st.page_link`, but this was not browser-tested in the user's version. The installer can be rolled back using its backup. Previous external bookmarks to URLs such as `/benchmark` and `/new_problem` should remain stable; browser behavior requires the one-time manual check.
