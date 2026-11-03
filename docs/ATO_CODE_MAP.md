# ATO source map — after Packet 5

**Scope:** UI and workflow organization only. The user-approved numerical configurations, the DOLFINx/PyParaLeSTO solver, sensitivity routines, evidence storage, and agent prompts are unchanged.

**Before editing the actual repository, read its `AGENTS.md`.** The supplied ZIP bundle held `project/` source files only; the original instructions were not provided in the bundle.

## Five places you should know

| You want to… | File |
|---|---|
| Change problem/constraint representation and allowed inputs | `project/models.py`, `project/lbracket.py` |
| Change AI parser/reviewer language, schema propagation or clarification | `project/prompts.py`, `project/ai.py`, `project/workflow.py` |
| Change saved formulation state or requests | `project/ui/api.py` |
| Change approval, run state, result loading | `project/ui/run_api.py` (re-exported through `project/ui/api.py`) |
| Change numerical physics or design evolution | `project/solver/lbracket2d/main.py`, `supports.py`, `levelset.py`, `pyfea.py` |

## UI

- `project/app.py`: registers the pages and runs selected page. Do not put page logic here.
- `project/ui/routes.py`: public Streamlit Page destinations; keeps original URL pathnames. The five small utility pages are callable pages; links accept both Page objects and script paths.
- `project/ui/pages/entry.py`: `home()`, `new_problem()`, `benchmark()`, `batch()`, `jobs()`. Each function runs only when its page is selected.
- `project/ui/pages/formulation.py`: full engineering review workflow and its Overview/Full Specification/Evidence layout from Packet 4.
- `project/ui/pages/approval.py`: approval interaction and saved records.
- `project/ui/pages/flow.py`: process-flow page.
- `project/ui/components/diagnostics.py`: blocking issues, reviewer questions, badges, timestamps, API failures, usage.
- `project/ui/components/spec_view.py`: spec formatting and the approval-plan renderer. `render()` is for specs, `render_plan()` for approved plans.
- `project/ui/components/result_view.py`: numerical density and result display (unchanged since Packet 4).
- `project/ui/flow_model.py`, `project/ui/components/flow_canvas.py`, `project/ui/citations.py`: structured provenance presentation and live source citations (retained as research evidence).

## Runtime

- `project/ui/api.py`: defines persisted formulation model, new jobs, clarifications, local recheck, benchmark selection, deterministic precheck, previews.
- `project/ui/run_api.py`: immutable plan assembly, checks of displayed plan hashes, approval recording, one-run-per-approval enforcement, log/result reading, and flow version polling. `api` re-exports its public functions so callers do **not** need changing.
- `project/execution.py`: launches numerical workers and writes run receipt; deliberately unchanged.

## Verification and limitations

Run `python verify_packet5.py` once inside `/opt/ato` or an environment with the non-numerical Python dependencies. It performs 10 deterministic benchmark round-trips and a saved approval test, and checks page registration with a stub.

The installed Streamlit UI still requires one manual navigation pass. No FEniCSx or long optimization run is required, because no solver source was edited. The Native/ParaLeSTO import-order workaround in `main.py` is preserved **byte-for-byte**.
