# ATO repository architecture

## Where to start

ATO translates an engineering brief into a typed specification, checks whether that
specification is implementable, and executes an explicitly approved deterministic
numerical configuration. The connected backend is 2D plane-stress level-set topology
optimization using DOLFINx and ParaLeSTO. The formulation agent does not write solver
code or declare numerical outcomes.

| Package | Responsibility | Start reading here |
|---|---|---|
| `project/agents` | Model routing, structured calls, prompts and provider errors | `client.py`, `prompts.py` |
| `project/formulation` | Typed engineering schema, source alignment, deterministic validation, revision workflow | `models.py`, `workflow.py`, `validation.py` |
| `project/services` | Application lifecycle, approval, run dispatch, preview and explanation | `formulations.py`, `runs.py`, `execution.py` |
| `project/solver/structural2d` | SI solver configuration, boundary operators, FE analysis, level set, numerical output | `config.py`, `main.py` |
| `project/evidence` | Append-only decision trace and content-addressed evidence | `trace.py` |
| `project/experiments` | Benchmark evaluations, paired comparisons, repeatability, model matrix | `benchmark.py`, `evaluate_formulations.py`, `paired_runs.py` |
| `project/ui` | Streamlit pages, presentation and navigation | `routes.py`, `pages/` |
| `project/tools` | Development and independent visualization utilities | `bundle_repo.py`, `visualize_benchmark.py` |
| `project/storage.py` | Shared JSON persistence, canonical serialization and digests | `storage.py` |

## Execution flow

1. UI or experiment calls `services.formulations` to create or retrieve a formulation.
2. `formulation.workflow` calls the parser/reviewer/resolver in `agents.client`.
3. `formulation.validation` checks the specification and produces a `Structural2DConfig`
   only for a supported, sufficiently specified problem. Review findings can prevent
   readiness; they cannot replace the deterministic checks.
4. `services.runs` constructs the exact plan and records explicit human approval.
5. `services.execution` revalidates the plan and dispatches an isolated solver process.
6. `solver.structural2d.main` runs FEA and level-set optimization and records numerical
   evidence. Run completion is not a convergence or feasibility certificate.
7. `services.runs` and `services.explanation` inspect saved records. UI components
   present them. Experimental tools compare reference inputs and numerical outputs.

Core packages must not import Streamlit pages or UI APIs. Existing benchmark/template
IDs, saved artifact paths, configuration keys and approval hashes are retained. The
Python package name `structural2d` is not a new numerical backend or a 3D capability.
The L-bracket remains one supported geometry and a reference benchmark.

## Commands (from repository root, in the supplied environment)

```sh
python -m unittest discover -s tests -v
python -m project.experiments.benchmark --list
python -m project.experiments.evaluate_formulations PACKET.zip
python -m project.solver.structural2d.main --help
python -m project.solver.structural2d.verify_backend --help
```

The formulation evaluator is a dry run unless `--live` is supplied. A direct solver
CLI is for explicit manual/research configurations; it is not an alternative agent
approval path. See the repository's installation guide for environment setup.

## Compatibility and remaining work

Previous Python module paths (`project.lbracket`, `project.solver.lbracket2d`,
`project.ui.api`, etc.) have been replaced. Update local scripts and documentation
that invoke them. Original experiment artifacts and historical source snapshots should
not be rewritten. Historical trace rules that reference `lbracket.py` can still locate
the corresponding rule in the current source; old source versions are not represented
as new source versions.

This is an organization change. It does not alter unit conversion, supported physics,
solver settings, readiness scoring, convergence reporting, or scientific findings.
Shared numerical helpers in `project/solver/process.py` and `results.py`
filter worker environments and read the solver convergence history. Completed MPI
comparisons use strict history validation; live displays tolerate incomplete files.
This is not a numerical convergence or feasibility assessment. Benchmark definitions
still share the solver config module. The
original upstream-derived FEA functions are retained for provenance pending review.

## Verification entry points

`tests/` is the automated offline regression suite, separate from the application.
Run `python -m unittest discover -s tests -v` from the repository root. Tests are
not benchmark results and do not establish convergence or constraint feasibility.
`python -m project.solver.structural2d.verify_backend` additionally checks typed
reference configurations and FE boundary operators when DOLFINx is installed.
The optional `--full` executes one iteration per reference case and stops at the
first failure. Preserve its logs, including failures. The known intermittent native
initialization issue remains open.

`pyfea.py` and `utils.py` retain upstream-derived names for provenance; see the
solver's `PROVENANCE.md`. Do not treat unused upstream capabilities as connected
ATO capabilities.
