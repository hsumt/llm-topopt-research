# ATO Composer v2 — deterministic mesh + zero-restraint fix

**Source baseline:** 2026-11-05 repository snapshot + complete AI Composer handoff v1. These are FULL source files, not git patches. Do not overwrite newer edits without comparing them. The numerical solver (config.py / main.py / composer.py / supports.py) remains unchanged.

## Included
- `project/models.py` — typed optional `Geometry.mesh_shape: tuple[int,int] | None` for mesh counts explicitly given by engineer.
- `project/prompts.py` — preserve explicitly stated 2D element count in mesh_shape instead of silently dropping it.
- `project/lbracket.py` — accept explicit `[0,0] mm` as homogeneous Dirichlet BC, reject nonzero vectors; check requested mesh aspect ratio; disclose saved volume region in rejection rather than assuming its scope.
- `tests/test_composer_ai_handoff.py` — 16 offline tests covering old and new handoff behavior.

## IMPORTANT
This packet does NOT waive any blocking gate, infer a volume reference region, or authorize numerical execution. It does not modify any verified FEM/ParaLeSTO functions.

## Install (from repo root, after reading AGENTS.md)
First inspect `git status --short` and compare each source to the existing file. If you have changed any of these since installing the first handoff, merge the functions instead of overwriting.

Extract ZIP outside repo to `/tmp/ato-composer-v2` and back up your source:

```sh
mkdir -p artifacts/code_backups/composer_v2/project
cp project/models.py project/prompts.py project/lbracket.py artifacts/code_backups/composer_v2/project/
mkdir -p /tmp/ato-composer-v2
unzip -o ATO_Composer_Handoff_v2_Mesh_BC_Fix_Full_Files.zip -d /tmp/ato-composer-v2
cp /tmp/ato-composer-v2/project/models.py project/models.py
cp /tmp/ato-composer-v2/project/prompts.py project/prompts.py
cp /tmp/ato-composer-v2/project/lbracket.py project/lbracket.py
cp /tmp/ato-composer-v2/tests/test_composer_ai_handoff.py tests/test_composer_ai_handoff.py
python -m unittest discover -s tests -p 'test_composer_ai_handoff.py' -v
```

Expected on the **current Composer branch**: 16 passed, 0 skipped. On the original November 5 snapshot 15 tests pass and the test requiring `traction_patches_m` skips.

## Diagnose existing saved formulation (read-only; no model calls)

```sh
python - <<'PY'
from project.ui import api
fid = '31d12fde5e004527b05b4e1b0693f7cf'
form = api.get(fid)
if not form or not form.session:
    print('Formulation/session not found in this process')
else:
    s = form.session.spec
    print('Geometry mesh shape:', getattr(s.geometry, 'mesh_shape', None))
    print('BC values:', [None if b.value is None else b.value.model_dump() for b in s.boundary_conditions])
    print('Constraints:', [(c.quantity,c.relation,c.region) for c in s.optimization.constraints])
PY
```

If saved volume constraint `.region` is absent/wrong, DO NOT weaken the gate. In the formulation's Add Information box explicitly say: **"The material volume fraction bound applies to the entire rectangular design domain (region `domain`); retain its value at 0.45. The specified structured mesh is 60 × 30 elements."** This is valid engineer-supplied information. Verify the resulting typed specification and refresh the review as necessary.

To test clean parsing, use a NEW brief with explicit full-domain volume reference and 60 x 30 mesh. After successful review, approve and run ONE evaluation; check per-patch force and moment audit. The geometry drawing is a preview, not verification.
