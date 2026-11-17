ONE FILE REPLACEMENT. Copy meeting/model_matrix_worker.py into your repo, after backing up the existing file. This modifies only setup_model().

Verify: python -m py_compile meeting/model_matrix_worker.py
Run one Claude-only trial (numerical off) then one mixed GPT+Claude batch (one benchmark, one repeat).
Requires the previously installed project/ai.py mixed-provider fix.
