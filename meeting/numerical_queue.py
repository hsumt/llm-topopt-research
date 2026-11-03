
"""Numerical phase for ATO Experiment Lab.

Watches saved AI trials, approves only exact-reference,
preauthorized formulations, and limits concurrent FEniCSx solves.

Launched automatically by the Experiment Lab.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import json
import math
import os
import sys
import time

from project import storage
from meeting import benchmark as bench

ROOT = Path(__file__).resolve().parents[1]
_LAUNCH_LOCK = Lock()


def read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write(path: Path, **values) -> None:
    storage.write_json(path, values)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def same_config(a, b) -> bool:
    """Compare all saved solver settings, including defaults."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            same_config(a[k], b[k]) for k in a
        )
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(
            same_config(x, y) for x, y in zip(a, b)
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(
            a, b, rel_tol=1e-10, abs_tol=1e-12
        )
    return a == b


def eligible(job: dict, result: dict) -> tuple[bool, str]:
    """First-pass eligibility; approval repeats deterministic checks."""
    case = job.get("case")

    if job.get("edited"):
        return False, "Edited prompt requires individual approval"

    if case in bench.NEGATIVE:
        return False, "Rejection benchmark must not execute"

    from project.solver.lbracket2d.config import CASE_DESCRIPTIONS

    if case not in CASE_DESCRIPTIONS:
        return False, "Unknown numerical benchmark"

    if result.get("status") != "completed":
        return False, "Formulation worker did not complete"

    if result.get("failure"):
        return False, "Formulation/model failure"

    required = ("ready", "fidelity", "expected_behavior")
    if not all(result.get(key) is True for key in required):
        return False, "Formulation not ready and reference-faithful"

    if not result.get("fid"):
        return False, "No saved formulation ID"

    return True, ""


def logged_metrics(run_dir: Path, config: dict) -> dict:
    """Raw final recorded optimizer state, not physics verification."""
    path = run_dir / "solver" / "convergence.txt"
    rows = []

    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 4:
                continue
            try:
                rows.append((
                    int(parts[0]),
                    *(float(value) for value in parts[1:])
                ))
            except ValueError:
                continue
    except OSError:
        pass

    if not rows:
        return {"evaluations_recorded": 0}

    iteration, volume, compliance, stress = rows[-1]
    volume_target = config.get("volume_fraction")
    stress_limit = config.get("stress_limit_pa")

    return {
        "evaluations_recorded": len(rows),
        "last_logged_iteration": iteration,
        "last_logged_volume_fraction": volume,
        "last_logged_compliance": compliance,
        "last_logged_stress_pnorm_pa": stress,
        "volume_target": volume_target,
        "volume_excess": (
            volume - volume_target
            if volume_target is not None else None
        ),
        "stress_limit_pa": stress_limit,
        "stress_excess_pa": (
            stress - stress_limit
            if stress_limit is not None else None
        ),
        "verification": (
            "not assessed: raw optimization history only"
        ),
    }


def execute_one(folder: Path, batch: dict):
    job = read(folder / "job.json")
    result = read(folder / "result.json")
    output = folder / "numerical.json"

    write(
        folder / "numerical_progress.json",
        state="checking",
        at=now(),
    )

    ok, reason = eligible(job, result)

    if not ok:
        write(
            output,
            state="skipped",
            reason=reason,
            finished_at=now(),
        )
        write(
            folder / "numerical_progress.json",
            state="skipped",
            at=now(),
        )
        return

    run_dir = None

    try:
        from project.solver.lbracket2d.config import case_config
        from project.ui import api, run_api
        from project import execution

        fid = result["fid"]
        form = api.get(fid)

        if not form or form.state != "ready" or form.session is None:
            raise ValueError("Saved formulation is not ready")

        iterations = int(batch["numerical"]["iterations"])
        ranks = 1

        entry = run_api.plan_entry(fid, iterations, ranks)
        reference = case_config(job["case"]).to_dict()

        # Stronger than the first-pass critical-field fidelity score.
        if not same_config(entry.solver_inputs, reference):
            write(
                output,
                state="skipped",
                reason=(
                    "Complete solver configuration differs from "
                    "the canonical reference. Manual review required."
                ),
                finished_at=now(),
            )
            write(
                folder / "numerical_progress.json",
                state="skipped",
                at=now(),
            )
            return

        # Reuse ATO's recorded approval and hash verification.
        approval_id = run_api.approve(
            [(fid, iterations, ranks, entry.plan_hash)],
            batch["numerical"]["approver"],
        )

        # Numerical subprocesses do not need model credentials.
        # Protect the temporary environment change with a lock.
        with _LAUNCH_LOCK:
            secrets = {
                key: os.environ.pop(key)
                for key in list(os.environ)
                if key.endswith("_API_KEY")
                or key in (
                    "AZURE_OPENAI_ENDPOINT",
                    "AZURE_CLAUDE_ENDPOINT",
                )
            }
            try:
                run_id = run_api.launch(fid, approval_id)
            finally:
                os.environ.update(secrets)

        form_status = read(
            api.FORMULATIONS / fid / "status.json"
        )
        run_dir = Path(form_status["run_dir"])

        if run_dir.name != run_id:
            raise RuntimeError("Numerical run receipt mismatch")

        write(
            output,
            state="running",
            run_id=run_id,
            run_dir=str(run_dir),
            fid=fid,
            approval_id=approval_id,
            plan_hash=entry.plan_hash,
            started_at=now(),
        )

        write(
            folder / "numerical_progress.json",
            state="running",
            run_id=run_id,
            at=now(),
        )

        # Keep this queue slot occupied until the solver terminates.
        while True:
            status = execution.run_status(run_dir)
            state = status.get("state")

            if state in ("completed", "failed", "interrupted"):
                metrics = logged_metrics(
                    run_dir, entry.solver_inputs
                )

                write(
                    output,
                    state=state,
                    run_id=run_id,
                    fid=fid,
                    run_dir=str(run_dir),
                    approval_id=approval_id,
                    plan_hash=entry.plan_hash,
                    reason=status.get("reason", ""),
                    started_at=read(output).get("started_at"),
                    finished_at=now(),
                    **metrics,
                )

                write(
                    folder / "numerical_progress.json",
                    state=state,
                    run_id=run_id,
                    at=now(),
                )
                break

            time.sleep(3)

    except Exception as exc:
        previous = read(output)

        write(
            output,
            **{
                **previous,
                "state": "error",
                "reason": f"{type(exc).__name__}: {exc}",
                "run_dir": (
                    str(run_dir) if run_dir
                    else previous.get("run_dir")
                ),
                "finished_at": now(),
            },
        )

        write(
            folder / "numerical_progress.json",
            state="error",
            at=now(),
        )


def main(batch_dir: Path) -> None:
    batch = read(batch_dir / "batch.json")
    config = batch.get("numerical") or {}

    if not (
        config.get("enabled")
        and config.get("preauthorized")
        and str(config.get("approver", "")).strip()
    ):
        raise SystemExit(
            "Numerical execution requires saved preauthorization"
        )

    concurrency = int(config.get("parallel", 1))
    iterations = int(config.get("iterations", 0))

    if not 1 <= concurrency <= 2:
        raise SystemExit("Numerical concurrency must be 1 or 2")
    if not 1 <= iterations <= 500:
        raise SystemExit("Iterations must be between 1 and 500")

    folders = [
        batch_dir / "jobs" / job_id
        for job_id in batch.get("job_ids", [])
    ]
    waiting = {str(path): path for path in folders}
    pending = []

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while waiting:
            if (batch_dir / "STOP").exists():
                for key, folder in list(waiting.items()):
                    write(
                        folder / "numerical.json",
                        state="skipped",
                        reason="Batch stop requested",
                        finished_at=now(),
                    )
                    waiting.pop(key)
                break

            for key, folder in list(waiting.items()):
                if (folder / "result.json").exists():
                    pending.append(
                        pool.submit(execute_one, folder, batch)
                    )
                    waiting.pop(key)

                elif (
                    read(folder / "progress.json").get("state")
                    == "skipped"
                    or (batch_dir / "done.json").exists()
                ):
                    write(
                        folder / "numerical.json",
                        state="skipped",
                        reason="AI trial did not complete",
                        finished_at=now(),
                    )
                    waiting.pop(key)

            if waiting:
                time.sleep(2)

        for future in as_completed(pending):
            future.result()

    write(
        batch_dir / "numerical_done.json",
        finished_at=now(),
        count=len(pending),
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python -m meeting.numerical_queue BATCH_DIR"
        )
    main(Path(sys.argv[1]).resolve())
