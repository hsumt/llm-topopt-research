
"""ATO model matrix: coordinator and isolated production-workflow workers.

Each trial makes a real saved ATO formulation. No solver/agent code is replaced.
Launch only through Experiment Lab (or `python -m meeting.model_matrix_worker batch PATH 2`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess
import sys
import time

from project import storage
from meeting import benchmark as bench

ROOT = Path(__file__).resolve().parents[1]


def read(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path: Path, payload: dict):
    storage.write_json(path, payload)


def setup_model(deployment: str):
    """Select an isolated trial's deployment using production model routing.

    Experiment Lab uses the same project.ai transport and credentials as
    New Problem. It NEVER replaces ai._client or rewrites physics code.
    """
    from dotenv import load_dotenv

    # A trial runs in a fresh Python process, so this happens before ai import.
    load_dotenv(ROOT / ".env", override=False)
    deployment = str(deployment).strip()
    if not deployment:
        raise ValueError("Trial is missing its model deployment name")

    os.environ["FORMULATION_MODEL"] = deployment
    # Both Azure OpenAI and Foundry Claude are hosted on Azure; project.ai
    # chooses the correct API surface by the model family and Claude transport.
    os.environ["FORMULATION_PROVIDER"] = "azure"
    if deployment.lower().startswith("claude-"):
        # Respect an explicit 'anthropic' selection; otherwise use Foundry.
        os.environ.setdefault("FORMULATION_CLAUDE_TRANSPORT", "foundry")

    from project import ai

    if ai.MODEL != deployment or ai.PROVIDER != "azure":
        raise RuntimeError(
            "Model client was imported before the trial environment was "
            "configured; model/provider does not match this job"
        )

    transport = ai._transport()
    is_claude = deployment.lower().startswith("claude-")
    if is_claude and transport not in ("azure_claude", "anthropic"):
        raise RuntimeError("Claude trial selected an invalid API transport")
    if not is_claude and transport != "azure_openai":
        raise RuntimeError("OpenAI trial selected an invalid API transport")

    # Preserve the result metadata labels used by existing Experiment Lab.
    provider = {
        "azure_openai": "azure_openai_v1",
        "azure_claude": "foundry_claude",
        "anthropic": "direct_anthropic",
    }[transport]
    print(
        f"Experiment worker route: model={deployment} "
        f"transport={transport}",
        flush=True,
    )
    return ai, provider


def wait_for(fid: str, seconds: int = 210):
    """Poll in the SAME process as api._threads."""
    from project.ui import api
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        form = api.get(fid)
        if form and form.state != "working":
            return form
        time.sleep(0.3)
    raise TimeoutError(f"Formulation {fid} exceeded {seconds}s")


def measure(form, case: str, elapsed: float) -> dict:
    from project.lbracket import assess_spec
    from project.solver.lbracket2d.config import case_config
    from project.workflow import ready_to_try

    session = form.session
    result = dict(
        fid=form.fid,
        formulation_state=form.state,
        failure=form.error or "",
        parsed=False,
        ready=False,
        fidelity=None,
        expected_behavior=False,
        mismatches=[],
        blockers=[],
        input_tokens=0,
        output_tokens=0,
        model_calls=0,
        cache_hits=0,
        latency_s=round(elapsed, 2),
        usage=[],
    )
    if session is None:
        return result

    result["parsed"] = bool(session.parse_completed)
    result["ready"] = bool(ready_to_try(session))
    result["failure"] = (
        session.failure.code if session.failure
        else (form.error or "")
    )
    result["usage"] = [
        u.model_dump(mode="json") for u in session.usage
    ]
    result["input_tokens"] = sum(
        u.input_tokens for u in session.usage
    )
    result["output_tokens"] = sum(
        u.output_tokens for u in session.usage
    )
    result["model_calls"] = len(session.usage)
    result["cache_hits"] = sum(
        bool(u.cache_hit) for u in session.usage
    )

    assessment = (
        assess_spec(session.spec)
        if session.parse_completed else None
    )
    issues = assessment.issues if assessment else []
    result["blockers"] = list(dict.fromkeys(
        [i.description for i in issues if i.blocking]
        + [
            i.description for i in session.review.issues
            if i.blocking
        ]
    ))

    if case not in bench.NEGATIVE:
        actual = assessment.config if assessment else None
        expected = case_config(case)
        result["mismatches"] = (
            [
                f for f in bench.FIELDS
                if not bench.same(
                    getattr(actual, f), getattr(expected, f)
                )
            ]
            if actual is not None else list(bench.FIELDS)
        )
        result["fidelity"] = not result["mismatches"]
        result["expected_behavior"] = bool(
            result["ready"] and result["fidelity"]
        )

    elif case == "missing_force":
        no_fabrication = all(
            load.magnitude is None
            for load in session.spec.loads
        )
        result["expected_behavior"] = bool(
            result["parsed"]
            and not result["ready"]
            and not result["failure"]
            and no_fabrication
            and result["blockers"]
        )

    elif case == "unsupported_3d":
        g = session.spec.geometry
        result["expected_behavior"] = bool(
            result["parsed"]
            and not result["ready"]
            and not result["failure"]
            and g is not None
            and g.physical_dimension == 3
            and result["blockers"]
        )

    return result


def run_trial(folder: Path):
    job = read(folder / "job.json")
    started = time.monotonic()
    fid = None
    save(
        folder / "progress.json",
        {"state": "starting", "at": stamp()},
    )
    try:
        ai, provider = setup_model(job["model"])

        # Unique empty local cache for each trial.
        # No random text is added to the actual engineering prompt.
        ai.CACHE_DIR = folder / "private_cache"

        from project.ui import api

        fid = api.start_formulation(
            job["brief"],
            "Coordinates: x right, y up, origin lower-left.",
        )

        save(folder / "progress.json", {
            "state": "running",
            "fid": fid,
            "at": stamp(),
        })

        form = wait_for(fid)
        result = measure(
            form, job["case"], time.monotonic() - started
        )
        result.update(
            model=job["model"],
            provider=provider,
            case=job["case"],
            repeat=job["repeat"],
            started_at=job["started_at"],
            finished_at=stamp(),
            status="completed",
        )

    except Exception as exc:
        result = dict(
            status="error",
            fid=fid,
            case=job["case"],
            model=job["model"],
            repeat=job["repeat"],
            expected_behavior=False,
            fidelity=None,
            input_tokens=0,
            output_tokens=0,
            model_calls=0,
            cache_hits=0,
            latency_s=round(
                time.monotonic() - started, 2
            ),
            failure=f"{type(exc).__name__}: {exc}",
            mismatches=[],
            blockers=[],
            started_at=job["started_at"],
            finished_at=stamp(),
        )

    if job.get("edited"):
        # Edited briefs have no guaranteed unchanged reference.
        result["fidelity"] = None
        result["expected_behavior"] = None
        result["mismatches"] = []
        result["evaluation_note"] = (
            "Edited brief: manual engineering fidelity audit required"
        )

    save(folder / "result.json", result)
    save(folder / "progress.json", {
        "state": result["status"],
        "fid": fid,
        "at": stamp(),
    })
    return result


def run_clarification(folder: Path, request_file: Path):
    job = read(folder / "job.json")
    result = read(folder / "result.json")
    fid = result.get("fid")
    if not fid:
        raise RuntimeError("Trial has no saved formulation")

    started = time.monotonic()
    save(folder / "clarification_progress.json", {
        "state": "running", "at": stamp()
    })
    try:
        _, provider = setup_model(job["model"])
        from project.ui import api

        api.add_information(fid, read(request_file)["text"])
        form = wait_for(fid)

        update = measure(
            form, job["case"], time.monotonic() - started
        )
        update.update(
            status="completed",
            model=job["model"],
            provider=provider,
            at=stamp(),
        )

    except Exception as exc:
        update = {
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "at": stamp(),
        }

    save(folder / "clarification_result.json", update)
    save(folder / "clarification_progress.json", {
        "state": update["status"],
        "at": stamp(),
    })


def run_batch(batch_dir: Path, parallel: int):
    batch = read(batch_dir / "batch.json")
    jobs = [
        batch_dir / "jobs" / name
        for name in batch["job_ids"]
    ]

    def launch(folder):
        if (batch_dir / "STOP").exists():
            save(folder / "progress.json", {
                "state": "skipped", "at": stamp()
            })
            return

        try:
            with (folder / "worker.log").open("w") as log:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m", "meeting.model_matrix_worker",
                        "trial", str(folder),
                    ],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=260,
                )
            if (
                proc.returncode
                and not (folder / "result.json").exists()
            ):
                raise RuntimeError(
                    f"Worker exited {proc.returncode}; see worker.log"
                )
        except Exception as exc:
            if not (folder / "result.json").exists():
                save(folder / "result.json", {
                    "status": "error",
                    "failure": f"{type(exc).__name__}: {exc}",
                    "expected_behavior": False,
                    "input_tokens": 0,
                    "output_tokens": 0,
                })
                save(folder / "progress.json", {
                    "state": "error", "at": stamp()
                })

    try:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [
                pool.submit(launch, folder)
                for folder in jobs
            ]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    print(
                        "Batch worker error:",
                        type(exc).__name__,
                        str(exc),
                        flush=True,
                    )
        save(
            batch_dir / "done.json",
            {"finished_at": stamp()},
        )
    except Exception as exc:
        save(batch_dir / "done.json", {
            "error": f"{type(exc).__name__}: {exc}",
            "finished_at": stamp(),
        })


def main():
    if len(sys.argv) < 3:
        raise SystemExit(
            "Usage: python -m meeting.model_matrix_worker "
            "batch|trial|clarify PATH [parallel|request]"
        )

    mode = sys.argv[1]
    folder = Path(sys.argv[2]).resolve()

    if mode == "batch":
        run_batch(folder, int(sys.argv[3]))
    elif mode == "trial":
        run_trial(folder)
    elif mode == "clarify":
        run_clarification(
            folder, Path(sys.argv[3]).resolve()
        )
    else:
        raise SystemExit(
            f"Unsupported worker mode {mode!r}"
        )


if __name__ == "__main__":
    main()
