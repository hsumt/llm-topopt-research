"""Batch creation, worker dispatch and saved Experiment Lab reports.

No Streamlit dependency. The UI authorizes model calls; the numerical queue
continues to enforce its own preauthorization and configuration checks.
"""
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from statistics import median
import csv
import json
import subprocess
import sys
import uuid

from project import storage
from project.storage import read_json_record as read, utc_now as stamp
from project.experiments import benchmark as bench

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "artifacts" / "model_matrix"


def _launch(log_path, module, *args):
    with log_path.open("w") as log:
        subprocess.Popen(
            [sys.executable, "-m", f"project.experiments.{module}", *args],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )


def start_clarification(job_dir, correction):
    """Save a new correction without modifying the first-pass result."""
    request = job_dir / f"correction_{uuid.uuid4().hex[:8]}.json"
    storage.write_json(request, {"text": correction})
    _launch(job_dir / "clarification.log", "model_matrix_worker",
            "clarify", str(job_dir), str(request))
    return request


def pricing_from_text(value):
    """Optional verified USD per million tokens."""
    rates = json.loads(value or "{}")
    if not isinstance(rates, dict):
        raise ValueError("Pricing must be a JSON object")

    for deployment, pair in rates.items():
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(
                not isinstance(x, (int, float))
                or isinstance(x, bool)
                or x < 0
                for x in pair
            )
        ):
            raise ValueError(
                f"Pricing for {deployment} must be "
                "[input_rate, output_rate]"
            )

    return rates


def start_batch(
    model_keys, cases, repeats, parallel, pricing,
    custom=None, numerical=None, *, models, lab=LAB,
):
    batch_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")
        + uuid.uuid4().hex[:6]
    )

    folder = lab / batch_id
    (folder / "jobs").mkdir(parents=True)
    job_ids = []

    for letter in model_keys:
        for case in cases:
            for rep in range(1, repeats + 1):
                job_id = (
                    f"{letter}_{case}_r{rep}_"
                    f"{uuid.uuid4().hex[:5]}"
                )

                brief = (
                    custom if custom is not None
                    else bench.prompt_for(case)
                )

                job = {
                    "id": job_id,
                    "model": models[letter],
                    "slot": letter,
                    "case": case,
                    "repeat": rep,
                    "brief": brief,
                    "started_at": stamp(),
                    "edited": custom is not None,
                }

                dest = folder / "jobs" / job_id
                dest.mkdir()

                storage.write_json(
                    dest / "job.json", job
                )
                (dest / "brief.txt").write_text(
                    brief, encoding="utf-8"
                )
                job_ids.append(job_id)

    storage.write_json(
        folder / "batch.json",
        {
            "batch_id": batch_id,
            "started_at": stamp(),
            "models": [
                models[x] for x in model_keys
            ],
            "cases": cases,
            "repeats": repeats,
            "parallel": parallel,
            "pricing": pricing,
            "numerical": numerical or {"enabled": False},
            "job_ids": job_ids,
            "method": (
                "production api.start_formulation; "
                "isolated process per trial; "
                "fresh local cache"
            ),
        },
    )

    _launch(folder / "coordinator.log", "model_matrix_worker",
            "batch", str(folder), str(parallel))
    if numerical and numerical.get("enabled"):
        _launch(folder / "numerical_queue.log", "numerical_queue", str(folder))

    return batch_id


def all_rows(folder, batch):
    rows = []

    for job_id in batch["job_ids"]:
        job_dir = folder / "jobs" / job_id
        job = read(job_dir / "job.json")
        progress = read(job_dir / "progress.json")
        result = read(job_dir / "result.json")

        status = (
            result.get("status")
            or progress.get("state", "queued")
        )

        rate = batch.get("pricing", {}).get(
            job.get("model")
        )

        cost = (
            (
                result.get("input_tokens", 0) * rate[0]
                + result.get("output_tokens", 0) * rate[1]
            ) / 1e6
            if rate and result else None
        )

        rows.append({
            "Trial": job_id,
            "Model": job.get("model"),
            "Case": job.get("case"),
            "Repeat": job.get("repeat"),
            "Status": status,
            "Expected": result.get("expected_behavior"),
            "Ready": result.get("ready"),
            "Fidelity": result.get("fidelity"),
            "Input": result.get("input_tokens", 0),
            "Output": result.get("output_tokens", 0),
            "Calls": result.get("model_calls", 0),
            "Cache": result.get("cache_hits", 0),
            "Seconds": result.get("latency_s"),
            "Cost USD": (
                round(cost, 6)
                if cost is not None else None
            ),
            "Failure": result.get("failure", ""),
            "Mismatches": ", ".join(
                result.get("mismatches", [])
            ),
            "FID": (
                result.get("fid")
                or progress.get("fid")
            ),
        })

    return rows


def csv_text(rows):
    if not rows:
        return ""

    out = StringIO()
    writer = csv.DictWriter(
        out, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

    return out.getvalue()


def numerical_rows(folder, rows):
    result_rows = []

    for trial in rows:
        job_dir = folder / "jobs" / trial["Trial"]

        numerical_result = read(
            job_dir / "numerical.json"
        )
        numerical_progress = read(
            job_dir / "numerical_progress.json"
        )

        state = (
            numerical_result.get("state")
            or numerical_progress.get("state")
            or "queued"
        )

        stress = numerical_result.get(
            "last_logged_stress_pnorm_pa"
        )

        result_rows.append({
            "Model": trial["Model"],
            "Benchmark": trial["Case"],
            "Trial": trial["Trial"],
            "AI fidelity": trial["Fidelity"],
            "Solver status": state,
            "Evaluations": numerical_result.get(
                "evaluations_recorded"
            ),
            "Compliance": numerical_result.get(
                "last_logged_compliance"
            ),
            "Volume fraction": numerical_result.get(
                "last_logged_volume_fraction"
            ),
            "Volume target": numerical_result.get(
                "volume_target"
            ),
            "Volume excess": numerical_result.get(
                "volume_excess"
            ),
            "Stress p-norm (MPa)": (
                round(stress / 1e6, 3)
                if stress is not None else None
            ),
            "Run ID": (
                numerical_result.get("run_id")
                or numerical_progress.get("run_id")
            ),
            "Reason": numerical_result.get(
                "reason", ""
            ),
            "FID": trial["FID"],
        })
    return result_rows


def _groups(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    return sorted(groups.items())


def _finished(rows):
    return [r for r in rows if r["Status"] in ("completed", "error")]


def _passes(rows):
    return sum(r["Expected"] is True for r in rows)


def _cost(rows):
    if rows and all(r["Cost USD"] is not None for r in rows):
        return sum(r["Cost USD"] for r in rows)
    return None


def model_summary(rows):
    """Legacy model-level report: errors count as attempts and in totals."""
    summary = []
    for (model,), trials in _groups(rows, ("Model",)):
        done = _finished(trials)
        passes = _passes(done)
        cost = _cost(done)
        summary.append({
            "Model": model,
            "Completed": len(done),
            "Passes": passes,
            "Success %": round(100 * passes / len(done), 1) if done else None,
            "Input tokens": sum(r["Input"] for r in done),
            "Output tokens": sum(r["Output"] for r in done),
            "Mean latency s": round(sum(r["Seconds"] or 0 for r in done) / len(done), 1) if done else None,
            "Estimated cost USD": round(cost, 4) if cost is not None else None,
        })
    return summary


def benchmark_comparison(rows):
    """Legacy per-case report: errors count as attempts, not measured usage."""
    comparison = []
    for (model, case), trials in _groups(rows, ("Model", "Case")):
        finished = _finished(trials)
        if not finished:
            continue
        measured = [r for r in finished if r["Status"] == "completed"]
        passes = _passes(finished)
        latencies = [r["Seconds"] for r in measured if r["Seconds"] is not None]
        cost = _cost(measured)
        comparison.append({
            "Model": model,
            "Benchmark": case,
            "Attempts": len(finished),
            "Passes": passes,
            "Pass rate (%)": round(100 * passes / len(finished), 1),
            "Mean input tokens": round(sum(r["Input"] for r in measured) / len(measured)) if measured else None,
            "Mean output tokens": round(sum(r["Output"] for r in measured) / len(measured)) if measured else None,
            "Median latency (s)": round(median(latencies), 2) if latencies else None,
            "Total cost (USD)": round(cost, 6) if cost is not None else None,
            "Cost per pass (USD)": round(cost / passes, 6) if cost is not None and passes else None,
        })
    return comparison
