"""Offline regression coverage for the Experiment Lab service."""
import csv
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from project import storage
from project.experiments import matrix


class TestExperimentMatrix(TestCase):
    def test_batch_dispatch_and_persisted_records(self):
        with TemporaryDirectory() as temp, patch.object(matrix.subprocess, "Popen") as launch:
            lab = Path(temp)
            numerical = {"enabled": True, "preauthorized": True, "approver": "Test", "iterations": 10, "parallel": 1}
            batch_id = matrix.start_batch(["A", "B"], ["cantilever2d_partial"], 2, 2,
                                          {"model-a": [10, 20]}, numerical=numerical,
                                          models={"A": "model-a", "B": "model-b"}, lab=lab)
            folder = lab / batch_id
            batch = storage.read_json_record(folder / "batch.json")
            self.assertEqual(batch["models"], ["model-a", "model-b"])
            self.assertEqual(batch["numerical"], numerical)
            self.assertEqual(len(batch["job_ids"]), 4)
            self.assertEqual(len(set(batch["job_ids"])), 4)
            for job_id in batch["job_ids"]:
                job_dir = folder / "jobs" / job_id
                job = storage.read_json_record(job_dir / "job.json")
                self.assertFalse(job["edited"])
                self.assertEqual(job["brief"], matrix.bench.prompt_for(job["case"]))
                self.assertEqual(job["brief"], (job_dir / "brief.txt").read_text())
            self.assertEqual([call.args[0] for call in launch.call_args_list], [
                [sys.executable, "-m", "project.experiments.model_matrix_worker", "batch", str(folder), "2"],
                [sys.executable, "-m", "project.experiments.numerical_queue", str(folder)],
            ])
            for call in launch.call_args_list:
                self.assertEqual(call.kwargs["cwd"], matrix.ROOT)
                self.assertTrue(call.kwargs["start_new_session"])

    def test_edited_trial_and_clarification_preserve_first_pass(self):
        with TemporaryDirectory() as temp, patch.object(matrix.subprocess, "Popen") as launch:
            lab = Path(temp)
            batch_id = matrix.start_batch(["A"], ["missing_force"], 1, 1, {}, "custom text",
                                          models={"A": "model-a"}, lab=lab)
            folder = lab / batch_id
            batch = storage.read_json_record(folder / "batch.json")
            self.assertEqual(batch["numerical"], {"enabled": False})
            job_dir = folder / "jobs" / batch["job_ids"][0]
            job = storage.read_json_record(job_dir / "job.json")
            self.assertTrue(job["edited"])
            self.assertEqual(job["brief"], "custom text")
            first_pass = {"status": "completed", "expected_behavior": False}
            storage.write_json(job_dir / "result.json", first_pass)
            request = matrix.start_clarification(job_dir, "new force information")
            self.assertEqual(storage.read_json_record(request), {"text": "new force information"})
            self.assertEqual(storage.read_json_record(job_dir / "result.json"), first_pass)
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(launch.call_args.args[0], [sys.executable, "-m",
                "project.experiments.model_matrix_worker", "clarify", str(job_dir), str(request)])

    def test_trial_and_numerical_rows(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            job = folder / "jobs" / "trial"
            storage.write_json(job / "job.json", {"model": "a", "case": "c", "repeat": 1})
            batch = {"job_ids": ["trial"], "pricing": {"a": [10, 20]}}
            self.assertEqual(matrix.all_rows(folder, batch)[0]["Status"], "queued")
            storage.write_json(job / "progress.json", {"state": "running", "fid": "f"})
            self.assertEqual(matrix.all_rows(folder, batch)[0]["FID"], "f")
            storage.write_json(job / "result.json", {"status": "completed", "input_tokens": 1000,
                "output_tokens": 500, "fidelity": True, "fid": "final", "mismatches": ["x", "y"]})
            rows = matrix.all_rows(folder, batch)
            self.assertEqual(rows[0]["Status"], "completed")
            self.assertEqual(rows[0]["Cost USD"], 0.02)
            self.assertEqual(rows[0]["Mismatches"], "x, y")
            self.assertEqual(rows[0]["FID"], "final")
            storage.write_json(job / "numerical_progress.json", {"state": "running", "run_id": "run"})
            self.assertEqual(matrix.numerical_rows(folder, rows)[0]["Solver status"], "running")
            storage.write_json(job / "numerical.json", {"state": "completed", "last_logged_stress_pnorm_pa": 125123456,
                "evaluations_recorded": 100, "last_logged_compliance": 2.5, "volume_excess": 0.001})
            result = matrix.numerical_rows(folder, rows)[0]
            self.assertEqual(result["Stress p-norm (MPa)"], 125.123)
            self.assertEqual(result["Run ID"], "run")
            self.assertEqual(result["Volume excess"], 0.001)
            self.assertEqual(list(csv.DictReader(StringIO(matrix.csv_text(rows))))[0]["Trial"], "trial")
            self.assertEqual(matrix.csv_text([]), "")

    def test_model_and_case_report_denominators(self):
        def row(model, case, state, passed=None, inp=0, out=0, seconds=None, cost=None):
            return {"Model": model, "Case": case, "Status": state, "Expected": passed,
                    "Input": inp, "Output": out, "Seconds": seconds, "Cost USD": cost}
        rows = [row("a", "c", "completed", True, 100, 20, 4, 0.01),
                row("a", "c", "error", False, 20, 3, None, 0.002),
                row("a", "c", "skipped"), row("a", "c", "queued"),
                row("b", "c", "queued"), row("c", "c", "error", False)]
        summary = matrix.model_summary(rows)
        self.assertEqual(summary[0], {"Model": "a", "Completed": 2, "Passes": 1, "Success %": 50.0,
            "Input tokens": 120, "Output tokens": 23, "Mean latency s": 2.0, "Estimated cost USD": 0.012})
        self.assertEqual(summary[1]["Completed"], 0)
        self.assertIsNone(summary[1]["Success %"])
        self.assertIsNone(summary[2]["Estimated cost USD"])
        comparison = matrix.benchmark_comparison(rows)
        self.assertEqual(len(comparison), 2)
        self.assertEqual(comparison[0], {"Model": "a", "Benchmark": "c", "Attempts": 2, "Passes": 1,
            "Pass rate (%)": 50.0, "Mean input tokens": 100, "Mean output tokens": 20,
            "Median latency (s)": 4, "Total cost (USD)": 0.01, "Cost per pass (USD)": 0.01})
        self.assertIsNone(comparison[1]["Mean input tokens"])
        self.assertIsNone(comparison[1]["Cost per pass (USD)"])

    def test_pricing_validation(self):
        self.assertEqual(matrix.pricing_from_text('{"a": [10, 20]}'), {"a": [10, 20]})
        self.assertEqual(matrix.pricing_from_text(""), {})
        for invalid in ('[]', '{"a": [-1, 2]}', '{"a": [true, 2]}', '{"a": [1]}'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                matrix.pricing_from_text(invalid)
