"""Offline regression tests for the two legacy experiment record formats."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import sys
from unittest import TestCase
from unittest.mock import patch

from project.experiments import benchmark as bench, model_matrix_worker as worker, numerical_queue as queue
from project import storage
from project.agents import client as ai
from project.services import explainer_core
from project.solver.structural2d.config import case_config


class TestExperimentScoring(TestCase):
    def check_both(self, case, *, ready=False, parsed=True, failure=None,
                   config=None, magnitude=None, dimension=2, blocked=True):
        issue = NS(description="test blocker", blocking=True)
        usage = NS(input_tokens=10, output_tokens=4, cache_hit=True,
                   model_dump=lambda **kw: {"input_tokens": 10})
        session = NS(parse_completed=parsed, failure=NS(code=failure) if failure else None,
                     spec=NS(loads=[NS(magnitude=magnitude)], geometry=NS(physical_dimension=dimension)),
                     review=NS(issues=[issue] if blocked else []), usage=[usage],
                     model_dump_json=lambda **kw: "{}")
        assessment = NS(config=config, issues=[issue] if blocked else [])
        form = NS(fid="test", state="ready" if ready else "needs_input", error=None, session=session)
        with TemporaryDirectory() as tmp, patch.object(ai, "CACHE_DIR", Path(tmp)), \
                patch("project.formulation.workflow.start_session", return_value=session), \
                patch("project.formulation.workflow.ready_to_try", return_value=ready), \
                patch("project.formulation.validation.assess_spec", return_value=assessment):
            cli = bench.run_trial(case, 1, Path(tmp))
            matrix = worker.measure(form, case, 1.0)
            self.assertEqual(json.loads((Path(tmp) / f"{case}_r1/metrics.json").read_text()), cli)
        for key in ("parsed", "ready", "failure", "input_tokens", "output_tokens",
                    "fidelity", "mismatches", "expected_behavior"):
            self.assertEqual(cli[key], matrix[key], key)
        self.assertEqual(cli["calls"], matrix["model_calls"])
        self.assertEqual(cli["local_cache_hits"], matrix["cache_hits"])
        self.assertEqual(cli["blocking_reasons"], ["test blocker"] * (2 if parsed else 1) if blocked else [])
        self.assertEqual(matrix["blockers"], ["test blocker"] if blocked else [])
        self.assertEqual(matrix["usage"], [{"input_tokens": 10}])
        return matrix

    def test_positive_reference(self):
        for case in bench.POSITIVE:
            with self.subTest(case=case):
                result = self.check_both(case, ready=True, config=case_config(case), blocked=False)
                self.assertTrue(result["fidelity"] and result["expected_behavior"])

    def test_positive_mismatch_and_missing_config(self):
        case = "cantilever2d_partial"
        result = self.check_both(case, ready=True, config=case_config("cantilever2d_axial"), blocked=False)
        self.assertIn("force_n", result["mismatches"])
        self.assertFalse(result["expected_behavior"])
        self.assertEqual(self.check_both(case)["mismatches"], list(bench.FIELDS))

    def test_negative_missing_force(self):
        self.assertTrue(self.check_both("missing_force")["expected_behavior"])
        self.assertFalse(self.check_both("missing_force", magnitude=1000)["expected_behavior"])

    def test_negative_unsupported_3d(self):
        self.assertTrue(self.check_both("unsupported_3d", dimension=3)["expected_behavior"])
        self.assertFalse(self.check_both("unsupported_3d", dimension=2)["expected_behavior"])

    def test_failure_is_not_successful_rejection(self):
        self.assertFalse(self.check_both("missing_force", failure="model_error")["expected_behavior"])
        self.assertFalse(self.check_both("missing_force", parsed=False)["expected_behavior"])
        missing = worker.measure(NS(fid="test", state="error", error="failed", session=None), "missing_force", 1.0)
        self.assertEqual(missing["failure"], "failed")
        self.assertFalse(missing["expected_behavior"])

    def test_storage_compatibility(self):
        self.assertIs(worker.read, storage.read_json_record)
        self.assertIs(queue.read, storage.read_json_record)
        self.assertIs(worker.stamp, storage.utc_now)
        self.assertIs(queue.now, storage.utc_now)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.json"
            self.assertEqual(worker.read(path), {})
            for text in ("{", "[]", "null"):
                path.write_text(text)
                self.assertEqual(worker.read(path), {})
            worker.save(path, {"state": "completed"})
            self.assertEqual(queue.read(path), {"state": "completed"})

    def test_comparators_remain_distinct(self):
        self.assertTrue(bench.same(1.0, 1.0 + 1e-9))
        self.assertFalse(queue.same_config(1.0, 1.0 + 1e-9))

    def test_relocated_modules_keep_repository_root(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(worker.ROOT, root)
        self.assertEqual(queue.ROOT, root)
        self.assertEqual(explainer_core.ROOT, root)
        self.assertEqual(explainer_core.folder_for("a" * 32),
                         root / "artifacts" / "formulations" / ("a" * 32))

    def test_coordinator_launches_relocated_worker(self):
        with TemporaryDirectory() as tmp:
            batch = Path(tmp)
            job = batch / "jobs" / "offline-test"
            job.mkdir(parents=True)
            storage.write_json(batch / "batch.json", {"job_ids": [job.name]})
            with patch.object(worker.subprocess, "run", return_value=NS(returncode=0)) as launch:
                worker.run_batch(batch, 1)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0], [sys.executable, "-m",
                "project.experiments.model_matrix_worker", "trial", str(job)])
            self.assertEqual(launch.call_args.kwargs["cwd"], worker.ROOT)
            self.assertNotIn("error", storage.read_json_record(batch / "done.json"))
