"""Offline tests for shared comparison logic and migrated experiment entry points."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from project import storage
from project.experiments import (
    audit_matrix, evaluate_formulations as evaluation, metrics, numerical_queue,
    repeatability_probe,
)
from project.formulation.models import Review, Session
from project.solver.structural2d.config import case_spec


class TestExperimentMetrics(TestCase):
    def test_tolerance_preserves_machine_precision_difference(self):
        manual = {"hole_centers_m": [[0.072, 0.015]]}
        ai = {"hole_centers_m": [[0.07200000000000001, 0.015]]}
        self.assertTrue(metrics.same_config(manual, ai))
        self.assertEqual(metrics.configuration_differences(ai, manual), {})
        self.assertNotEqual(storage.canonical(manual), storage.canonical(ai))
        self.assertIs(numerical_queue.same_config, metrics.same_config)

    def test_config_differences_keep_missing_and_changed_fields(self):
        self.assertEqual(metrics.configuration_differences({"a": 2, "b": 1}, {"a": 3, "c": 4}), {
            "a": {"actual": 2, "reference": 3},
            "b": {"actual": 1, "reference": None},
            "c": {"actual": None, "reference": 4},
        })
        self.assertFalse(metrics.same_config(True, 1))

    def test_density_and_relative_difference(self):
        self.assertEqual(metrics.density_errors(np.array([0., 1.]), np.array([0.5, 1.])), (0.25, 0.5))
        with self.assertRaises(ValueError):
            metrics.density_errors(np.ones((2, 1)), np.ones(2))
        self.assertEqual(metrics.relative_difference(4., 5.), 0.25)
        self.assertEqual(metrics.relative_difference(5., 4.), 0.2)
        self.assertEqual(metrics.relative_difference(0., 0.), 0.)

    def test_repeatability_record_uses_reference_denominator(self):
        ref = {"last_evaluated_design": dict.fromkeys(repeatability_probe.FIELDS, 4.)}
        actual = {"last_evaluated_design": dict.fromkeys(repeatability_probe.FIELDS, 5.)}
        result = repeatability_probe.compare(actual, np.array([0.5, 1.]), ref, np.array([0., 1.]), "vs_manual_original")
        self.assertEqual(result, {
            "vs_manual_original_density_mae": 0.25,
            "vs_manual_original_density_max_abs": 0.5,
            **{"vs_manual_original_relative_" + k: 0.25 for k in repeatability_probe.FIELDS},
        })

    def test_evaluation_reference_cases(self):
        for prompt_id, case in evaluation.REFERENCE.items():
            with self.subTest(case=case):
                session = Session(original_request="Reference benchmark", spec=case_spec(case), review=Review(), parse_completed=True)
                form = SimpleNamespace(fid="a" * 32, error=None, state="ready", session=session)
                result = evaluation.measure(prompt_id, form)
                self.assertTrue(result["full_config_match"])
                self.assertTrue(result["critical_field_match"])
                self.assertEqual(result["full_config_differences"], {})
                self.assertEqual(result["model_calls"], 0)
                self.assertEqual(result["engineering_review"], "pending")

    def test_saved_matrix_audit_record(self):
        case = "cantilever2d_partial"
        fid = "a" * 32
        session = Session(original_request="Reference benchmark", spec=case_spec(case), review=Review(), parse_completed=True)
        row = {"FID": fid, "Trial": "case_r1", "Model": "offline", "Case": case, "Ready": "True", "Fidelity": "True"}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / fid
            path.mkdir()
            (path / "session.json").write_text(session.model_dump_json())
            result = audit_matrix.audit(row, Path(tmp))
        self.assertTrue(result["full_config_match"])
        self.assertEqual(result["full_config_differences"], {})
        self.assertEqual(result["matrix_ready"], "True")
        self.assertEqual(result["usage"], [])
