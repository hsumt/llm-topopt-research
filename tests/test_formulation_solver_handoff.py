"""Offline, deterministic AI-to-Composer integration tests (no LLM, no FEniCSx).

Run: python -m unittest discover -s tests -p 'test_formulation_solver_handoff.py' -v
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from project.formulation import validation
from project.formulation.models import ProblemSpec, Review, Session, Value
from project.solver.structural2d.config import Structural2DConfig, reference_cases
from project.services.formulations import _block_config
from project.formulation.workflow import ready_to_try


def problem(*, multiple: bool = True, simultaneous: bool = True) -> ProblemSpec:
    original = reference_cases()["cantilever2d_partial"]
    load_case = "simultaneous" if simultaneous else None
    loads = [
        {"name": "Lower traction", "kind": "total_force", "location": "right",
         "interval": {"value": [18, 26], "unit": "mm"},
         "magnitude": {"value": [0, -400], "unit": "N"},
         "load_case": load_case},
    ]
    if multiple:
        loads.append({
            "name": "Upper traction", "kind": "total_force", "location": "right",
            "interval": {"value": [36, 44], "unit": "mm"},
            "magnitude": {"value": 0.6, "unit": "kN"},
            "direction": "-y", "load_case": load_case,
        })
    return ProblemSpec.model_validate({
        "name": "Composer two-patch cantilever", "problem_kind": "optimization",
        "geometry": {"template": "rectangle2d_levelset", "physical_dimension": 2,
                     "hole_role": "initial_void",
                     "parameters": {
                         "lx": {"value": 120, "unit": "mm"},
                         "ly": {"value": 60, "unit": "mm"},
                         "thickness": {"value": 10, "unit": "mm"},
                         "hole_radius": {"value": 6, "unit": "mm"},
                         "hole_centers": {"value": [[x * 1000, y * 1000]
                                                    for x, y in original.hole_centers_m], "unit": "mm"},
                     }},
        "physics": {"family": "solid_mechanics", "regime": "linear_static",
                    "representation": "2d_plane_stress"},
        "materials": [{"name": "Isotropic steel", "region": "domain",
                       "properties": {"E": {"value": 200, "unit": "GPa"},
                                      "nu": {"value": 0.3, "unit": "1"}}}],
        "boundary_conditions": [
            {"name": "Partial clamp", "kind": "clamped", "location": "left",
             "components": ["x", "y"],
             "interval": {"value": [0, 30], "unit": "mm"}}],
        "loads": loads,
        "optimization": {
            "design_variable": "material_distribution", "stress_requirement": "volume_only",
            "objectives": [{"sense": "minimize", "quantity": "compliance"}],
            "constraints": [{"quantity": "volume_fraction", "relation": "<=",
                             "limit": {"value": 45, "unit": "%"}, "region": "domain"}],
        },
    })


class TestComposerAIHandoff(TestCase):
    def test_one_load_retains_legacy_config(self):
        assessment = validation.assess_spec(problem(multiple=False, simultaneous=False))
        self.assertTrue(assessment.ready, [i.description for i in assessment.issues])
        self.assertIsNone(getattr(assessment.config, "traction_patches_m", None))
        self.assertEqual(tuple(assessment.config.force_n), (0, -400))

    def test_explicit_zero_displacement_vector_is_valid(self):
        spec = problem()
        spec.boundary_conditions[0].value = Value(value=[0, 0], unit="mm")
        result = validation.assess_spec(spec)
        self.assertFalse(any(i.field == "boundary_conditions.0.value" for i in result.issues))
        if "traction_patches_m" in {f.name for f in fields(Structural2DConfig)}:
            self.assertTrue(result.ready, [i.description for i in result.issues])

    def test_nonzero_displacement_vector_still_rejected(self):
        spec = problem()
        spec.boundary_conditions[0].value = Value(value=[0, 1], unit="mm")
        result = validation.assess_spec(spec)
        self.assertFalse(result.ready)
        self.assertTrue(any(i.field == "boundary_conditions.0.value" for i in result.issues))

    def test_explicit_mesh_is_compiled_and_checked(self):
        spec = problem()
        spec.geometry.mesh_shape = (60, 30)
        captured = {}
        def catch(data):
            captured.update(data)
            return SimpleNamespace(**data)
        with patch.object(Structural2DConfig, "from_dict", side_effect=catch):
            result = validation.assess_spec(spec)
        self.assertTrue(result.ready, [i.description for i in result.issues])
        self.assertEqual(captured["nelx"], 60)
        spec.geometry.mesh_shape = (60, 35)
        result = validation.assess_spec(spec)
        self.assertFalse(result.ready)
        self.assertTrue(any(i.field == "geometry.mesh_shape" for i in result.issues))

    def test_missing_volume_region_is_not_assumed(self):
        spec = problem()
        spec.optimization.constraints[0].region = None
        result = validation.assess_spec(spec)
        self.assertFalse(result.ready)
        self.assertTrue(any(i.field == "optimization.constraints" for i in result.issues))

    def test_two_loads_compiled_without_averaging_or_dropping(self):
        captured = {}
        def catch(data):
            captured.update(data)
            return SimpleNamespace(**data)
        with patch.object(Structural2DConfig, "from_dict", side_effect=catch):
            assessment = validation.assess_spec(problem())
        self.assertTrue(assessment.ready, [i.description for i in assessment.issues])
        self.assertEqual(captured["force_n"], (0, -1000))
        expected = (("right", .018, .026, (0., -400.)),
                    ("right", .036, .044, (0., -600.)))
        for actual, target in zip(captured["traction_patches_m"], expected):
            self.assertEqual(actual[0], target[0])
            for a, b in zip(actual[1:3], target[1:3]):
                self.assertAlmostEqual(a, b, places=12)
            self.assertEqual(actual[3], target[3])
        self.assertAlmostEqual(captured["traction_interval_m"][0], .018, places=12)
        self.assertAlmostEqual(captured["traction_interval_m"][1], .026, places=12)

    def test_missing_case_blocks_with_deterministic_question(self):
        spec = problem(simultaneous=False)
        result = validation.assess_spec(spec)
        self.assertFalse(result.ready)
        self.assertTrue(any(i.kind == "decision" and i.key == "solver_rectangle_loads_load_case"
                            for i in result.issues))
        self.assertTrue(any("simultaneously" in q.prompt for q in result.questions))
        session = Session(original_request="test", spec=spec, review=Review(), parse_completed=True)
        self.assertFalse(ready_to_try(session))

    def test_separate_load_cases_cannot_be_summed(self):
        spec = problem()
        spec.loads[1].load_case = "LC2"
        self.assertFalse(validation.assess_spec(spec).ready)

    def test_missing_second_patch_interval_never_drops_that_load(self):
        spec = problem()
        spec.loads[1].interval = None
        result = validation.assess_spec(spec)
        self.assertFalse(result.ready)
        self.assertTrue(any(i.field == "loads.1.interval" for i in result.issues))
        self.assertIsNone(result.config)

    def test_conflicting_vector_and_direction_rejected(self):
        spec = problem()
        spec.loads[0].direction = "+y"
        result = validation.assess_spec(spec)
        self.assertFalse(result.ready)
        self.assertTrue(any(i.field == "loads.0.magnitude" for i in result.issues))

    def test_multi_case_aggregation_rejected(self):
        spec = problem()
        spec.optimization.objectives[0].aggregation = "max"
        result = validation.assess_spec(spec)
        self.assertFalse(result.ready)
        self.assertTrue(any(i.field == "optimization.objectives" for i in result.issues))

    def test_run_plan_refuses_ambiguous_grouping(self):
        from project.services.execution import run_plan
        spec = problem(simultaneous=False)
        session = Session(original_request="Two loads", spec=spec,
                          review=Review(), parse_completed=True)
        with self.assertRaisesRegex(ValueError, "blocking specification"):
            run_plan(session, max_iterations=1, ranks=1)

    def test_unsupported_point_load_cannot_be_reinterpreted(self):
        spec = problem()
        spec.loads[1].kind = "point_force"
        self.assertFalse(validation.assess_spec(spec).ready)

    def test_approval_preview_displays_separate_forces(self):
        legacy = reference_cases()["cantilever2d_partial"]
        class ConfigProxy:
            traction_patches_m = (
                ("right", .018, .026, (0., -400.)),
                ("right", .036, .044, (0., -600.)),
            )
            def __getattr__(self, name): return getattr(legacy, name)
        loads = [x for x in _block_config(ConfigProxy()) if x["kind"] == "loads"]
        self.assertEqual(len(loads), 2)
        self.assertEqual([x["params"]["total_force_n"] for x in loads], [[0., -400.], [0., -600.]])
        self.assertEqual([x["params"]["interval_m"] for x in loads], [[.018,.026],[.036,.044]])

    def test_reference_configs_unchanged(self):
        for name, config in reference_cases().items():
            with self.subTest(name=name):
                data = config.to_dict()
                self.assertNotIn("traction_patches_m", data)
                self.assertEqual(Structural2DConfig.from_dict(data), config)

    def test_actual_composer_config_when_installed(self):
        if "traction_patches_m" not in {f.name for f in fields(Structural2DConfig)}:
            self.skipTest("Snapshot predates Composer; run in actual feature branch")
        result = validation.assess_spec(problem())
        self.assertTrue(result.ready, [i.description for i in result.issues])
        self.assertEqual(len(result.config.traction_patches_m), 2)
        self.assertEqual(result.config.force_n, (0.0, -1000.0))


if __name__ == "__main__":
    main()
