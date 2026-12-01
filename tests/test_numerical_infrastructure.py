"""Offline tests of numerical process isolation and saved history parsing."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from project.solver.process import numerical_environment
from project.solver.results import HEADER, read_history
from project.services import execution
from project.experiments.numerical_queue import logged_metrics

ROOT = Path(__file__).resolve().parents[1]


class TestNumericalInfrastructure(TestCase):
    def test_environment_preserves_runtime_without_model_credentials(self):
        source = {
            'PATH': '/runtime/bin', 'LD_LIBRARY_PATH': '/runtime/lib',
            'OMPI_ALLOW_RUN_AS_ROOT': '1', 'OMP_NUM_THREADS': '8',
            'AZURE_OPENAI_API_KEY': 'dummy', 'AZURE_CLAUDE_API_KEY': 'dummy',
            'ANTHROPIC_FOUNDRY_API_KEY': 'dummy', 'OPENAI_API_KEY': 'dummy',
            'AZURE_OPENAI_ENDPOINT': 'dummy', 'FORMULATION_MODEL': 'dummy',
            'APP_TOKEN': 'dummy', 'APP_SECRET': 'dummy', 'APP_PASSWORD': 'dummy',
        }
        before = source.copy()
        filtered = numerical_environment(source)
        self.assertEqual(source, before)
        self.assertEqual(filtered, {
            'PATH': '/runtime/bin', 'LD_LIBRARY_PATH': '/runtime/lib',
            'OMPI_ALLOW_RUN_AS_ROOT': '1', 'OMP_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
        })

    def test_approved_worker_launch_uses_filtered_copy(self):
        from project.formulation.models import Session, Review
        from project.solver.structural2d.config import case_spec
        session = Session(original_request='reference', spec=case_spec('cantilever2d'),
                          review=Review(), parse_completed=True)
        with TemporaryDirectory() as tmp, patch.object(execution, 'ARTIFACTS', Path(tmp)), \
                patch.object(execution.subprocess, 'Popen') as popen, \
                patch.object(execution, '_process_identity', return_value={'pid': 123}), \
                patch.dict(os.environ, {'AZURE_OPENAI_API_KEY': 'dummy'}):
            folder = execution.launch_run(session, max_iterations=1, ranks=1, approver='test')
            self.assertTrue((folder / 'approval.json').exists())
            self.assertNotIn('AZURE_OPENAI_API_KEY', popen.call_args.kwargs['env'])
            self.assertEqual(os.environ['AZURE_OPENAI_API_KEY'], 'dummy')

    def test_deterministic_run_plan_does_not_import_model_client(self):
        code = '''import sys
from project.services.execution import run_plan
from project.formulation.models import Session, Review
from project.solver.structural2d.config import case_spec
session = Session(original_request='reference', spec=case_spec('cantilever2d'), review=Review(), parse_completed=True)
assert run_plan(session, 100, 1)['max_iterations'] == 100
assert 'project.agents.client' not in sys.modules
'''
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)

    def test_history_header_and_single_iteration(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'convergence.txt'
            path.write_text(HEADER + '\n   0   9.0961e-01   2.3114e-02   1.2608e+07\n')
            expected = [(0, .90961, .023114, 12608000.)]
            self.assertEqual(read_history(path, strict=True), expected)
            self.assertEqual(read_history(path), expected)

    def test_strict_history_rejects_missing_bad_or_nonfinite_data(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'convergence.txt'
            self.assertEqual(read_history(path), [])
            with self.assertRaises(OSError):
                read_history(path, strict=True)
            for text in ('0 .5 .1 2\n', HEADER + '\n', HEADER + '\n1 .5 .1 2\n',
                         HEADER + '\n0 .5 nan 2\n', HEADER + '\n0 .5 .1\n'):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(ValueError):
                        read_history(path, strict=True)

    def test_live_history_and_logged_metrics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'solver').mkdir()
            path = root / 'solver' / 'convergence.txt'
            path.write_text(HEADER + '\n0 .7 .2 200\n1 .5 .3 100\n2 .4')
            rows = read_history(path)
            self.assertEqual(rows, [(0, .7, .2, 200.), (1, .5, .3, 100.)])
            metrics = logged_metrics(root, {'volume_fraction': .4, 'stress_limit_pa': 120.})
            self.assertEqual(metrics['evaluations_recorded'], 2)
            self.assertEqual(metrics['last_logged_iteration'], 1)
            self.assertAlmostEqual(metrics['volume_excess'], .1)
            self.assertEqual(metrics['stress_excess_pa'], -20.)
            with self.assertRaises(ValueError):
                read_history(path, strict=True)
