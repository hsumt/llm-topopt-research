"""Offline tests of package boundaries and evidence compatibility."""
import ast
import subprocess
import sys
from pathlib import Path
from unittest import TestCase

from project.agents import client
from project.evidence import trace
from project.services import execution, formulations, runs
from project.ui import citations, flow_model

ROOT = Path(__file__).resolve().parents[1]


class TestArchitecture(TestCase):
    def test_services_import_without_ui(self):
        code = (
            "import sys; from project.services import runs, formulations; "
            "assert not any(m == 'project.ui' or m.startswith('project.ui.') "
            "for m in sys.modules)"
        )
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True)

    def test_no_ui_imports_in_core_packages(self):
        for package in ('agents', 'formulation', 'services', 'experiments', 'solver', 'evidence'):
            for path in (ROOT / 'project' / package).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.ImportFrom):
                        mod = node.module or ''
                        self.assertFalse(mod == 'project.ui' or mod.startswith('project.ui.'), str(path))
                        if mod == 'project':
                            self.assertNotIn('ui', [n.name for n in node.names], str(path))
                    elif isinstance(node, ast.Import):
                        for name in node.names:
                            self.assertFalse(name.name == 'project.ui' or name.name.startswith('project.ui.'), str(path))

    def test_artifact_locations_unchanged(self):
        self.assertEqual(execution.ARTIFACTS, ROOT / 'artifacts')
        self.assertEqual(formulations.FORMULATIONS, ROOT / 'artifacts' / 'formulations')
        self.assertEqual(formulations.APPROVALS, ROOT / 'artifacts' / 'approvals')
        self.assertEqual(client.CACHE_DIR, ROOT / 'artifacts' / 'cache' / 'formulation')
        self.assertTrue((ROOT / 'project/solver/structural2d/render_paraview.py').is_file())

    def test_process_flow_source_anchors(self):
        for label, (_, anchor, bullets) in flow_model.ABOUT.items():
            for ref in (anchor, *(entry[1] for entry in bullets)):
                if ref:
                    with self.subTest(step=label, anchor=ref):
                        self.assertIsNotNone(citations.cite(ref))

    def test_historical_trace_rule_resolution(self):
        old = citations.rule('assess.problem@lbracket.py:160')
        new = citations.rule('assess.problem@formulation/validation.py:160')
        self.assertIsNotNone(old)
        self.assertEqual(old, new)
        self.assertEqual(old['file'], 'project/formulation/validation.py')
        self.assertRegex(trace.source_version(), r'^src@[a-f0-9]{12}$')
