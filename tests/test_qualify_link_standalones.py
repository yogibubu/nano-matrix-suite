"""Synthetic release-runner checks; no build, import probe or molecule is run."""

import json
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.release import qualify_link_standalones as runner


class QualificationRunnerTests(unittest.TestCase):
    def revision_records(self):
        previous = {'components': {'matrix-test': '1'},
                    'files': {'source/tests/test_resource.py': 'old', 'src/api.py': 'unchanged'},
                    'source_files': {'tests/test_resource.py': 'old', 'packages/owner.py': 'unchanged'}}
        current = copy.deepcopy(previous)
        current['files']['source/tests/test_resource.py'] = 'new'
        current['source_files']['tests/test_resource.py'] = 'new'
        return previous, current

    def test_test_revision_preserves_every_runtime_byte(self):
        previous, current = self.revision_records()
        self.assertEqual(runner.test_revision_changes(previous, current), ['source/tests/test_resource.py'])
        current['files']['src/api.py'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'confined'):
            runner.test_revision_changes(previous, current)

    def test_test_revision_rejects_metadata_changes_and_removed_files(self):
        previous, current = self.revision_records()
        current['components']['matrix-test'] = '2'
        with self.assertRaisesRegex(ValueError, 'metadata'):
            runner.test_revision_changes(previous, current)
        previous, current = self.revision_records()
        del current['files']['src/api.py']
        with self.assertRaisesRegex(ValueError, 'adds/removes'):
            runner.test_revision_changes(previous, current)

    def test_test_revision_rejects_inconsistent_inventories(self):
        previous, current = self.revision_records()
        current['source_files']['packages/owner.py'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'confined'):
            runner.test_revision_changes(previous, current)

    def test_environment_does_not_inherit_private_or_source_configuration(self):
        with patch.dict("os.environ", {"PYTHONPATH": "/private/source", "PIP_INDEX_URL": "private"}):
            env = runner.environment(Path("/explicit/output"))
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("PIP_INDEX_URL", env)
        self.assertEqual(env["PIP_CONFIG_FILE"], runner.os.devnull)
        self.assertEqual(env["OMP_NUM_THREADS"], "1")

    def test_wrong_hardware_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            with patch.object(runner.platform, "system", return_value="Darwin"), \
                 patch.object(runner.subprocess, "check_output", return_value="MacBook-model\n"):
                with self.assertRaisesRegex(ValueError, "Wrong compute hardware"):
                    runner.qualify(Path(directory), output, "Mac15,14")
            self.assertFalse(output.exists())

    def test_wrong_linux_host_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new"
            with patch.object(runner.platform, "system", return_value="Linux"), \
                 patch.object(runner.platform, "machine", return_value="x86_64"), \
                 patch.object(runner.platform, "node", return_value="wrong-host"):
                with self.assertRaisesRegex(ValueError, "Wrong compute hardware"):
                    runner.qualify(Path(directory), output, "Linux:x86_64:verified-host")
            self.assertFalse(output.exists())

    def test_completed_step_is_not_repeated_and_changed_command_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            (root / "steps").mkdir()
            with patch.object(runner.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as process:
                runner.run_step("test", ["synthetic"], root, root, {})
                runner.run_step("test", ["synthetic"], root, root, {})
                self.assertEqual(process.call_count, 1)
                with self.assertRaisesRegex(ValueError, "Changed step"):
                    runner.run_step("test", ["different"], root, root, {})

    def test_failure_is_recorded_and_can_be_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "logs").mkdir()
            (root / "steps").mkdir()
            with patch.object(runner.subprocess, "run", return_value=SimpleNamespace(returncode=2)):
                with self.assertRaises(RuntimeError):
                    runner.run_step("test", ["synthetic"], root, root, {})
            self.assertEqual(json.loads((root / "steps/test.json").read_text())["returncode"], 2)
            with patch.object(runner.subprocess, "run", return_value=SimpleNamespace(returncode=0)):
                runner.run_step("test", ["synthetic"], root, root, {})
            self.assertEqual(json.loads((root / "steps/test.json").read_text())["returncode"], 0)


if __name__ == "__main__":
    unittest.main()
