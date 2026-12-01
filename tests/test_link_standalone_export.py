"""Lightweight packaging tests: synthetic sources only, no scientific imports/builds."""

import ast
import json
from pathlib import Path
import runpy
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tools.build import build_link_standalone as builder


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "parent"
        self.root.mkdir()
        self.template = self.root / builder.TEMPLATES
        shutil.copytree(builder.ROOT / builder.TEMPLATES, self.template)
        for name in ("LICENSE", "VERSION", "pyproject.toml"):
            (self.root / name).write_text("synthetic\n")
        self.project("matrix-link", ['matrix-child[extra]'])
        self.project("matrix-child", ['matrix-link'], {'extra': ['matrix-leaf', 'numpy>=1']})
        self.project("matrix-leaf", [])
        test = self.root / "tests/test_sample.py"
        test.parent.mkdir()
        test.write_text('def test_sample():\n    assert True\n')
        config = json.loads((self.template / "profiles.json").read_text())
        for value in config.values():
            value["requirements"] = ["matrix-link"]
            value["tests"] = ["tests/test_sample.py"]
            value["fixtures"] = []
        (self.template / "profiles.json").write_text(json.dumps(config))
        self.output = self.base / "destination/standalone"
        self.output.parent.mkdir()
        self.git = patch.object(builder.subprocess, "check_output", side_effect=self.fake_git)
        self.git.start()
        self.addCleanup(self.git.stop)

    def project(self, name, dependencies, extras=None):
        path = self.root / "packages" / name
        path.mkdir(parents=True, exist_ok=True)
        text = '[project]\nname = ' + json.dumps(name) + '\nversion = "1.0"\n'
        text += 'dependencies = ' + json.dumps(dependencies) + '\n'
        if extras:
            text += '[project.optional-dependencies]\n'
            text += '\n'.join(key + ' = ' + json.dumps(value) for key, value in extras.items())
        (path / "pyproject.toml").write_text(text)
        (path / "runtime.json").write_text('{"working": true}\n')

    def fake_git(self, command, **kwargs):
        if command[1] == "rev-parse":
            return "context-head\n"
        if command[1] == "status":
            return " M packages/matrix-link/runtime.json\n"
        if command[1] == "ls-files":
            files = set()
            for name in command[command.index("--") + 1:]:
                path = self.root / name
                if path.is_file() or path.is_symlink():
                    files.add(name)
                elif path.is_dir():
                    files.update(str(p.relative_to(self.root)) for p in path.rglob("*") if p.is_file() or p.is_symlink())
            return ("\0".join(sorted(files)) + "\0").encode()
        raise AssertionError(command)

    def export(self, profile="link"):
        return builder.export(self.root, self.output, profile, working_source=True)

    def test_closure_follows_extras_and_cycles(self):
        projects, extras = builder.dependency_closure(self.root, ["matrix-link"])
        self.assertEqual(set(projects), {"matrix-link", "matrix-child", "matrix-leaf"})
        self.assertEqual(extras["matrix-child"], ["extra"])

    def test_snapshot_and_portable_installer_integrity(self):
        record = self.export()
        self.assertEqual(record["source_mode"], "working-tree")
        self.assertIn(" M packages", record["selected_git_status"])
        facade = json.loads((self.output / "src/link_standalone/profile.json").read_text())
        self.assertEqual(set(facade), {"profile", "module", "canonical_exports", "limitations"})
        verify = runpy.run_path(str(self.output / "install.py"))["verify"]
        self.assertEqual(verify(self.output)["files"], record["files"])
        (self.output / "source/packages/matrix-link/runtime.json").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify(self.output)

    def test_reject_unlisted_source(self):
        self.export()
        (self.output / "source/packages/matrix-link/setup.py").write_text("unexpected")
        verify = runpy.run_path(str(self.output / "install.py"))["verify"]
        with self.assertRaisesRegex(ValueError, "Unlisted source"):
            verify(self.output)

    def test_requires_explicit_snapshot_and_never_overwrites(self):
        with self.assertRaisesRegex(ValueError, "working-source"):
            builder.export(self.root, self.output, "link")
        self.export()
        with self.assertRaises(FileExistsError):
            self.export()

    def test_selected_internal_alias_materializes_and_records_target(self):
        package = self.root / "packages/matrix-link"
        (package / "alias.json").symlink_to("runtime.json")
        record = self.export()
        exported = self.output / "source/packages/matrix-link/alias.json"
        self.assertFalse(exported.is_symlink())
        self.assertEqual(exported.read_bytes(), (package / "runtime.json").read_bytes())
        self.assertEqual(record["materialized_symlink_targets"]["packages/matrix-link/alias.json"], "runtime.json")

    def test_external_alias_rejected(self):
        (self.root / "packages/matrix-link/alias.json").symlink_to(self.base / "outside")
        with self.assertRaisesRegex(ValueError, "Unsafe source"):
            self.export()

    def test_unselected_alias_rejected(self):
        (self.root / "outside.json").write_text("{}")
        (self.root / "packages/matrix-link/alias.json").symlink_to("../../outside.json")
        with self.assertRaisesRegex(ValueError, "Unselected"):
            self.export()

    def test_cli_allowed_only_for_ts(self):
        self.project("matrix-cli", [])
        self.project("matrix-link", ["matrix-cli"])
        with self.assertRaisesRegex(ValueError, "matrix-cli"):
            self.export()
        self.assertIn("matrix-cli", self.export("ts")["components"])

    def test_real_profile_aliases_and_test_nodes_exist_by_ast(self):
        profiles = json.loads((builder.ROOT / builder.TEMPLATES / "profiles.json").read_text())
        for profile in profiles.values():
            for target in profile["exports"].values():
                module, symbol = target.split(":")
                owner = module.split(".")[0]
                source = builder.ROOT / "packages" / owner.replace("_", "-") / "src"
                source = source.joinpath(*module.split(".")).with_suffix(".py")
                names = {node.name for node in ast.parse(source.read_text()).body if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))}
                self.assertIn(symbol, names, target)
            for selected in profile["tests"]:
                path, *node = selected.split("::")
                parsed = ast.parse((builder.ROOT / path).read_text())
                if node:
                    self.assertIn(node[0], {n.name for n in parsed.body if isinstance(n, ast.FunctionDef)})
            for fixture in profile.get("fixtures", []):
                self.assertTrue((builder.ROOT / fixture).is_file(), fixture)


if __name__ == "__main__":
    unittest.main()
