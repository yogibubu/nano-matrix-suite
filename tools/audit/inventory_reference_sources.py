"""Rebuild public API and distribution inventories from the pinned Git sources."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/audit/reference"


def _strings(node):
    return {
        child.value for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, str)
    }


def declared_exports(source):
    """Read explicit exports and known lazy export declarations without execution."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        targets, value = set(), None
        if isinstance(node, ast.Assign):
            targets = {target.id for target in node.targets if isinstance(target, ast.Name)}
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets, value = {node.target.id}, node.value
        if value is not None:
            if "__all__" in targets:
                names.update(name for name in _strings(value) if name.isidentifier())
            if targets & {"_LAZY_EXPORTS", "_EXPORTS"} and isinstance(value, ast.Dict):
                names.update(key.value for key in value.keys if isinstance(key, ast.Constant) and isinstance(key.value, str))
            if "_LAZY_EXPORT_GROUPS" in targets and isinstance(value, (ast.Tuple, ast.List)):
                for group in value.elts:
                    if isinstance(group, (ast.Tuple, ast.List)) and len(group.elts) == 2:
                        names.update(_strings(group.elts[1]))
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "_exports" and len(node.args) == 2:
                if isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                    names.update(node.args[1].value.split())
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "__all__":
                for arg in node.args:
                    names.update(name for name in _strings(arg) if name.isidentifier())
    return sorted(names)


SOURCE_REVISIONS = {
    "refs/reference-sources/main": "df97fb4dc52577127e1d66601254e5708c9e80b2",
    "refs/reference-sources/lock": "c7a751b796460c7d667651af985c56915044e9ef",
}


def _git(*arguments):
    # Published source branches keep these objects reachable in a fresh clone;
    # custom local refs need not exist on a collaborator's machine.
    pinned = []
    for argument in arguments:
        for ref, revision in SOURCE_REVISIONS.items():
            if argument == ref or argument.startswith(ref + ":"):
                argument = revision + argument[len(ref):]
                break
        pinned.append(argument)
    return subprocess.check_output(["git", *pinned], cwd=ROOT, text=True)


def main():
    api, distribution = [], []
    for ref in ("refs/reference-sources/main", "refs/reference-sources/lock"):
        revision = _git("rev-parse", ref).strip()
        paths = set(_git("ls-tree", "-r", "--name-only", ref, "packages").splitlines())
        cache = {}

        def exports_at(path):
            if path in cache:
                return cache[path]
            source = _git("show", f"{ref}:{path}")
            names = set(declared_exports(source))
            cache[path] = names
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom) and node.module and any(a.name == "__all__" for a in node.names):
                    if node.level:
                        base = Path(path).parent
                        for _ in range(node.level - 1):
                            base = base.parent
                        target = base / node.module.replace(".", "/")
                        candidates = (str(target)+".py", str(target / "__init__.py"))
                        destination = next((p for p in candidates if p in paths), None)
                        if destination:
                            names.update(exports_at(destination))
            # oracle_qm replaces itself with the canonical matrix_qm module.
            if path.endswith("/oracle_qm/__init__.py"):
                names.update(exports_at(path.replace("/oracle_qm/", "/matrix_qm/")))
            return names

        for path in sorted(paths):
            parts = path.split("/")
            if len(parts) == 5 and parts[-1] == "__init__.py":
                api.append(dict(ref=ref, revision=revision, path=path, module=parts[-2], exports=sorted(exports_at(path))))
            if len(parts) == 3 and parts[-1] == "pyproject.toml":
                project = tomllib.loads(_git("show", f"{ref}:{path}"))["project"]
                distribution.append(dict(source=ref.rsplit("/", 1)[-1], revision=revision, path=path,
                    optional_groups=sorted(project.get("optional-dependencies", {})),
                    scripts=project.get("scripts", {}), gui_scripts=project.get("gui-scripts", {})))
    for filename, data in (("public-api-source-inventory.json", api), ("distribution-source-inventory.json", distribution)):
        (OUTPUT / filename).write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()
