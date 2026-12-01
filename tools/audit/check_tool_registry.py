#!/usr/bin/env python3
"""Read-only catalog, syntax, duplicate and compatibility audit for tools/scripts."""

from __future__ import annotations

import ast
from collections import Counter
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[2]
STATUSES = {"maintained", "compatibility", "campaign-history", "development", "review"}


def tool_files(root: Path) -> list[Path]:
    """Discover Python, shell and extensionless launchers; skip generated caches."""
    return sorted(
        path for directory in ("tools", "scripts")
        for path in (root / directory).rglob("*")
        if path.is_file() and not path.is_symlink()
        and "__pycache__" not in path.parts
        and (path.suffix in {".py", ".sh", ".bash", ".mjs"} or not path.suffix)
        and path.name != ".DS_Store"
    )


def development_scope(relative: str, registry: dict) -> str | None:
    for scope, patterns in registry["development_scopes"].items():
        if any(fnmatchcase(relative, pattern) for pattern in patterns):
            return scope
    return None


def _safe_path(root: Path, relative: str) -> bool:
    path = PurePosixPath(relative)
    return (
        not path.is_absolute() and ".." not in path.parts
        and (root / relative).resolve().is_relative_to(root.resolve())
    )


def _delegates_to(path: Path, target: str) -> bool:
    """Recognize path-based launchers and imports of canonical module entrypoints."""
    source = path.read_text(encoding="utf-8")
    if target in source:
        return True
    if path.suffix != ".py" or not target.endswith(".py"):
        return False
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    module = target[:-3].replace("/", ".")
    return any(
        isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == module
        and any(alias.name == "main" for alias in node.names)
        for node in ast.walk(tree)
    )


def check_registry(root: Path = ROOT, registry: dict | None = None) -> list[str]:
    """Validate exact catalog coverage, including development tools without merging them."""
    if registry is None:
        registry = json.loads((root / "tools/tool_registry.json").read_text(encoding="utf-8"))
    if registry.get("schema") != "matrix.tool-registry.v2":
        return ["unsupported tool registry schema"]
    errors = []
    files = tool_files(root)
    actual = {p.relative_to(root).as_posix(): p for p in files}
    entries = registry["tools"]
    for relative in sorted(actual.keys() - entries.keys()):
        errors.append(f"uncatalogued tool: {relative}")
    for relative in sorted(entries.keys() - actual.keys()):
        errors.append(f"missing catalogued tool: {relative}")
    policies = registry["policies"]
    wrappers = registry["compatibility_entrypoints"]
    historical = set(registry["historical_entrypoints"])
    for relative, entry in entries.items():
        if not _safe_path(root, relative):
            errors.append(f"unsafe catalog path: {relative}")
        if entry.get("status") not in STATUSES:
            errors.append(f"invalid status: {relative}")
        for field in ("purpose", "responsibility", "family"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                errors.append(f"missing {field}: {relative}")
        if entry.get("family") not in registry["families"]:
            errors.append(f"undeclared tool family: {relative}")
        scope = development_scope(relative, registry)
        if scope and policies["development_scopes_are_not_consolidated"]:
            if entry.get("status") != "development" or entry.get("scope") != scope:
                errors.append(f"development scope misclassified: {relative}")
        if (entry.get("status") == "compatibility") != (relative in wrappers):
            errors.append(f"compatibility classification mismatch: {relative}")
        if (entry.get("status") == "campaign-history") != (relative in historical):
            errors.append(f"history classification mismatch: {relative}")

    hashes = {}
    for relative, path in actual.items():
        if relative.startswith("tools/"):
            parts = PurePosixPath(relative).parts
            if len(parts) == 2 and path.suffix == ".py" and path.name not in registry["root_python"]:
                errors.append(f"uncategorized tool: {relative}")
        content = path.read_bytes()
        if path.suffix == ".py":
            try:
                tree = ast.parse(content, filename=relative)
            except (SyntaxError, ValueError) as exc:
                errors.append(f"tool does not parse: {relative}: {exc}")
                continue
            if policies["require_module_docstrings"] and ast.get_docstring(tree) is None:
                errors.append(f"tool lacks module documentation: {relative}")
        # Ignore empty files and package markers; these contain no duplicated tool logic.
        if content.strip() and path.name != "__init__.py":
            hashes.setdefault(hashlib.sha256(content).hexdigest(), []).append(relative)
    if policies["one_canonical_tool_per_hash"]:
        for paths in hashes.values():
            if len(paths) > 1:
                errors.append(f"exact duplicate tools: {', '.join(paths)}")

    for wrapper, target in wrappers.items():
        if wrapper not in entries or target not in entries:
            errors.append(f"uncatalogued compatibility route: {wrapper} -> {target}")
        if not _safe_path(root, target) or target not in actual:
            errors.append(f"missing or unsafe canonical target: {target}")
        elif policies["compatibility_wrappers_must_target_canonical_tools"]:
            if wrapper in actual and not _delegates_to(actual[wrapper], target):
                errors.append(f"compatibility entrypoint does not target canonical tool: {wrapper}")
        if target in wrappers:
            errors.append(f"compatibility wrapper chain: {wrapper}")
    return errors


def main() -> int:
    registry = json.loads((ROOT / "tools/tool_registry.json").read_text(encoding="utf-8"))
    errors = check_registry(ROOT, registry)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    counts = Counter(entry["status"] for entry in registry["tools"].values())
    print(f"tool registry: OK ({len(registry['tools'])} catalogued files; {dict(sorted(counts.items()))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
