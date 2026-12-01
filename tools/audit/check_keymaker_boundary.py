"""Fail when the new KEYMAKER runtime contract imports scientific kernels."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

ALLOWED_MATRIX_ROOTS = {"matrix_core", "matrix_engines", "matrix_qm", "matrix_gui"}


def _scientific_module(name: str) -> bool:
    root = name.split(".", 1)[0]
    return root in {"numpy", "scipy"} or (
        root.startswith("matrix_") and root not in ALLOWED_MATRIX_ROOTS
    )


def violations(root: Path) -> list[str]:
    if not root.is_dir():
        return [f"KEYMAKER runtime root does not exist: {root}"]
    result: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            result.append(f"{path}:{exc.lineno}: cannot audit invalid Python")
            continue
        for node in ast.walk(tree):
            modules: tuple[str, ...] = ()
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                modules = (node.module or "",)
            elif isinstance(node, ast.Call) and node.args:
                function = node.func
                dynamic = (
                    isinstance(function, ast.Name)
                    and function.id in {"__import__", "import_module"}
                ) or (
                    isinstance(function, ast.Attribute) and function.attr == "import_module"
                )
                if dynamic and isinstance(node.args[0], ast.Constant):
                    value = node.args[0].value
                    if isinstance(value, str):
                        modules = (value,)
            for module in modules:
                if _scientific_module(module):
                    result.append(f"{path}:{node.lineno}: scientific import {module}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("packages/matrix-gui/src/matrix_gui/keymaker_runtime"))
    args = parser.parse_args()
    found = violations(args.root)
    if found:
        print("KEYMAKER runtime boundary violations:")
        print("\n".join(found))
        return 1
    print(f"KEYMAKER runtime boundary clean: {args.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
