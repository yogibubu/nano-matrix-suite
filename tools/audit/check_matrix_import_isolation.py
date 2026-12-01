#!/usr/bin/env python3
"""Fail when MATRIX packages resolve outside the expected checkout or environment."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys


DEFAULT_MODULES = (
    "matrix_core",
    "matrix_chem",
    "matrix_engines",
    "matrix_qm",
    "matrix_smith",
    "matrix_switch",
    "matrix_gf",
    "matrix_trinity",
    "matrix_xtb",
    "matrix_pyscf",
    "matrix_gaussian",
    "matrix_rovib",
    "matrix_neo",
    "matrix_thermo",
    "matrix_vpt2_vci",
    "matrix_zaff",
)


def add_source_checkout_paths(source_root: Path) -> None:
    for src in sorted((source_root / "packages").glob("*/src"), reverse=True):
        text = str(src.resolve())
        if text not in sys.path:
            sys.path.insert(0, text)


def audit_import_origins(
    expected_root: Path,
    modules: tuple[str, ...] = DEFAULT_MODULES,
) -> dict[str, Path]:
    expected = expected_root.resolve()
    offenders: dict[str, Path] = {}
    for name in modules:
        module = import_module(name)
        origin_text = getattr(module, "__file__", None)
        if not origin_text:
            raise RuntimeError(f"MATRIX module has no import origin: {name}")
        origin = Path(origin_text).resolve()
        if not origin.is_relative_to(expected):
            offenders[name] = origin
    return offenders


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--module", action="append", default=[])
    parser.add_argument("--require-native", action="append", default=[])
    args = parser.parse_args(argv)

    if args.source_root is not None:
        add_source_checkout_paths(args.source_root)
    modules = tuple(args.module) if args.module else DEFAULT_MODULES
    offenders = audit_import_origins(args.expected_root, modules)
    for name in args.require_native:
        module = import_module(name)
        origin = Path(str(getattr(module, "__file__", ""))).resolve()
        if origin.suffix not in {".so", ".pyd", ".dylib"} or not origin.is_relative_to(
            args.expected_root.resolve()
        ):
            offenders[name] = origin
    if offenders:
        print("MATRIX import isolation failed:", file=sys.stderr)
        for name, origin in sorted(offenders.items()):
            print(f"  {name}: {origin}", file=sys.stderr)
        print(f"Expected every origin below: {args.expected_root.resolve()}", file=sys.stderr)
        return 2
    print(f"MATRIX import isolation passed for {len(modules)} packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
