#!/usr/bin/env python3
"""Audit an MRCC may-cc-pVTZ installation against its source sections."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from install_may_cc_pvtz_optri_mrcc import (
    DEFAULT_ELEMENTS,
    _orbital_source_name,
    _section,
)


def _groups(section: str) -> list[list[str]]:
    return [group.splitlines() for group in re.split(r"\n\s*\n", section.strip())]


def _basis(section: str):
    groups = _groups(section)
    counts = [[int(value) for value in line.split()] for line in groups[1]]
    nshell = counts[0][0]
    angular, ncontr, nprim = counts[1], counts[2], counts[3]
    if not (len(angular) == len(ncontr) == len(nprim) == nshell):
        raise ValueError("inconsistent MRCC shell header")
    shells = []
    for index, (lval, nco, npr) in enumerate(zip(angular, ncontr, nprim, strict=True)):
        exponents = [float(value) for line in groups[2 + 2 * index] for value in line.split()]
        matrix = [
            [float(value) for value in line.split()]
            for line in groups[3 + 2 * index]
        ]
        if len(exponents) != npr or len(matrix) != npr or any(len(row) != nco for row in matrix):
            raise ValueError(f"invalid dimensions for l={lval}")
        shells.append((lval, exponents, matrix))
    return angular, ncontr, nprim, shells


def _same(left, right) -> bool:
    return left == right


def audit(root: Path, elements: tuple[str, ...]) -> None:
    failures: list[str] = []
    for element in elements:
        text = (root / element).read_text()
        may_text = _section(text, element, "may-cc-pVTZ")
        source_name = _orbital_source_name(element)
        source_text = _section(text, element, source_name)
        if source_text is None:
            original = root / f"{element}.before-may"
            if original.is_file():
                source_text = _section(original.read_text(), element, source_name)
        optri = _section(text, element, "may-cc-pVTZ-OPTRI")
        mp2fit = _section(text, element, "cc-pwCVTZ-RI")
        jkfit = _section(text, element, "cc-pwCVTZ-RI-JK")
        may_mp2fit = _section(text, element, "may-cc-pVTZ-RI")
        may_jkfit = _section(text, element, "may-cc-pVTZ-RI-JK")
        if (
            may_text is None
            or source_text is None
            or optri is None
            or mp2fit is None
            or jkfit is None
            or may_mp2fit is None
            or may_jkfit is None
        ):
            failures.append(f"{element}: missing orbital/source/auxiliary section")
            continue
        try:
            may = _basis(may_text)
            source = _basis(source_text)
        except ValueError as exc:
            failures.append(f"{element}: {exc}")
            continue
        if element in {"H", "He"}:
            valid = _same(may, source)
        else:
            valid = may[:1] == source[:1]
            for (lval, may_exp, may_mat), (_, src_exp, src_mat) in zip(
                may[3], source[3], strict=True
            ):
                if lval in {2, 3}:
                    valid &= may_exp == src_exp[:-1]
                    valid &= may_mat == [row[:-1] for row in src_mat[:-1]]
                else:
                    valid &= may_exp == src_exp and may_mat == src_mat
        status = "PASS" if valid else "FAIL"
        print(f"{element}: {status} ({source_name})")
        if not valid:
            failures.append(f"{element}: transformed basis differs from contract")
    if failures:
        raise SystemExit("\n".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("basis_root", type=Path)
    parser.add_argument("elements", nargs="*", default=DEFAULT_ELEMENTS)
    args = parser.parse_args()
    audit(args.basis_root, tuple(args.elements))


if __name__ == "__main__":
    main()
