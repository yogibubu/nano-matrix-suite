#!/usr/bin/env python3
"""Install MRCC support aliases required by the PCS2 basis contract.

MRCC derives the OptRI name from the orbital basis and therefore requests
``may-cc-pVTZ-OPTRI`` for F12 calculations.  H/He use cc-pVTZ, Li--Ne start
from aug-cc-pVTZ, and Na--Ar start from aug-cc-pV(T+d)Z so that the additional
tight-d function is retained throughout the third period.  The minimally
augmented orbital basis uses the complete aug-cc-pVTZ OptRI auxiliary space;
this script copies that section under the derived name without changing its
exponents.

The MP2 core-valence correction uses cc-pwCVTZ on atoms with core electrons,
but H and He must use cc-pVTZ.  MRCC accepts one global basis name in this
adapter, so exact cc-pVTZ aliases named cc-pwCVTZ are installed only in the H
and He element files.  No exponents or contraction coefficients are changed.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path


DEFAULT_ELEMENTS = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
)
THIRD_PERIOD_ELEMENTS = {"Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"}


def _orbital_source_name(element: str) -> str:
    if element in {"H", "He"}:
        return "cc-pVTZ"
    if element in THIRD_PERIOD_ELEMENTS:
        return "aug-cc-pV(T+d)Z"
    return "aug-cc-pVTZ"


def _section_span(text: str, element: str, name: str) -> tuple[int, int] | None:
    header = re.compile(
        rf"(?mi)^{re.escape(element)}:{re.escape(name)}[ \t]*$"
    )
    match = header.search(text)
    if match is None:
        return None
    next_header = re.search(
        rf"(?m)^{re.escape(element)}:[^\n]+$", text[match.end() :]
    )
    end = len(text) if next_header is None else match.end() + next_header.start()
    return match.start(), end


def _section(text: str, element: str, name: str) -> str | None:
    span = _section_span(text, element, name)
    return None if span is None else text[slice(*span)].rstrip()


def _aliased_section(source: str, element: str, target_name: str) -> str:
    lines = source.splitlines()
    lines[0] = f"{element}:{target_name}"
    return "\n".join(lines)


def _replace_or_append(text: str, element: str, name: str, section: str) -> str:
    span = _section_span(text, element, name)
    payload = section.rstrip() + "\n\n"
    if span is None:
        return text.rstrip() + "\n\n" + payload
    start, end = span
    return text[:start] + payload + text[end:].lstrip("\n")


def _basis_groups(section: str) -> list[list[str]]:
    return [group.splitlines() for group in re.split(r"\n\s*\n", section.strip())]


def _parse_basis(section: str):
    groups = _basis_groups(section)
    counts = [[int(value) for value in line.split()] for line in groups[1]]
    angular, ncontr, nprim = counts[1], counts[2], counts[3]
    shells = []
    for index, (lval, nco, npr) in enumerate(zip(angular, ncontr, nprim, strict=True)):
        exponents = [float(value) for line in groups[2 + 2 * index] for value in line.split()]
        matrix = [
            [float(value) for value in line.split()]
            for line in groups[3 + 2 * index]
        ]
        if len(exponents) != npr or len(matrix) != npr or any(len(row) != nco for row in matrix):
            raise RuntimeError(f"invalid MRCC source dimensions for l={lval}")
        shells.append([lval, exponents, matrix])
    return shells


def _format_may_basis(element: str, source: str) -> str:
    shells = _parse_basis(source)
    for shell in shells:
        lval, exponents, matrix = shell
        if lval in {2, 3}:
            if len(exponents) < 2 or len(matrix[0]) < 2:
                raise RuntimeError(f"{element}: cannot remove diffuse l={lval} shell")
            shell[1] = exponents[:-1]
            shell[2] = [row[:-1] for row in matrix[:-1]]
    angular = [shell[0] for shell in shells]
    nprim = [len(shell[1]) for shell in shells]
    ncontr = [len(shell[2][0]) for shell in shells]
    lines = [
        f"{element}:may-cc-pVTZ",
        "May-cc-pVTZ: augmented triple-zeta source without diffuse d/f; "
        "tight d retained for Na-Ar",
        " ",
        f"{len(shells):5d}",
        "".join(f"{value:5d}" for value in angular),
        "".join(f"{value:5d}" for value in ncontr),
        "".join(f"{value:5d}" for value in nprim),
        " ",
    ]
    for _, exponents, matrix in shells:
        lines.append("".join(f"{value:24.12f}" for value in exponents))
        lines.append(" ")
        lines.extend("".join(f"{value:24.12f}" for value in row) for row in matrix)
        lines.append(" ")
    return "\n".join(lines).rstrip()


def install_orbital_bases(basis_root: Path, elements: tuple[str, ...]) -> None:
    """Install the complete H--Ar PCS2 orbital-basis contract."""

    for element in elements:
        path = basis_root / element
        text = path.read_text()
        source_name = _orbital_source_name(element)
        source = _section(text, element, source_name)
        if source is None:
            original = path.with_name(f"{element}.before-may")
            if original.is_file():
                source = _section(original.read_text(), element, source_name)
        if source is None:
            raise RuntimeError(f"{element}: {source_name} source not found")
        if _section(text, element, source_name) is None:
            text = _replace_or_append(text, element, source_name, source)
        replacement = (
            _aliased_section(source, element, "may-cc-pVTZ")
            if element in {"H", "He"}
            else _format_may_basis(element, source)
        )
        backup = path.with_name(f"{element}.before-pcs2-basis-support")
        if not backup.exists():
            shutil.copy2(path, backup)
        path.write_text(_replace_or_append(text, element, "may-cc-pVTZ", replacement))
        detail = (
            "exact cc-pVTZ"
            if element in {"H", "He"}
            else f"{source_name} minus diffuse d/f"
        )
        print(f"{element}: installed may-cc-pVTZ ({detail})")


def install_aliases(basis_root: Path, elements: tuple[str, ...]) -> None:
    for element in elements:
        path = basis_root / element
        text = path.read_text()
        if _section(text, element, "may-cc-pVTZ-OPTRI") is not None:
            print(f"{element}: already installed")
            continue

        source_name = "aug-cc-pVTZ-OPTRI"
        source = _section(text, element, source_name)
        if source is None:
            source_name = "cc-pVTZ-F12-OPTRI"
            source = _section(text, element, source_name)
        if source is None:
            raise RuntimeError(f"{element}: no triple-zeta OptRI source found")

        alias = _aliased_section(source, element, "may-cc-pVTZ-OPTRI")
        backup = path.with_name(f"{element}.before-may-optri")
        if not backup.exists():
            shutil.copy2(path, backup)
        path.write_text(text.rstrip() + "\n\n" + alias + "\n")
        print(f"{element}: installed from {source_name}")


def install_hydrogen_core_valence_aliases(basis_root: Path) -> None:
    for element in ("H", "He"):
        path = basis_root / element
        text = path.read_text()
        if _section(text, element, "cc-pwCVTZ") is not None:
            print(f"{element}: cc-pwCVTZ compatibility alias already installed")
            continue
        source = _section(text, element, "cc-pVTZ")
        if source is None:
            raise RuntimeError(f"{element}: cc-pVTZ source not found")
        alias = _aliased_section(source, element, "cc-pwCVTZ")
        backup = path.with_name(f"{element}.before-pcs2-core-valence-alias")
        if not backup.exists():
            shutil.copy2(path, backup)
        path.write_text(text.rstrip() + "\n\n" + alias + "\n")
        print(f"{element}: installed cc-pwCVTZ compatibility alias from cc-pVTZ")


def install_mp2_fitting_aliases(basis_root: Path, elements: tuple[str, ...]) -> None:
    """Install the derived auxiliary names requested by MRCC DF-MP2."""

    for element in elements:
        path = basis_root / element
        text = path.read_text()
        requested = {
            "cc-pwCVTZ-RI": (
                "aug-cc-pwCVTZ-RI",
                "cc-pVTZ-RI",
            ),
            "cc-pwCVTZ-RI-JK": (
                "cc-pVTZ-RI-JK",
                "def2-QZVPP-RI-JK",
            ),
        }
        changed = False
        for target_name, source_names in requested.items():
            if _section(text, element, target_name) is not None:
                print(f"{element}: {target_name} already installed")
                continue
            source_name = next(
                (name for name in source_names if _section(text, element, name) is not None),
                None,
            )
            if source_name is None:
                raise RuntimeError(f"{element}: no source available for {target_name}")
            source = _section(text, element, source_name)
            assert source is not None
            alias = _aliased_section(source, element, target_name)
            text = _replace_or_append(text, element, target_name, alias)
            changed = True
            print(f"{element}: installed {target_name} from {source_name}")
        if changed:
            backup = path.with_name(f"{element}.before-pcs2-mp2-fitting-aliases")
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_text(text)


def install_may_fitting_aliases(basis_root: Path, elements: tuple[str, ...]) -> None:
    """Install the auxiliary names that MRCC derives for LNO + may-cc-pVTZ."""

    for element in elements:
        path = basis_root / element
        text = path.read_text()
        requested = {
            "may-cc-pVTZ-RI": (
                "aug-cc-pVTZ-RI",
                "cc-pVTZ-RI",
            ),
            "may-cc-pVTZ-RI-JK": (
                "aug-cc-pVTZ-RI-JK",
                "cc-pVTZ-RI-JK",
                "def2-QZVPP-RI-JK",
            ),
        }
        changed = False
        for target_name, source_names in requested.items():
            if _section(text, element, target_name) is not None:
                print(f"{element}: {target_name} already installed")
                continue
            source_name = next(
                (name for name in source_names if _section(text, element, name) is not None),
                None,
            )
            if source_name is None:
                raise RuntimeError(f"{element}: no source available for {target_name}")
            source = _section(text, element, source_name)
            assert source is not None
            text = _replace_or_append(
                text,
                element,
                target_name,
                _aliased_section(source, element, target_name),
            )
            changed = True
            print(f"{element}: installed {target_name} from {source_name}")
        if changed:
            backup = path.with_name(f"{element}.before-pcs2-may-fitting-aliases")
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("basis_root", type=Path)
    parser.add_argument("elements", nargs="*", default=DEFAULT_ELEMENTS)
    args = parser.parse_args()
    install_orbital_bases(args.basis_root, tuple(args.elements))
    install_aliases(args.basis_root, tuple(args.elements))
    install_hydrogen_core_valence_aliases(args.basis_root)
    install_mp2_fitting_aliases(args.basis_root, tuple(args.elements))
    install_may_fitting_aliases(args.basis_root, tuple(args.elements))


if __name__ == "__main__":
    main()
