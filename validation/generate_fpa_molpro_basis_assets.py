#!/usr/bin/env python3
"""Generate the reusable Molpro orbital bases for the Warden--Sherrill FPAs.

The paper's XZ notation means cc-pVXZ for H--Ne and cc-pV(X+d)Z for
Na--Ar.  Its heavy-augmented variant leaves H/He unaugmented, uses
aug-cc-pVXZ for Li--Ne, and aug-cc-pV(X+d)Z for Na--Ar.

Basis Set Exchange is a generation-time dependency only.  Runtime jobs use
the content-addressed Molpro files committed with the composite protocols.
"""

from __future__ import annotations

import copy
from pathlib import Path

import basis_set_exchange as bse
from basis_set_exchange import writers


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "packages/matrix-link/src/matrix_link/data/basis"


def _basis_name(cardinal: str, *, augmented: bool, second_row: bool) -> str:
    prefix = "aug-" if augmented else ""
    if second_row:
        return f"{prefix}cc-pV({cardinal}+d)Z"
    return f"{prefix}cc-pV{cardinal}Z"


def build_basis(cardinal: str, *, heavy_augmented: bool) -> dict:
    first_row_name = _basis_name(
        cardinal, augmented=heavy_augmented, second_row=False
    )
    second_row_name = _basis_name(
        cardinal, augmented=heavy_augmented, second_row=True
    )
    hydrogen_name = _basis_name(cardinal, augmented=False, second_row=False)

    first_row = bse.get_basis(first_row_name, elements=list(range(3, 11)), fmt=None)
    second_row = bse.get_basis(second_row_name, elements=list(range(11, 19)), fmt=None)
    hydrogen = bse.get_basis(hydrogen_name, elements=[1, 2], fmt=None)
    result = copy.deepcopy(first_row)
    result["elements"] = {}
    for source in (hydrogen, first_row, second_row):
        for atomic_number, element in source["elements"].items():
            result["elements"][atomic_number] = copy.deepcopy(element)

    qualifier = "heavy-aug-" if heavy_augmented else ""
    result["name"] = f"{qualifier}cc-pV({cardinal}+d)Z"
    if heavy_augmented:
        definition = (
            f"cc-pV{cardinal}Z on H/He, aug-cc-pV{cardinal}Z on Li--Ne, "
            f"and aug-cc-pV({cardinal}+d)Z on Na--Ar"
        )
    else:
        definition = (
            f"cc-pV{cardinal}Z on H--Ne and cc-pV({cardinal}+d)Z on Na--Ar"
        )
    result["description"] = (
        f"Warden--Sherrill {qualifier or 'unaugmented '}correlation-consistent "
        f"{cardinal}-zeta orbital basis: {definition}"
    )
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for cardinal in ("T", "Q", "5"):
        for heavy_augmented in (False, True):
            data = build_basis(cardinal, heavy_augmented=heavy_augmented)
            prefix = "heavy-aug-" if heavy_augmented else ""
            target = OUTPUT / f"{prefix}cc-pV({cardinal}+d)Z.molpro"
            target.write_text(
                writers.write_formatted_basis_str(data, "molpro").rstrip() + "\n",
                encoding="utf-8",
            )
            print(target)


if __name__ == "__main__":
    main()
