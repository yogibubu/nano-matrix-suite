#!/usr/bin/env python3
"""Generate reusable H--Ar def2 assets for accuracy-ladder protocols."""

from __future__ import annotations

from pathlib import Path

import basis_set_exchange as bse
from basis_set_exchange import writers


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "packages/matrix-link/src/matrix_link/data/basis"


def build_basis(name: str) -> dict:
    data = bse.get_basis(name, elements=list(range(1, 19)), fmt=None)
    data["name"] = name
    data["description"] = (
        f"Unmodified Karlsruhe {name} orbital basis for H-Ar; frozen "
        "accuracy-ladder artifact"
    )
    return data


def _molpro_with_auxiliary_sets(data: dict, name: str) -> str:
    orbital = writers.write_formatted_basis_str(data, "molpro").rstrip()
    if not orbital.endswith("}"):
        raise RuntimeError("unexpected Molpro basis writer output")
    return orbital[:-1] + f"""

! Fitting sets frozen for the density-based basis-set correction.
set,df
default={name}/mp2fit
set,jk
default={name}/jkfit
}}
"""


def main() -> None:
    tzvpp = build_basis("def2-TZVPP")
    svp = build_basis("def2-SVP")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "def2-TZVPP.orca").write_text(
        writers.write_formatted_basis_str(tzvpp, "orca").rstrip() + "\n"
    )
    (OUTPUT / "def2-TZVPP.molpro").write_text(
        _molpro_with_auxiliary_sets(tzvpp, "def2-TZVPP")
    )
    (OUTPUT / "def2-SVP.molpro").write_text(
        _molpro_with_auxiliary_sets(svp, "def2-SVP")
    )
    print(f"wrote reusable def2-TZVPP and def2-SVP H-Ar assets to {OUTPUT}")


if __name__ == "__main__":
    main()
