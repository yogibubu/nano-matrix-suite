#!/usr/bin/env python3
"""Build the frozen mixed DZ-F12/may-TZ orbital basis used by L2F12 models."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import basis_set_exchange as bse


ROOT = Path(__file__).resolve().parents[2]
BASIS_DIR = ROOT / "packages/matrix-link/src/matrix_link/data/basis"
MAY_SOURCE = BASIS_DIR / "may-cc-pVTZ.json"
JSON_TARGET = BASIS_DIR / "cc-pVDZ-F12_may-cc-pVTZ.json"
MOLPRO_TARGET = BASIS_DIR / "cc-pVDZ-F12_may-cc-pVTZ.molpro"


def main() -> None:
    may = json.loads(MAY_SOURCE.read_text(encoding="utf-8"))
    dzf12 = bse.get_basis("cc-pVDZ-F12", elements=list(range(3, 11)))
    mixed = deepcopy(may)
    mixed["name"] = "cc-pVDZ-F12_may-cc-pVTZ"
    mixed["description"] = (
        "cc-pVTZ on H/He, cc-pVDZ-F12 on Li-Ne, and may-cc-pV(T+d)Z "
        "on Na-Ar"
    )
    mixed["elements"].update(dzf12["elements"])
    JSON_TARGET.write_text(
        json.dumps(mixed, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    molpro = bse.write_formatted_basis_str(mixed, "molpro", header="")
    closing = molpro.rfind("}")
    if closing < 0:
        raise RuntimeError("Molpro formatter produced no closing basis delimiter")
    auxiliary = """

! Common enlarged fitting/CABS sets for the mixed orbital basis.
set,df
default=avtz/mp2fit
set,jk
default=vtz/jkfit
set,ri
default=avtz/optri
set,pnori,context=jkfit
default=avtz
"""
    MOLPRO_TARGET.write_text(
        molpro[:closing] + auxiliary + molpro[closing:], encoding="utf-8"
    )


if __name__ == "__main__":
    main()
