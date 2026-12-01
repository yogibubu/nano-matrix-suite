#!/usr/bin/env python3
"""Generate reusable may-cc-pVTZ assets for LINK's external backends.

Contract used by PCS2/PPCS2:

* H and He are exactly cc-pVTZ (no diffuse s/p functions);
* Li--Ne start from aug-cc-pVTZ and Na--Ar from aug-cc-pV(T+d)Z;
* the outermost diffuse d/f shells are removed while the additional tight d
  function on third-period atoms is retained;
* higher and lower angular momenta are unchanged.

Basis Set Exchange is a generation-time dependency only.  Runtime jobs use
the generated JSON, ORCA, Molpro, and MRCC/GENBAS files committed with LINK.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import basis_set_exchange as bse
from basis_set_exchange import writers


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "packages/matrix-link/src/matrix_link/data/basis"
def _augmented_tz_with_third_period_tight_d() -> dict:
    """Return H--Ar aug-TZ data with cc-pV(T+d)Z ancestry on Na--Ar."""

    hydrogen = bse.get_basis("cc-pVTZ", elements=[1, 2], fmt=None)
    second_period = bse.get_basis(
        "aug-cc-pVTZ", elements=list(range(3, 11)), fmt=None
    )
    third_period = bse.get_basis(
        "aug-cc-pV(T+d)Z", elements=list(range(11, 19)), fmt=None
    )
    result = copy.deepcopy(second_period)
    result["elements"] = {}
    for source in (hydrogen, second_period, third_period):
        for atomic_number, element in source["elements"].items():
            result["elements"][atomic_number] = copy.deepcopy(element)
    return result


def build_basis() -> dict:
    result = _augmented_tz_with_third_period_tight_d()
    result["name"] = "may-cc-pVTZ"
    result["description"] = (
        "PCS2 may-cc-pVTZ: cc-pVTZ on H/He; aug-cc-pVTZ on Li-Ne and "
        "aug-cc-pV(T+d)Z on Na-Ar, without the outermost diffuse d/f shells"
    )

    for atomic_number in range(3, 19):
        shells = result["elements"][str(atomic_number)]["electron_shells"]
        for angular_momentum in (2, 3):
            candidates = [
                index
                for index, shell in enumerate(shells)
                if shell["angular_momentum"] == [angular_momentum]
            ]
            if not candidates:
                continue
            index = candidates[-1]
            shell = shells[index]
            if not (
                len(shell["exponents"]) == 1
                and len(shell["coefficients"]) == 1
                and len(shell["coefficients"][0]) == 1
            ):
                raise RuntimeError(
                    f"Z={atomic_number} l={angular_momentum}: diffuse shell is not singleton"
                )
            del shells[index]
    return result


def build_jun_basis() -> dict:
    """Return jun-cc-pVTZ: no H/He augmentation, no diffuse heavy-atom f shell."""

    result = _augmented_tz_with_third_period_tight_d()
    result["name"] = "jun-cc-pVTZ"
    result["description"] = (
        "PPCS2 jun-cc-pVTZ: cc-pVTZ on H/He; aug-cc-pVTZ on Li-Ne and "
        "aug-cc-pV(T+d)Z on Na-Ar, without the outermost diffuse f shell"
    )
    for atomic_number in range(3, 19):
        shells = result["elements"][str(atomic_number)]["electron_shells"]
        candidates = [
            index for index, shell in enumerate(shells) if shell["angular_momentum"] == [3]
        ]
        if not candidates:
            continue
        index = candidates[-1]
        shell = shells[index]
        if not (
            len(shell["exponents"]) == 1
            and len(shell["coefficients"]) == 1
            and len(shell["coefficients"][0]) == 1
        ):
            raise RuntimeError(
                f"Z={atomic_number} l=3: diffuse shell is not singleton"
            )
        del shells[index]
    return result


def build_jun_qz_basis() -> dict:
    """Return the frozen H--Ar jun-cc-pV(Q+d)Z orbital basis."""

    result = bse.get_basis(
        "jun-cc-pV(Q+d)Z",
        elements=list(range(1, 19)),
        fmt=None,
    )
    result["name"] = "jun-cc-pVQZ"
    result["description"] = (
        "jun-cc-pVQZ: jun-cc-pVQZ on H-Ar with cc-pV(Q+d)Z ancestry "
        "on Na-Ar"
    )
    return result


def _molpro_with_auxiliary_sets(data: dict) -> str:
    orbital = writers.write_formatted_basis_str(data, "molpro").rstrip()
    if not orbital.endswith("}"):
        raise RuntimeError("unexpected Molpro basis writer output")
    return orbital[:-1] + """

! Reusable fitting/CABS sets for the custom may orbital basis.
set,df
default=avtz/mp2fit
set,jk
default=vtz/jkfit
set,ri
default=avtz/optri
set,pnori,context=jkfit
default=avtz
}
"""


def main() -> None:
    data = build_basis()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "may-cc-pVTZ.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n"
    )
    (OUTPUT / "may-cc-pVTZ.orca").write_text(
        writers.write_formatted_basis_str(data, "orca").rstrip() + "\n"
    )
    (OUTPUT / "may-cc-pVTZ.molpro").write_text(_molpro_with_auxiliary_sets(data))
    (OUTPUT / "may-cc-pVTZ.GENBAS").write_text(
        writers.write_formatted_basis_str(data, "cfour").rstrip() + "\n"
    )
    jun = build_jun_basis()
    (OUTPUT / "jun-cc-pVTZ.json").write_text(
        json.dumps(jun, indent=2, sort_keys=True) + "\n"
    )
    (OUTPUT / "jun-cc-pVTZ.GENBAS").write_text(
        writers.write_formatted_basis_str(jun, "cfour").rstrip() + "\n"
    )
    (OUTPUT / "jun-cc-pVTZ.g94").write_text(
        writers.write_formatted_basis_str(jun, "gaussian94").rstrip() + "\n"
    )
    jun_qz = build_jun_qz_basis()
    (OUTPUT / "jun-cc-pVQZ.json").write_text(
        json.dumps(jun_qz, indent=2, sort_keys=True) + "\n"
    )
    (OUTPUT / "jun-cc-pVQZ.g94").write_text(
        writers.write_formatted_basis_str(jun_qz, "gaussian94").rstrip() + "\n"
    )
    def2_qzvpp = bse.get_basis(
        "def2-QZVPP",
        elements=list(range(1, 19)),
        fmt=None,
    )
    (OUTPUT / "def2-QZVPP.orca").write_text(
        writers.write_formatted_basis_str(def2_qzvpp, "orca").rstrip() + "\n"
    )
    combined_cfour = OUTPUT / "junchs-cfour.GENBAS"
    combined_text = combined_cfour.read_text(encoding="utf-8")
    qz_marker = "H:jun-cc-pVQZ"
    qz_start = combined_text.find(qz_marker)
    if qz_start < 0:
        raise RuntimeError("junchs-cfour.GENBAS lacks its jun-cc-pVQZ section")
    combined_cfour.write_text(
        writers.write_formatted_basis_str(jun, "cfour").rstrip()
        + "\n\n"
        + combined_text[qz_start:],
        encoding="utf-8",
    )
    print(f"wrote reusable may/jun H-Ar basis assets to {OUTPUT}")


if __name__ == "__main__":
    main()
