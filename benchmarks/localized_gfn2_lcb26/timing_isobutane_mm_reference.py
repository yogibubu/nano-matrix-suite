"""Compare current full-GFN2 correction cost with a UFF MM force evaluation."""

from __future__ import annotations

import json
from statistics import median
from time import perf_counter

import numpy as np
from matrix_switch.rdkit_fallback import rdkit_reference_modules

from matrix_fragment_ndo.intrabond_v3 import (
    IntrabondChannelV3,
    IntrabondGeminalModelV3,
    evaluate_intrabond_correction_v3,
)
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR

from audit_targets import ROOT


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
FIT = ROOT / "docs/reports/localized_gfn2_lcb26_geminal_fit_v3_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_isobutane_mm_timing_20261003.json"
GFN2_REPEATS = 40
LOCAL_REPEATS = 1000
MM_REPEATS = 1000


def _uff_force_field(raw: dict):
    Chem, AllChem, _ = rdkit_reference_modules()
    molecule = Chem.RWMol()
    for symbol in raw["symbols"]:
        molecule.AddAtom(Chem.Atom(symbol))
    for bond in raw["bonds"]:
        left, right = bond["atoms_zero_based"]
        molecule.AddBond(left, right, Chem.BondType.SINGLE)
    molecule = molecule.GetMol()
    Chem.SanitizeMol(molecule)
    coordinates = np.asarray(raw["coordinates_angstrom"])
    conformer = Chem.Conformer(len(coordinates))
    for index, point in enumerate(coordinates):
        conformer.SetAtomPosition(index, point)
    molecule.AddConformer(conformer)
    if not AllChem.UFFHasAllMoleculeParams(molecule):
        raise RuntimeError("UFF lacks isobutane parameters")
    return AllChem.UFFGetMoleculeForceField(molecule)


def main() -> None:
    data = json.loads(DATA.read_text())
    raw = next(case for case in data["cases"] if case["id"] == "LCB26:harmonic:isobutane")
    fit = json.loads(FIT.read_text())
    model = IntrabondGeminalModelV3.from_fit_report(fit)
    reference = np.asarray(raw["coordinates_angstrom"])
    channels = tuple(
        IntrabondChannelV3(
            *bond["atoms_zero_based"], bond["class"],
            bond["pauling_order"], bond["distance_bohr"],
            bond["bonding_coefficient_weight_difference"],
        )
        for bond in raw["bonds"]
    )
    gfn2_only = GFN2Calculator(
        raw["symbols"], charge=0, multiplicity=1,
        temperature_kelvin=0.0, density_solver="diagonalization",
    )
    gfn2_with_local = GFN2Calculator(
        raw["symbols"], charge=0, multiplicity=1,
        temperature_kelvin=0.0, density_solver="diagonalization",
    )
    uff = _uff_force_field(raw)
    displacement = np.arange(reference.size).reshape(reference.shape)
    coordinates = [
        reference + 0.001 * np.sin(displacement + index)
        for index in range(max(GFN2_REPEATS, LOCAL_REPEATS, MM_REPEATS) + 2)
    ]
    for point in coordinates[:2]:
        only = gfn2_only.evaluate(
            point, compute_bond_orders=False, collect_telemetry=False
        )
        combined = gfn2_with_local.evaluate(
            point, compute_bond_orders=False, collect_telemetry=False
        )
        if not only.converged or not combined.converged:
            raise RuntimeError("GFN2 warmup failed")
        evaluate_intrabond_correction_v3(point * ANGSTROM_TO_BOHR, channels, model)
        uff.CalcEnergy(tuple(point.ravel()))
        uff.CalcGrad(tuple(point.ravel()))
    timings = {"gfn2": [], "gfn2_plus_local": [], "local_only": [], "uff": []}
    for point in coordinates[2:GFN2_REPEATS + 2]:
        start = perf_counter()
        result = gfn2_only.evaluate(
            point, compute_bond_orders=False, collect_telemetry=False
        )
        timings["gfn2"].append(perf_counter() - start)
        if not result.converged:
            raise RuntimeError("GFN2 timing geometry failed to converge")
    for point in coordinates[2:GFN2_REPEATS + 2]:
        start = perf_counter()
        result = gfn2_with_local.evaluate(
            point, compute_bond_orders=False, collect_telemetry=False
        )
        local = evaluate_intrabond_correction_v3(
            point * ANGSTROM_TO_BOHR, channels, model
        )
        if not result.converged:
            raise RuntimeError("GFN2 plus local timing geometry failed to converge")
        _ = result.energy_hartree + local.energy_hartree
        _ = result.gradient_hartree_per_bohr + local.gradient_hartree_per_bohr
        timings["gfn2_plus_local"].append(perf_counter() - start)
    for point in coordinates[2:LOCAL_REPEATS + 2]:
        start = perf_counter()
        evaluate_intrabond_correction_v3(point * ANGSTROM_TO_BOHR, channels, model)
        timings["local_only"].append(perf_counter() - start)
    for point in coordinates[2:MM_REPEATS + 2]:
        position = tuple(point.ravel())
        start = perf_counter()
        uff.CalcEnergy(position)
        uff.CalcGrad(position)
        timings["uff"].append(perf_counter() - start)
    summary = {key: float(median(values)) for key, values in timings.items()}
    report = {
        "schema": "matrix.localized_gfn2_lcb26_isobutane_mm_timing.v1",
        "molecule": raw["id"],
        "atom_count": len(reference),
        "source": raw["source"],
        "fit": str(FIT.relative_to(ROOT)),
        "timing_protocol": "same saved LCB26 geometry with deterministic 0.001 angstrom displacements; warmed GFN2 and UFF objects; serial energy+gradient calls",
        "repeats": {
            "gfn2": GFN2_REPEATS,
            "gfn2_plus_local": GFN2_REPEATS,
            "local_only": LOCAL_REPEATS,
            "uff": MM_REPEATS,
        },
        "median_seconds": summary,
        "gfn2_plus_local_over_uff": summary["gfn2_plus_local"] / summary["uff"],
        "local_only_over_uff": summary["local_only"] / summary["uff"],
        "limitations": [
            "UFF is a speed reference, not an accuracy reference.",
            "Local-only timing excludes the GFN2 baseline and is not a complete energy model.",
            "Python call overhead contributes to the small-molecule timings.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
