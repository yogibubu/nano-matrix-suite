"""Add a symmetry-preserving, separately recorded barrier-height calibration.

Only the electronic barrier height is constrained by the literature value.
The shape away from the minimum and saddle remains a model choice, so the
uncorrected energies are retained and both published values are reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_gaussian.fchk import BOHR_TO_ANGSTROM, read_gaussian_fchk


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
HARTREE_TO_KJ_MOL = 2625.49962
PCS3_PCS2_BARRIER_KJ_MOL = 16.5
FOCAL_POINT_BARRIER_KJ_MOL = 16.7


def correction(q_angstrom: float, q_min_angstrom: float, height_kj_mol: float) -> float:
    """Even C3 compact bump: target saddle shift and zero at either minimum."""
    scaled = abs(q_angstrom) / q_min_angstrom
    if scaled >= 1.0:
        return 0.0
    return float(height_kj_mol * np.cos(np.pi * scaled / 2.0) ** 4)


def main() -> None:
    minimum = read_gaussian_fchk(RESULTS / "minimum.fchk")
    saddle = read_gaussian_fchk(RESULTS / "transfer_ts.fchk")
    xyz = minimum.cartesian_coordinates_bohr * BOHR_TO_ANGSTROM
    q_min = abs((np.linalg.norm(xyz[6] - xyz[8]) - np.linalg.norm(xyz[6] - xyz[7])) / 2)
    raw_barrier = (saddle.total_energy_hartree - minimum.total_energy_hartree) * HARTREE_TO_KJ_MOL
    target_shift = PCS3_PCS2_BARRIER_KJ_MOL - raw_barrier
    surface = []
    for name in ("surface.json", "path_refinement_surface.json"):
        source = json.loads((RESULTS / name).read_text())
        for point in source["records"]:
            raw_relative = (point["energy_hartree"] - minimum.total_energy_hartree) * HARTREE_TO_KJ_MOL
            shift = correction(point["q_angstrom"], q_min, target_shift)
            surface.append({
                "label": point["label"],
                "s_angstrom": point["s_angstrom"],
                "q_angstrom": point["q_angstrom"],
                "raw_relative_energy_kj_mol": raw_relative,
                "barrier_height_correction_kj_mol": shift,
                "calibrated_relative_energy_kj_mol": raw_relative + shift,
            })
    output = {
        "reference": "Di Fiore et al., J. Phys. Chem. A 129 (2025) 9011-9018, Table 3; DOI 10.1021/acs.jpca.5c05292",
        "reference_quantity": "electronic intramolecular proton-transfer barrier, not ZPE-corrected",
        "reference_pcs3_pcs2_kj_mol": PCS3_PCS2_BARRIER_KJ_MOL,
        "reference_focal_point_kj_mol": FOCAL_POINT_BARRIER_KJ_MOL,
        "raw_b3lyp_d3bj_631plusgstar_kj_mol": raw_barrier,
        "saddle_correction_kj_mol": target_shift,
        "minimum_q_abs_angstrom": q_min,
        "correction_function": "delta*max(cos(pi*abs(q)/(2*qmin)),0)^4 for abs(q)<qmin; 0 otherwise",
        "scope": "barrier-height sensitivity model; not a high-level multidimensional PES",
        "points": surface,
    }
    (RESULTS / "barrier_calibration.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items() if key != "points"}, indent=2))
    print("surface points", len(surface))


if __name__ == "__main__":
    main()
