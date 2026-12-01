"""Adiabatic transverse zero-point correction on the symmetric Qim path.

This is a controlled 1D reference for the later explicit transverse-mode
Hamiltonian. It does not include derivative couplings of bath eigenfunctions.
"""

from __future__ import annotations

import json

import numpy as np

from symmetric_qim_dvr import HERE, RESULTS, acquired_points, solve


def main() -> None:
    q, electronic = acquired_points()
    data = []
    for value in q:
        path = HERE / f"Q{value:.5f}" / "transverse_projected.json"
        if not path.exists():
            raise FileNotFoundError(f"missing projected Hessian at Qim={value:.2f}")
        data.append(json.loads(path.read_text()))
    bath_zpe = np.asarray([row["full_bath_harmonic_zpe_cm"] for row in data])
    combined = electronic + bath_zpe - bath_zpe.min()
    cases = {}
    for name, potential in (("electronic", electronic), ("adiabatic_full_bath", combined)):
        cases[name] = [solve(q, potential, bound, points)
                       for bound in (1.0, 1.1, 1.2)
                       for points in (600, 1200)]
    output = {
        "status": "adiabatic 1D transverse-ZPE diagnostic; explicit 2D/3D modes and derivative couplings pending",
        "q_im_sqrt_amu_angstrom": q.tolist(),
        "electronic_potential_cm": electronic.tolist(),
        "full_transverse_harmonic_zpe_cm": bath_zpe.tolist(),
        "combined_potential_cm": combined.tolist(),
        "cases": cases,
    }
    (RESULTS / "transverse_adiabatic_dvr.json").write_text(json.dumps(output, indent=2) + "\n")
    for name, rows in cases.items():
        print(name, rows[-1]["splitting_cm"],
              "boundary_change", abs(rows[-1]["splitting_cm"] - rows[-3]["splitting_cm"]),
              "grid_change", abs(rows[-1]["splitting_cm"] - rows[-2]["splitting_cm"]))


if __name__ == "__main__":
    main()
