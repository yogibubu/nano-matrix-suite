"""Acquire the ESALC-C electronic stencil concurrently on ORACLE."""

from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_trinity.curvilinear_vpt2 import acquire_sonic_vpt2_from_cartesian_evaluator
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes

from benchmarks.trinity_esalci_formic_d3bj.compare import ElectronicPoints, align_eckart
from benchmarks.trinity_esalci_glycine_d3bj.compare import ATOMS, MASSES, STEP


ROOT = Path(__file__).resolve().parent


def run() -> None:
    reference = read_gaussian_fchk(ROOT / "reference/reference.fchk")
    xyz_bohr = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    points = ElectronicPoints(ROOT, xyz_bohr, ATOMS)
    initial = points.point(xyz_bohr * BOHR_TO_ANGSTROM)
    points.gradient0 = np.asarray(initial["gradient"]).copy()
    _, modes = _eckart_projected_cartesian_modes(
        np.asarray(initial["hessian"]), xyz_bohr, MASSES, 3,
    )
    center = np.average(xyz_bohr, axis=0, weights=MASSES)

    def geometry(s: np.ndarray) -> np.ndarray:
        moved = xyz_bohr + (modes @ np.asarray(s)).reshape(-1, 3)
        return align_eckart(moved, xyz_bohr, MASSES) + center

    acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=geometry, masses_amu=MASSES,
        evaluator=points.evaluate, coordinate_count=24,
        step_dimensionless=STEP, geometry_derivative_step_s=1e-4,
        complete_quartic=False, fermi_only=True,
        single_mode_only=True, return_field=True,
    )
    print(f"ESALC-C points: {points.new} new, {points.reused} reused", flush=True)


if __name__ == "__main__":
    run()
