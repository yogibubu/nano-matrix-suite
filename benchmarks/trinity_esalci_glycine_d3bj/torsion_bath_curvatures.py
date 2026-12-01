"""Acquire Cartesian Hessians on the relaxed torsion path on ORACLE only."""

from __future__ import annotations

import argparse
import json
import socket

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric

from benchmarks.trinity_esalci_formic_d3bj.compare import ElectronicPoints
from benchmarks.trinity_esalci_glycine_d3bj.compare import ATOMS, ROOT


def acquire(*, stride: int = 4) -> None:
    if "oracle" not in socket.gethostname().lower():
        raise RuntimeError("torsion-path Cartesian Hessians must be acquired on ORACLE")
    if stride not in (1, 2, 4, 8):
        raise ValueError("stride must divide the 64-point half-grid")
    reference = read_gaussian_fchk(ROOT / "reference/reference.fchk")
    xyz0 = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    output = ROOT / "torsion_bath_curvatures"
    output.mkdir(exist_ok=True)
    points = ElectronicPoints(output, xyz0, ATOMS)
    for index in range(0, 33, stride):
        target = output / f"point_{index:02d}.npz"
        if target.exists():
            print(f"curvature {index}/64 cached", flush=True)
            continue
        if index == 0:
            record = {
                "hessian": lower_to_symmetric(reference.cartesian_hessian_lower),
                "gradient": np.asarray(reference.cartesian_gradient_hartree_per_bohr),
                "dipole_jacobian": np.asarray(
                    reference.dipole_derivatives_au_per_bohr).reshape(30, 3).T,
            }
            xyz = xyz0
        else:
            name = (f"point_{index // 2:02d}.json" if index % 2 == 0
                    else f"point_{index:02d}_n64.json")
            saved = json.loads((ROOT / "torsion_relaxed" / name).read_text())
            xyz = np.asarray(saved["xyz_bohr"])
            record = points.point(xyz * BOHR_TO_ANGSTROM)
        with target.open("wb") as handle:
            np.savez_compressed(handle, index=index, xyz_bohr=xyz, **record)
        print(f"curvature {index}/64 complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=4)
    acquire(stride=parser.parse_args().stride)
