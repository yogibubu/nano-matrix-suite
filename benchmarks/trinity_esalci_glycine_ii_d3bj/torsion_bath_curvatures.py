"""Acquire the transverse Hessians of the glycine-II relaxed torsion on ORACLE."""

from __future__ import annotations

import argparse
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric

from benchmarks.trinity_esalci_formic_d3bj.compare import ElectronicPoints
from benchmarks.trinity_esalci_glycine_d3bj.compare import ATOMS


ROOT = Path(__file__).resolve().parent


def _point_name(index: int, grid_size: int) -> str:
    if grid_size == 64 and index % 2:
        return f"point_{index:02d}_n64"
    return f"point_{index // 2 if grid_size == 64 else index:02d}"


def acquire(*, grid_size: int = 64, indices: tuple[int, ...] | None = None,
            workers: int = 8) -> None:
    if "oracle" not in socket.gethostname().lower():
        raise RuntimeError("torsion-path Hessians must be acquired on ORACLE")
    if grid_size not in (32, 64):
        raise ValueError("the glycine-II torsion supports 32 or 64 points")
    if indices is None:
        indices = tuple(range(grid_size))
    if workers < 1 or any(index < 0 or index >= grid_size for index in indices):
        raise ValueError("invalid scan indices or worker count")
    reference = read_gaussian_fchk(ROOT / "reference/reference.fchk")
    xyz0 = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    output = ROOT / "torsion_bath_curvatures"
    output.mkdir(exist_ok=True)
    def one(index: int) -> None:
        name = _point_name(index, grid_size)
        target = output / f"{name}.npz"
        if target.exists():
            return
        saved = json.loads((ROOT / "torsion_relaxed" / f"{name}.json").read_text())
        xyz = np.asarray(saved["xyz_bohr"])
        if index == 0:
            record = {
                "hessian": lower_to_symmetric(reference.cartesian_hessian_lower),
                "gradient": np.asarray(reference.cartesian_gradient_hartree_per_bohr),
            }
        else:
            folder = output / "work" / name
            folder.mkdir(parents=True, exist_ok=True)
            points = ElectronicPoints(folder, xyz0, ATOMS)
            record = points.point(xyz * BOHR_TO_ANGSTROM)
        with target.open("wb") as handle:
            np.savez_compressed(handle, xyz_bohr=xyz, **record)
        print(f"curvature {index}/{grid_size} complete", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tuple(pool.map(one, indices))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-size", type=int, choices=(32, 64), default=64)
    parser.add_argument("--indices", type=int, nargs="*")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    acquire(grid_size=args.grid_size,
            indices=None if args.indices is None else tuple(args.indices),
            workers=args.workers)
