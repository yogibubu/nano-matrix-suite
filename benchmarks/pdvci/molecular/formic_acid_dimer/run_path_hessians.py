"""Acquire restartable analytic Hessians on the accepted curvilinear branch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem.topology.elements import atomic_symbol
from matrix_gaussian.fchk import lower_to_symmetric, read_gaussian_fchk
from matrix_link import GaussianPointCalculator, QMScanBackend
from matrix_smith import CurvilinearTunnelingPath


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gdv", default="gdv")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    payload = json.loads(args.path.read_text(encoding="utf-8"))
    path = CurvilinearTunnelingPath.from_dict(payload["path"])
    reference = read_gaussian_fchk(args.reference)
    atoms = tuple(atomic_symbol(int(number)) for number in reference.atomic_numbers)
    backend = QMScanBackend(
        name="gdv",
        method="B3LYP",
        basis="def2TZVP",
        route="EmpiricalDispersion=GD3BJ",
        executable=args.gdv,
        processors=args.workers,
        memory_gb=64,
        timeout=1800,
        gaussian_accuracy_tier="final",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    calculator = GaussianPointCalculator(backend, atoms, args.output / "qm")
    indices = tuple(range(path.center_index, len(path.coordinates)))
    hessians = []
    gradients = []
    energies = []
    for index in indices:
        if index == path.center_index:
            data = reference
            source = "certified transition-state FCHK"
        else:
            data = calculator.evaluate_hessian_data(path.geometries_angstrom[index])
            source = "restartable GDV analytic frequency"
        hessians.append(lower_to_symmetric(data.cartesian_hessian_lower))
        gradients.append(data.cartesian_gradient_hartree_per_bohr)
        energies.append(data.total_energy_hartree)
        print(index, path.coordinates[index], source, flush=True)
    archive = args.output / "positive_branch_hessians.npz"
    np.savez_compressed(
        archive,
        indices=np.asarray(indices, dtype=int),
        coordinates=np.asarray([path.coordinates[index] for index in indices]),
        geometries_angstrom=np.asarray(path.geometries_angstrom)[list(indices)],
        hessians_hartree_per_bohr2=np.asarray(hessians),
        gradients_hartree_per_bohr=np.asarray(gradients),
        energies_hartree=np.asarray(energies, dtype=float),
    )
    summary = {
        "schema": "matrix.lock.formic_acid_dimer_path_hessians.v1",
        "archive": str(archive),
        "indices": list(indices),
        "coordinates_sqrt_amu_angstrom": [path.coordinates[index] for index in indices],
        "electronic_calls": calculator.electronic_calls,
        "cache_hits": calculator.cache_hits,
        "method": "B3LYP-D3(BJ)/def2-TZVP analytic Cartesian Hessian",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
