"""Evaluate the frozen CCSD(T)/aVTZ PhysNet PES on a SMITH path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_smith import CurvilinearTunnelingPath


EV_PER_HARTREE = 27.211386245988
CM_PER_HARTREE = 219474.6313705


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--physnet-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import tensorflow.compat.v1 as tensorflow_v1

    tensorflow_v1.disable_v2_behavior()
    sys.modules["tensorflow"] = tensorflow_v1
    sys.path.insert(0, str(args.physnet_source.resolve()))
    from ase import Atoms
    from NNCalculator.NNCalculator import NNCalculator

    payload = json.loads(args.path.read_text(encoding="utf-8"))
    path = CurvilinearTunnelingPath.from_dict(payload["path"])
    fchk = read_gaussian_fchk(args.reference)
    symbols = tuple(
        {1: "H", 6: "C", 8: "O"}[int(number)] for number in fchk.atomic_numbers
    )
    geometries = np.asarray(path.geometries_angstrom, dtype=float)
    atoms = Atoms(symbols=symbols, positions=geometries[0])
    calculator = NNCalculator(
        checkpoint=str(args.physnet_source / "tl_models" / "tl_866_fad_ccsdt"),
        atoms=atoms,
        charge=0,
        F=128,
        K=64,
        num_blocks=5,
        num_residual_atomic=2,
        num_residual_interaction=3,
        num_residual_output=1,
        sr_cut=10.0,
        use_electrostatic=True,
        use_dispersion=True,
        s6=1.0000,
        s8=2.3550,
        a1=0.5238,
        a2=3.5016,
    )
    raw_eV = []
    for index, geometry in enumerate(geometries):
        atoms.set_positions(geometry)
        energy = float(np.asarray(calculator.get_potential_energy(atoms)).reshape(-1)[0])
        raw_eV.append(energy)
        print(index, path.coordinates[index], energy, flush=True)
    raw = np.asarray(raw_eV, dtype=float) / EV_PER_HARTREE
    symmetric = raw.copy()
    for left in range(path.center_index):
        right = len(raw) - 1 - left
        symmetric[left] = symmetric[right] = 0.5 * (raw[left] + raw[right])
    b3lyp = np.asarray(path.energies_hartree, dtype=float)
    correction = (symmetric - np.min(symmetric)) - (b3lyp - np.min(b3lyp))
    result = {
        "schema": "matrix.lock.formic_acid_dimer_physnet_path.v1",
        "source_commit": "9336fdf6a236caaccb13ddbef25b809d74c6543c",
        "electronic_model": "transfer-learned PhysNet CCSD(T)/aug-cc-pVTZ",
        "coordinates_sqrt_amu_angstrom": list(path.coordinates),
        "raw_energies_hartree": raw.tolist(),
        "symmetrized_energies_hartree": symmetric.tolist(),
        "maximum_symmetry_error_cm-1": float(np.max(np.abs(raw - raw[::-1])) * CM_PER_HARTREE),
        "b3lyp_barrier_cm-1": float(
            (b3lyp[path.center_index] - np.min(b3lyp)) * CM_PER_HARTREE
        ),
        "physnet_barrier_cm-1": float(
            (symmetric[path.center_index] - np.min(symmetric)) * CM_PER_HARTREE
        ),
        "correction_relative_to_minimum_cm-1": (correction * CM_PER_HARTREE).tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
