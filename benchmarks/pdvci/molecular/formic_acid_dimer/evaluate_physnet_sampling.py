"""Evaluate a frozen PhysNet model on a LOCK geometry sampling plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


EV_PER_HARTREE = 27.211386245988


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--physnet-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import tensorflow.compat.v1 as tensorflow_v1

    tensorflow_v1.disable_v2_behavior()
    sys.modules["tensorflow"] = tensorflow_v1
    sys.path.insert(0, str(args.physnet_source.resolve()))
    from ase import Atoms
    from NNCalculator.NNCalculator import NNCalculator

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    samples = plan["samples"]
    atoms = Atoms(
        symbols=plan["symbols"],
        positions=np.asarray(samples[0]["geometry_angstrom"], dtype=float),
    )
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
    energies = []
    for index, sample in enumerate(samples):
        atoms.set_positions(np.asarray(sample["geometry_angstrom"], dtype=float))
        energy_ev = float(
            np.asarray(calculator.get_potential_energy(atoms)).reshape(-1)[0]
        )
        energies.append(energy_ev / EV_PER_HARTREE)
        print(index + 1, len(samples), energies[-1], flush=True)
    result = {
        "schema": "matrix.lock.reduced_anharmonic_energies.v1",
        "sampling_schema": plan["schema"],
        "electronic_model": "transfer-learned PhysNet CCSD(T)/aug-cc-pVTZ",
        "source_commit": "9336fdf6a236caaccb13ddbef25b809d74c6543c",
        "energies_hartree": energies,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
