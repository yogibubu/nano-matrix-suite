"""Check state-resolved thermal trace reuse on an archived naphthalene VCI model."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz

from matrix_trinity.hdc_hamiltonian import sam_thermal_populations
from matrix_trinity.vibronic_product_trace import (
    active_dipole_traces,
    prepare_active_dipole_state_traces,
    reweight_active_dipole_state_traces,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with np.load(args.archive / "results/naphthalene_shell2_reference.npz") as data:
        energies = data["energies"].copy()
        states = data["vectors"].copy()
    energies -= energies[0]
    dipoles = np.stack([
        states.conj().T @ (load_npz(args.archive / f"matrices/naphthalene_shell2_p{axis}.npz") @ states)
        for axis in range(3)
    ])
    temperatures = [0, 297, 423, 573, 773]
    times = np.linspace(0., 1024., 4097)
    weights = np.stack([
        np.eye(len(energies))[0] if not temperature else
        sam_thermal_populations(SimpleNamespace(energies_cm=energies), temperature)
        for temperature in temperatures
    ])
    # IR is the positive sum of squared dipole components. There is no
    # overlap operator or mixed insertion for this single-surface observable.
    inputs = (energies, energies, np.zeros(dipoles.shape[1:]), abs(dipoles))
    timings = []
    for _ in range(9):
        start = perf_counter()
        bank = prepare_active_dipole_state_traces(*inputs, times)
        prepared = perf_counter()
        combined = reweight_active_dipole_state_traces(bank, weights)
        reweighted = perf_counter()
        independent = np.stack([active_dipole_traces(*inputs, p, times)[0] for p in weights])
        timings.append([prepared-start, reweighted-prepared, perf_counter()-reweighted])
    np.testing.assert_allclose(combined, independent, rtol=2e-10, atol=2e-12)
    print(json.dumps(dict(
        model="Archived S0 VCI dipole traces in a finite eigenbasis",
        temperatures_K=temperatures, vci_states=len(energies), product_basis=len(states),
        last_state_energies_cm=energies.tolist(),
        last_state_populations=weights[:, -1].tolist(),
        maximum_trace_error=float(np.max(abs(combined-independent))),
        bank_preparation_reweighting_independent_seconds=np.median(timings, axis=0).tolist(),
        external_uv_validation=False,
    ), indent=2))


if __name__ == "__main__":
    main()
