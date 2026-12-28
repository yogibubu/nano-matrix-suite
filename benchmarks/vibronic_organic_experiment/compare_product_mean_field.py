"""Ablate explicit correlation in a saved two-coordinate DVR eigensystem."""
import argparse
import json
from pathlib import Path
import socket
import numpy as np
from matrix_dvr.product_mean_field import solve_product_mean_field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--basis-counts', nargs=2, type=int, required=True)
    parser.add_argument('--expected-host', required=True)
    args = parser.parse_args()
    if socket.getfqdn() != args.expected_host:
        raise RuntimeError('Compute host identity mismatch')
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        raise ValueError('A new output is required; preserve the coupled checkpoint')
    with np.load(args.input, allow_pickle=False) as checkpoint:
        saved = {key: checkpoint[key] for key in checkpoint.files}
    energies = saved['energies_cm']
    vectors = saved['sine_coefficients']
    size = int(np.prod(args.basis_counts))
    if energies.shape != (size,) or vectors.shape != (size, size):
        raise ValueError('The complete tensor-product eigensystem is required')
    orthogonality = float(np.max(abs(vectors.conj().T @ vectors - np.eye(size))))
    if orthogonality > 1e-8:
        raise ValueError('Saved eigensystem is not orthonormal')
    hamiltonian = (vectors * energies) @ vectors.conj().T
    left, singular, right = np.linalg.svd(vectors[:, 0].reshape(args.basis_counts))
    solutions = [solve_product_mean_field(hamiltonian, args.basis_counts,
                 initial_modals=(left[:, i], right[i])) for i in range(min(2, len(singular)))]
    best = min(solutions, key=lambda solution: solution.energy)
    levels, modes = best.product_spectrum()
    saved.update(energies_cm=levels, sine_coefficients=modes,
                 representation=np.array('frozen-product-mean-field'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **saved)
    report = dict(host=socket.getfqdn(), input=str(args.input), output=str(args.output),
                  basis_counts=args.basis_counts, new_electronic_jobs=0,
                  full_ground_energy_cm=float(energies[0]),
                  product_ground_energy_cm=best.energy,
                  correlation_energy_cm=float(energies[0]-best.energy),
                  stationary_residual_cm=best.stationary_residual,
                  iterations=best.iterations, independent_starts=len(solutions),
                  orthogonality_error=orthogonality,
                  scope='Two self-consistent 1D anharmonic rotors with frozen modal excitations; explicit inter-rotor correlation removed. Both coordinates, the original Hamiltonian and all optical bath terms are retained. This is not a one-rotor harmonic replacement.')
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
