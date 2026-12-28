"""Diagnose the local N-H perturbative partition without promoting a state."""
import argparse
import json
from pathlib import Path

import numpy as np

from full_metric_benchmark_common import require_compute_host
from matrix_pdvci.vp2td_input import load_reference
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def quadratic_audit(root):
    """Solve the clamped two-stretch GF problem with both quadratic couplings."""
    sel = np.ix_([3, 4], [3, 4])
    with np.load(root / 'harmonic_baseline/mixed_gf.npz') as original, np.load(
        root / 'shared_gradient_local_LAM_start/starting_field_matched_reference.npz'
    ) as matched:
        force = np.diag(original['f2'][sel].diagonal())
        metric = original['g0'][sel]
        force[0, 1] = force[1, 0] = matched['f2_mixed'][3, 4]
    values, vectors = np.linalg.eigh(metric)
    metric_half = (vectors * np.sqrt(values)) @ vectors.T
    values, vectors = np.linalg.eigh(metric_half @ force @ metric_half)
    wavenumbers_per_hartree = 219474.6313705
    return dict(
        normal_frequencies_cm=(np.sqrt(values) * HESSIAN_EIGENVALUE_TO_CM).tolist(),
        bond_displacements=(metric_half @ vectors).tolist(),
        potential_coupling_cm=float(.5 * force[0, 1] * wavenumbers_per_hartree),
        kinetic_coupling_cm=float(.5 * metric[0, 1] * HESSIAN_EIGENVALUE_TO_CM**2 /
                                  wavenumbers_per_hartree),
    )


def main(source, output):
    host = require_compute_host()
    names = ('mu0', 'mu1', 'mu2')
    reference, _ = load_reference(source, properties=names)
    size = reference.state_dimension
    vacuum = (0,) * size
    # Zero-based SAM coordinates 3 and 4 are bond distances N(3)-H(5,6).
    states = (vacuum, *(tuple(int(j == i) for j in range(size)) for i in (4, 5)))
    matrices = lambda operator: np.array([p.matrix(states).toarray().real for p in operator.components])
    bare = matrices(reference.bare)
    saved = matrices(reference.transformed)
    s1 = reference.generator_first.matrix(states).toarray().real
    s2 = reference.generator_second.matrix(states).toarray().real
    zero = bare[0] - bare[0, 0, 0] * np.eye(len(states))
    gap = zero[2, 2] - zero[1, 1]
    interaction = bare[1, 1, 2]
    shift = interaction**2 / gap
    pair = zero[1:, 1:].copy()
    pair[0, 1] = pair[1, 0] = interaction
    # Exact two-level result for this quadratic contact only.
    exact = np.linalg.eigvalsh(pair)
    diagonal = np.diagonal(saved.sum(axis=0))
    bare_dipoles = np.array([matrices(reference.bare_properties[name])[:, 0, 1:] for name in names])
    saved_dipoles = np.array([matrices(reference.properties[name])[:, 0, 1:] for name in names])
    report = dict(host=host, source=str(source), products=states,
                  local_harmonic_origins_cm=np.diag(zero)[1:].tolist(), gap_cm=float(gap),
                  bare_first_order_coupling_cm=float(interaction),
                  first_order_contact=float(s1[1, 2]), second_order_contact=float(s2[1, 2]),
                  reference_first_order_coupling_cm=float(saved[1, 1, 2]),
                  isolated_second_order_pair_shifts_cm=[float(-shift), float(shift)],
                  isolated_quadratic_pair_exact_origins_cm=exact.tolist(),
                  isolated_quadratic_pair_exact_gap_cm=float(exact[1]-exact[0]),
                  perturbative_diagonal_origins_cm=(diagonal[1:]-diagonal[0]).tolist(),
                  bare_dipole_norm_by_order_au=np.linalg.norm(bare_dipoles, axis=0).tolist(),
                  saved_dipole_norm_by_order_au=np.linalg.norm(saved_dipoles, axis=0).tolist(),
                  bare_hamiltonian_grades_cm=bare.tolist(), saved_hamiltonian_grades_cm=saved.tolist())
    report['quadratic_gf'] = quadratic_audit(source.parents[2])
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if 'grades' not in k}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    main(args.source, args.output)
