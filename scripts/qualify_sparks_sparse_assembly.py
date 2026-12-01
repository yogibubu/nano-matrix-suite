#!/usr/bin/env python3
"""Check direct sparse assembly, bound states and continuum dipoles on H2+."""
import argparse
import json
import socket
from pathlib import Path
from time import perf_counter

from _sparks_cli import add_sparks_source
add_sparks_source()

import numpy as np
from matrix_sparks.continuum import (
    assemble_radial, assemble_sparse_radial, SparseResolventBackend,
    SpectralRMatrixBackend, coulomb_boundary, solve_multicentre_bound_state,
    with_multicentre_dipole_sources,
)
import qualify_sparks_tiresia_assembly as fixture


def run():
    assembled = []
    for assembler in [assemble_radial, assemble_sparse_radial]:
        fixture.assemble_radial = assembler
        tick = perf_counter()
        initial = fixture.assemble([(l, 0) for l in [0, 2, 4, 6, 8]], 1, 120, 40)
        ground = solve_multicentre_bound_state(initial)
        finals = []
        for m in [0, 1]:
            final = fixture.assemble([(l, m) for l in [1, 3, 5, 7]], -1, 120, 40)
            finals.append(with_multicentre_dipole_sources(final, ground))
        assembled.append((ground, finals, perf_counter() - tick))
    ground_dense, dense, dense_time = assembled[0]
    ground_sparse, sparse, sparse_time = assembled[1]
    rows = []
    for m, (a, b) in enumerate(zip(dense, sparse)):
        phase = 1 if np.sum(a.sources * b.sources) >= 0 else -1
        reference = SpectralRMatrixBackend(a.hamiltonian, a.overlap, a.boundary, a.sources)
        candidate = SparseResolventBackend(b.hamiltonian, b.overlap, b.boundary, phase * b.sources)
        amplitude_error = scattering_error = 0.
        for energy in np.linspace(.02, 1.5, 16):
            waves = coulomb_boundary(energy, 25., [1, 3, 5, 7], 1)
            x, y = reference.evaluate(energy, waves), candidate.evaluate(energy, waves)
            amplitude_error = max(amplitude_error, float(np.linalg.norm(x.amplitudes-y.amplitudes)
                                                        /np.linalg.norm(x.amplitudes)))
            scattering_error = max(scattering_error, float(abs(x.scattering-y.scattering).max()))
        row = dict(m=m, dimension=b.hamiltonian.shape[0],
                   h_max_abs=float(abs(a.hamiltonian-b.hamiltonian.toarray()).max()),
                   s_max_abs=float(abs(a.overlap-b.overlap.toarray()).max()),
                   sources_relative_norm=float(np.linalg.norm(a.sources-phase*b.sources)/np.linalg.norm(a.sources)),
                   amplitudes_relative_norm_max=amplitude_error, scattering_max_abs=scattering_error,
                   h_nonzeros=b.hamiltonian.nnz)
        if amplitude_error > 2e-7 or scattering_error > 2e-7 or row['h_max_abs'] > 1e-10:
            raise ArithmeticError(f'Direct sparse assembly failed: {row}')
        rows.append(row)
    return dict(host=socket.getfqdn(), dense_seconds=dense_time, sparse_seconds=sparse_time,
                ground_energy_dense=ground_dense.energy, ground_energy_sparse=ground_sparse.energy,
                checks=rows, checks_passed=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    if not any(host in socket.getfqdn().lower() for host in ['oracle','mac.homenet']):
        raise SystemExit('Run numerical qualification on Oracle or MAC-STUDIO')
    result=run()
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
