"""Compare resident TRINITY DMRG and direct LOCK sector ground states.

No electronic acquisition. This finite two-coordinate benchmark deliberately
uses the identical dense weak Hamiltonian for both solvers, then converts it
with the resident tensor backend. It tests solver equivalence, not matrix-free
construction or a complete contracted rotational spectrum.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('surface', type=Path)
parser.add_argument('out', type=Path)
args = parser.parse_args()
if socket.getfqdn().lower() not in {'oracle.sns.it', 'mac-2.homenet.telecomitalia.it'}:
    raise SystemExit('Use a verified compute host')

import numpy as np
import quimb.tensor as qt
from matrix_numerics import diagonalize_hermitian
from matrix_rovib.lam_rotation import read_lam_rotation_surface
from matrix_rovib.lam_fourier_sine import _axes
from matrix_rovib.lam_fourier import _validate_translation_fields
from matrix_trinity.vibrational_dmrg import TensorTrainSettings, solve_vibrational_dmrg

args.out.mkdir(parents=True, exist_ok=True)
surface = read_lam_rotation_surface(args.surface)
_validate_translation_fields(surface, surface.potential_MHz)
meta = surface.metadata
axes = _axes(meta['bounds'], tuple(meta['basis_counts']),
             tuple(meta['quadrature_counts']), surface.periodic, surface.symmetry_orders)
if surface.dimension != 2 or surface.symmetry_orders != (3, 1):
    raise ValueError('This molecular replay requires methyl plus skeletal coordinates')
# Translation validation permits exact integration over a single methyl cell.
nq = surface.grid_shape[0] // 3
fields = {key: getattr(surface, key)[:nq].reshape((-1,) + getattr(surface, key).shape[2:])
          for key in ('potential_MHz', 'F_MHz')}
conversion = 29979.2458
report = dict(host=socket.getfqdn(), source_sha256=hashlib.sha256(args.surface.read_bytes()).hexdigest(),
              electronic_jobs=0, threads=16, basis_per_sector=[39,25],
              scope='three sector ground states; dense-to-MPO solver comparison', sectors=[])
for sector in range(3):
    cache = args.out / f'sector{sector}.npz'
    start = perf_counter()
    if cache.exists():
        data = np.load(cache)
        h, exact = data['h'], data['exact']
        assembly_seconds = float(data['assembly_seconds'])
        direct_seconds = float(data['direct_seconds'])
    else:
        ids = np.flatnonzero(axes[0]['sectors'] == sector)
        q = {key: axes[0][key][:nq, ids] * np.sqrt(3) for key in ('values','momentum')}
        x = axes[1]
        values = np.kron(q['values'], x['values'])
        momenta = (np.kron(q['momentum'], x['values']), np.kron(q['values'], x['momentum']))
        h = values.conj().T @ (fields['potential_MHz'][:,None] * values)
        for mu, left in enumerate(momenta):
            for nu, right in enumerate(momenta):
                h += left.conj().T @ (fields['F_MHz'][:,mu,nu,None] * right)
        h = (h + h.conj().T) / (2 * conversion)
        assembly_seconds = perf_counter() - start
        del values, momenta
        start = perf_counter()
        solved = diagonalize_hermitian(h)
        direct_seconds = perf_counter() - start
        exact = solved.eigenvalues
        np.savez(cache, h=h, exact=exact, assembly_seconds=assembly_seconds, direct_seconds=direct_seconds)
    direct_ground_repeat_seconds = []
    for repeat in range(3):
        start = perf_counter()
        ground = diagonalize_hermitian(h, subset_by_index=(0,0))
        direct_ground_repeat_seconds.append(perf_counter() - start)
    direct_ground_seconds = float(np.median(direct_ground_repeat_seconds))
    start = perf_counter()
    mpo = qt.MatrixProductOperator.from_dense(h, dims=[39,25], cutoff=1e-28)
    mpo_seconds = perf_counter() - start
    mpo_error = float(np.linalg.norm(mpo.to_dense() - h))
    initial = qt.MPS_rand_state(2, bond_dim=4, phys_dim=[39,25], dtype='complex128', seed=1234+sector)
    def evaluate(state):
        vector = state.to_dense().reshape(-1)
        vector /= np.linalg.norm(vector)
        image = h @ vector
        energy = float(np.vdot(vector,image).real)
        return dict(energy_cm=energy, residual_norm_cm=float(np.linalg.norm(image-energy*vector)),
                    allowed_domain_probability=1.)
    start = perf_counter()
    result = solve_vibrational_dmrg(mpo, initial,
        settings=TensorTrainSettings(bond_dimensions=(4,8,16,25), sweeps_per_rank=4,
          energy_tolerance_cm=3e-11, residual_tolerance_cm=1e-8,
          ground_local_tolerance=1e-12, truncation_cutoff=1e-28),
        state_evaluator=evaluate, checkpoint=args.out/f'sector{sector}.pkl')
    elapsed = perf_counter()-start
    row = dict(sector=sector, assembly_seconds=assembly_seconds, direct_seconds=direct_seconds, direct_ground_seconds=direct_ground_seconds,
               direct_ground_repeat_seconds=direct_ground_repeat_seconds,
               direct_ground_energy_cm=float(ground.eigenvalues[0]),
               mpo_seconds=mpo_seconds, dmrg_seconds=elapsed, mpo_error_cm=mpo_error,
               mpo_bond=mpo.max_bond(), direct_energy_cm=float(exact[0]),
               dmrg_energy_cm=result['history'][-1]['energy_cm'],
               error_Hz=(result['history'][-1]['energy_cm']-float(exact[0]))*conversion*1e6,
               converged=result['converged'], history=result['history'])
    report['sectors'].append(row)
    (args.out/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(row), flush=True)
report['direct_AE_gap_MHz'] = (report['sectors'][1]['direct_energy_cm']-report['sectors'][0]['direct_energy_cm'])*conversion
report['dmrg_AE_gap_MHz'] = (report['sectors'][1]['dmrg_energy_cm']-report['sectors'][0]['dmrg_energy_cm'])*conversion
report['AE_gap_error_Hz'] = (report['dmrg_AE_gap_MHz']-report['direct_AE_gap_MHz'])*1e6
(args.out/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
print('COMPLETE', report['AE_gap_error_Hz'], flush=True)
