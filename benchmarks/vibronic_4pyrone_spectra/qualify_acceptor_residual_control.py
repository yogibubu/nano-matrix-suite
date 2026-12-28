"""Independent polynomial variance-control pilot for a frozen accepting PES.

No polynomial replaces the potential. Production samples are held out from
the fit, and fitted controls are not adopted by this diagnostic.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_pdvci.block_quadrature import BlockProductQuadrature
from matrix_pdvci.residual_control import fit_residual_polynomial_control


def run(root):
    directory = root/'selected-coupled-acceptors/k2525-q64-source-aware'
    output = root/'acceptor-residual-control'; output.mkdir(exist_ok=True)
    with np.load(directory/'prepared.npz') as p:
        data = {key: p[key] for key in p.files}
    with np.load(root/'common-native-cuts.npz') as p:
        chart = {key: p[key] for key in p.files}
    meta = json.loads((root/'preparation.json').read_text())
    core = np.array([13, 20, 22]); bath = np.setdiff1d(np.arange(27), core)
    midpoint = sum(-np.linalg.solve(chart[s+'_kq_cm'], chart[s+'_linear_cm'])
                   for s in ('S0', 'T1'))/2
    xyz0 = chart['reference_angstrom']+np.einsum('m,mac->ac', midpoint, chart['displacement_angstrom'])
    field = Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/'
                 'zaff4-final-refinement1/paper-models/S0/native-field.json')
    if hashlib.sha256(field.read_bytes()).hexdigest() != meta['field_hashes']['S0']:
        raise ValueError('frozen accepting field changed')
    plan = CompiledNativeEnergyPlan(load_native_pic_field(field))
    rule = BlockProductQuadrature([data[f'functions_{i}'] for i in range(25)], data['rows'])

    def coordinates(ids):
        q = np.empty((len(ids), 27))
        q[:, bath] = data['bath_axis'][ids[:, :24]]
        q[:, core] = data['core_axis'][np.array(np.unravel_index(ids[:, -1], (64,)*3)).T]
        return q

    pilot = output/'independent-pilot-p14-s20261129.npz'
    if pilot.exists():
        with np.load(pilot) as p:
            if str(p['identity']) != str(data['identity']):
                raise ValueError('independent control pilot identity changed')
            q, residual = p['coordinates'], p['residual']
    else:
        ids = rule.sample(qmc.Sobol(rule.uniform_dimensions, scramble=True, seed=20261129).random_base2(14))
        q = coordinates(ids); residual = np.empty(len(ids))
        for start in range(0, len(q), 8192):
            stop = min(len(q), start+8192); qc = np.zeros((stop-start, 27)); qc[:, core] = q[start:stop, core]
            full = xyz0+np.einsum('pm,mac->pac', q[start:stop], chart['displacement_angstrom'])
            cut = xyz0+np.einsum('pm,mac->pac', qc, chart['displacement_angstrom'])
            residual[start:stop] = (plan.energies(full, workers=16)-plan.energies(cut, workers=16))*CM_PER_HARTREE
            residual[start:stop] -= np.sum(data['bath_potential'][np.arange(24)[None, :], ids[start:stop, :24]], axis=1)
        np.savez_compressed(pilot, coordinates=q, residual=residual, identity=data['identity'])
    report = dict(host=socket.getfqdn(), field_hashes=meta['field_hashes'],
                  pilot_seed=20261129, pilot_samples=len(q), adopted=False, potential_modified=False, runs=[])
    for degree in (2, 3):
        started = perf_counter()
        control = fit_residual_polynomial_control(q, residual, degree=degree,
                                                  maximum_workspace_bytes=8*1024**3)
        np.savez_compressed(output/f'degree{degree}-control.npz', center=control.center, scale=control.scale,
                            constant=control.constant, linear=control.linear, quadratic=control.quadratic,
                            **({'cubic': control.cubic} if degree == 3 else {}))
        fitting_seconds = perf_counter()-started
        for seed in (20261112, 20261113):
            with np.load(directory/f'p16-s{seed}-residual.npz') as p:
                ids, values = p['indices'], p['residual']
                if str(p['identity']) != str(data['identity']): raise ValueError('validation identity changed')
            predicted = np.concatenate([control.values(coordinates(ids[start:start+4096]))
                                        for start in range(0, len(ids), 4096)])
            original_rms = float(np.sqrt(np.mean(values**2)))
            remaining_rms = float(np.sqrt(np.mean((values-predicted)**2)))
            row = dict(degree=degree, validation_seed=seed, validation_samples=len(values),
                       fitting_seconds=fitting_seconds, original_RMS_cm=original_rms,
                       controlled_RMS_cm=remaining_rms, ratio=remaining_rms/original_rms)
            report['runs'].append(row); print(json.dumps(row), flush=True)
            (output/'validation.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    with threadpool_limits(16): run(args.root)
