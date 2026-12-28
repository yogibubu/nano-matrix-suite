"""Sample the unchanged full native potential on the all-mode block source.

This measures the omitted interblock potential's mean and fluctuation. It is
not a FGR error bound or a replacement for coupled source/acceptor dynamics.
No electronic acquisition or potential refit is performed.
"""
import hashlib
import json
import socket
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.special import roots_hermite
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    w = args.root; out = w/'all27-molecular-convergence/source-couplings'; out.mkdir(exist_ok=True)
    z = np.load(w/'common-native-cuts.npz'); meta = json.loads((w/'preparation.json').read_text())
    ref = json.loads((w/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    source_path = w/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/T1-common-n34.npz'
    source = np.load(source_path); core = np.array(ref['modes_1based'])-1
    bath = np.setdiff1d(np.arange(27), core)
    ladder_path = w/'all27-molecular-convergence/n127-L16/T1-ladders.npz'
    ladder = np.load(ladder_path)
    identity = hashlib.sha256(source_path.read_bytes()+ladder_path.read_bytes()).hexdigest()
    packet_path = out/'core-probability.npz'
    axis, weights = roots_hermite(128)
    if packet_path.exists():
        data = np.load(packet_path)
        if str(data['identity']) != identity: raise ValueError('source probability identity changed')
        probability = data['probability']
    else:
        maximum = int(source['basis'].max()); table = np.empty((maximum+1, len(axis)))
        table[0] = np.pi**(-.25); table[1] = np.sqrt(2)*axis*table[0]
        for k in range(2, len(table)):
            table[k] = np.sqrt(2/k)*axis*table[k-1]-np.sqrt((k-1)/k)*table[k-2]
        table *= np.sqrt(weights)
        operator = NativeTensorQuadratureOperator(source['basis'], (table,)*3, np.zeros(128**3),
            reference=diags(np.zeros(len(source['basis']))), maximum_workspace_bytes=8*1024**3,
            maximum_batch_size=1)
        wave = operator.evaluate_grid(source['vectors'][:, :1])[:, 0]
        probability = abs(wave)**2
        if abs(probability.sum()-1) > 1e-10: raise ArithmeticError('finite source quadrature norm failed')
        probability /= probability.sum()
        np.savez_compressed(packet_path, probability=probability, identity=identity)
    proposal = abs(ladder['native_vectors'][:, :, 0])**2
    if np.max(abs(proposal.sum(axis=1)-1)) > 1e-10: raise ArithmeticError('bath source norm failed')
    midpoint = sum(-np.linalg.solve(z[s+'_kq_cm'], z[s+'_linear_cm']) for s in ('S0', 'T1'))/2
    xyz0 = z['reference_angstrom']+np.einsum('m,mac->ac', midpoint, z['displacement_angstrom'])
    field_path = Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models/T1/native-field.json')
    if hashlib.sha256(field_path.read_bytes()).hexdigest() != meta['field_hashes']['T1']:
        raise ValueError('frozen field hash mismatch')
    plan = CompiledNativeEnergyPlan(load_native_pic_field(field_path))
    cdf = np.cumsum(probability); pcdf = np.cumsum(proposal, axis=1)
    report = dict(host=socket.getfqdn(), source_identity=identity, field_hashes=meta['field_hashes'],
        potential_only=True, all_interblock_native_potential_terms_included=True,
        mixed_kinetic_response_included=False, full_molecular_rate_converged=False, runs=[])
    block_energy = float(source['energies'][0]+np.sum(ladder['native_energies'][:, 0]))
    for power in (12, 14):
        for seed in (20261029, 20261030):
            cache = out/f'p{power}-s{seed}.npz'
            draws = qmc.Sobol(25, scramble=True, seed=seed).random_base2(power)
            ids = np.minimum(len(probability)-1, np.searchsorted(cdf, draws[:, 0], side='right'))
            indices = np.column_stack([np.minimum(len(ladder['axis'])-1, np.searchsorted(pcdf[i], draws[:, i+1], side='right')) for i in range(24)])
            if cache.exists():
                data = np.load(cache)
                if str(data['identity']) != identity: raise ValueError('sample source identity changed')
                residual = data['residual']
            else:
                residual = np.empty(len(ids)); completed = 0
                prefix = out/f'p12-s{seed}.npz'
                if power > 12 and prefix.exists():
                    data = np.load(prefix)
                    if not np.array_equal(data['core_ids'], ids[:4096]) or not np.array_equal(data['bath_ids'], indices[:4096]):
                        raise ValueError('nested quadrature prefix mismatch')
                    residual[:4096] = data['residual']; completed = 4096
                for start in range(completed, len(ids), 2048):
                    stop = min(len(ids), start+2048); q = np.zeros((stop-start, 27))
                    q[:, core] = axis[np.array(np.unravel_index(ids[start:stop], (128,)*3)).T]
                    base = xyz0+np.einsum('pm,mac->pac', q, z['displacement_angstrom'])
                    q[:, bath] = ladder['axis'][indices[start:stop]]
                    full = xyz0+np.einsum('pm,mac->pac', q, z['displacement_angstrom'])
                    value = (plan.energies(full, workers=8)-plan.energies(base, workers=8))*CM_PER_HARTREE
                    value -= np.sum(ladder['potential'][np.arange(24)[None, :], indices[start:stop]], axis=1)
                    residual[start:stop] = value
                np.savez_compressed(cache, residual=residual, core_ids=ids, bath_ids=indices, identity=identity)
            row = dict(power=power, seed=seed, samples=len(ids), mean_interblock_potential_cm=float(np.mean(residual)),
                sample_standard_deviation_cm=float(np.std(residual, ddof=1)),
                naive_independent_draw_SE_cm=float(np.std(residual, ddof=1)/np.sqrt(len(ids))),
                block_trial_energy_cm=block_energy, full_native_trial_energy_cm=float(block_energy+np.mean(residual)))
            report['runs'].append(row)
            (out/'result.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(row), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=16): main()
