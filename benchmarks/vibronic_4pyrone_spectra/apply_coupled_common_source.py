"""Connect the saved 27-mode T1 VCI to selected coupled S0 acceptors.

Only basis overlaps and existing eigensystems are used. This does not qualify
the source basis, missing accepting partners, or a molecular rate.
"""
import argparse
import hashlib
import itertools
import json
import re
import socket
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_dvr.modal_overlap import sine_dvr_modal_overlap, harmonic_sine_dvr_modal_overlap
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_pdvci.block_quadrature import contract_block_overlaps
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def run(root,source_root=None,source_cap=3,source_power=20,source_tag='',acceptor_pattern='k*-q*'):
    source_root = source_root or root/'all27-cubic-control'
    meta = json.loads((root/'preparation.json').read_text())
    if json.loads((source_root/'result.json').read_text())['field_hashes'] != meta['field_hashes']:
        raise ValueError('coupled source and accepting fields differ')
    shared = np.load(source_root/'shared-modals.npz'); modals = shared['modals']
    chart = np.load(root/'common-native-cuts.npz')
    midpoint = sum(-np.linalg.solve(chart[s+'_kq_cm'],chart[s+'_linear_cm']) for s in ('S0','T1'))/2
    if not np.array_equal(shared['midpoint'],midpoint): raise ValueError('source common coordinate origin differs')
    initial_width = float(np.diff(shared['axis']).mean()*(len(shared['axis'])+1))
    if abs(shared['axis'][0]+shared['axis'][-1]) > 1e-12: raise ValueError('centered source sine box required')
    ref = json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    core = np.array(ref['modes_1based'])-1; bath = np.setdiff1d(np.arange(27), core)
    sources = [np.load(source_root/f'T1-cap{source_cap}-p{source_power}-s{seed}.npz') for seed in (20261027, 20261028)]
    if not np.array_equal(sources[0]['basis'], sources[1]['basis']): raise ValueError('shared source products required')
    initial_basis = sources[0]['basis']; local = modals.shape[-1]
    core_words = np.array(list(itertools.product(range(local), repeat=3)))
    initial_groups = np.column_stack([initial_basis[:, bath],
        np.ravel_multi_index(initial_basis[:, core].T, (local,)*3)])
    coefficients = np.column_stack([s['vectors'][:, 0] for s in sources])
    initial_energies = np.array([s['energies_cm'][0] for s in sources])
    final_core = np.load(root/'all27-molecular-convergence/core-n40-q96-complete-low.npz')
    final_bath = np.load(root/'all27-molecular-convergence/n255-L20/S0-ladders.npz')
    width = float(np.diff(final_bath['axis']).mean()*(len(final_bath['axis'])+1))
    digest = hashlib.sha256(json.dumps(meta['field_hashes'],sort_keys=True).encode())
    for array in (initial_basis,coefficients,initial_energies,modals,shared['axis'],final_core['basis'],
                  final_core['vectors'],final_bath['native_vectors'],final_bath['axis']):
        digest.update(array.tobytes())
    source_identity = digest.hexdigest()
    factor = GOLDEN_RULE_FACTOR*(ref['SOC_cm']/CM_PER_HARTREE)**2; sigma = ref['gaussian_sigma_cm']
    reports = []
    for directory in sorted((root/'selected-coupled-acceptors').glob(acceptor_pattern)):
        prepared = directory/'prepared.npz'
        if not prepared.exists() and directory.name.endswith('-tensor'):
            prepared = directory.with_name(directory.name[:-7])/'prepared.npz'
        if not prepared.exists(): continue
        with np.load(prepared) as p:
            rows, original = p['rows'], p['original_configurations']; preparation_identity = str(p['identity'])
        tag = '-'+source_tag if source_tag else ''
        doorway_path = directory/f'coupled-source{tag}-doorways.npz'; cached = False
        if doorway_path.exists():
            with np.load(doorway_path) as p:
                if ('source_identity' in p and str(p['source_identity']) == source_identity
                        and str(p['preparation_identity']) == preparation_identity):
                    amplitude = p['amplitudes']; relative_error = float(p['transfer_relative_error']); cached = True
        if not cached:
            amplitude,relative_error = transfer_source(modals,initial_width,final_bath,width,final_core,
                core_words,bath,core,initial_groups,coefficients,rows,original)
            np.savez_compressed(doorway_path, amplitudes=amplitude,
                initial_energies_cm=initial_energies, source_seeds=np.array([20261027,20261028]),
                transfer_relative_error=relative_error,source_identity=source_identity,
                preparation_identity=preparation_identity)
        for path in sorted(directory.glob('p[0-9]*.npz')):
            if path.name.endswith('-residual.npz'): continue
            if not path.with_suffix('.json').exists(): continue  # packet completion marker
            with np.load(path) as p: energy, vectors = p['energies'], p['vectors']
            transformed = vectors.T@amplitude
            distance = energy[:, None]-(initial_energies-ref['gap_final_minus_initial_cm'])[None, :]
            rates = factor*np.sum(abs(transformed)**2*np.exp(-.5*(distance/sigma)**2), axis=0)/(sigma*np.sqrt(2*np.pi))
            row = dict(accepting_eigensystem=str(path.relative_to(root)), products=len(rows),
                accepting_sampling='pooled' if path.stem.endswith('-pooled') else 'independent replica',
                source_root=str(source_root),source_cap=source_cap,source_power=source_power,source_tag=source_tag,
                coupled_source_rates_s_1=rates.tolist(), source_seeds=[20261027, 20261028],
                source_projection_norms=np.sum(abs(amplitude)**2, axis=0).tolist(),
                overlap_transfer_relative_error=relative_error, overlap_cache_reused=cached,
                initial_source_couplings_included=True,
                all_native_acceptor_potential_couplings_included=True, mixed_kinetic_included=True,
                source_basis_converged=False, accepting_basis_converged=False, full_molecular_rate_converged=False)
            reports.append(row)
    report = dict(host=socket.getfqdn(), field_hashes=meta['field_hashes'], modes=27,
        scope='finite coupled source and accepting spaces, common coordinates; no molecular convergence claim', runs=reports)
    (root/f'selected-coupled-acceptors/coupled-source{tag}-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


def transfer_source(modals,initial_width,final_bath,width,final_core,core_words,bath,core,
                    initial_groups,coefficients,rows,original):
    catalogs = [np.unique(original[:, i]) for i in range(25)]
    tables = [sine_dvr_modal_overlap(modals[mode], final_bath['native_vectors'][i][:, catalogs[i]],
              initial_width=initial_width, final_width=width) for i, mode in enumerate(bath)]
    doorways = []
    for order in (256, 384):
        one = [harmonic_sine_dvr_modal_overlap(modals[mode], width=initial_width,
                maximum_degree=int(final_core['basis'][:, i].max()), quadrature_count=order) for i, mode in enumerate(core)]
        primitive = np.ones((len(final_core['basis']), len(core_words)))
        for i in range(3): primitive *= one[i][final_core['basis'][:, i, None], core_words[None, :, i]]
        overlap = final_core['vectors'][:, catalogs[-1]].T@primitive
        doorways.append(contract_block_overlaps(tables+[overlap], initial_groups, coefficients,
            rows, workers=16, maximum_workspace_bytes=1024**3))
    transfer_error = float(np.linalg.norm(doorways[1]-doorways[0]))
    relative_error = transfer_error/max(float(np.linalg.norm(doorways[1])), 1e-300)
    if relative_error > 1e-7: raise ArithmeticError('source overlap transfer quadrature is not converged')
    amplitude = doorways[1]
    if np.max(np.sum(abs(amplitude)**2, axis=0)) > 1+1e-10: raise ArithmeticError('selected source projection exceeds unit norm')
    return amplitude,relative_error


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--source-root',type=Path);p.add_argument('--source-cap',type=int,default=3)
    p.add_argument('--source-power',type=int,default=20);p.add_argument('--source-tag',default='')
    p.add_argument('--acceptor-pattern',default='k*-q*');args = p.parse_args()
    if socket.getfqdn() != 'oracle.sns.it': raise RuntimeError('verified Oracle compute host required')
    if (args.source_cap not in (2,3,4) or not 14<=args.source_power<=20
            or (args.source_tag and re.fullmatch('[a-z0-9-]{1,48}',args.source_tag) is None)
            or re.fullmatch('[a-zA-Z0-9*?_-]{1,96}',args.acceptor_pattern) is None
            or ((args.source_root or args.source_cap!=3 or args.source_power!=20 or args.acceptor_pattern!='k*-q*') and not args.source_tag)):
        raise ValueError('bounded source control and separate output tag required')
    with threadpool_limits(16): run(args.root,args.source_root,args.source_cap,args.source_power,args.source_tag,args.acceptor_pattern)
