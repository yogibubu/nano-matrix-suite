"""Propose accepting products from the saved coupled T1 wavefunction.

Reduced block populations guide a positive energy-window proposal. Exact joint
source amplitudes rank promotions. This is not a coupled-basis error bound.
"""
import argparse
import hashlib
import itertools
import json
import socket
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from matrix_dvr.modal_overlap import sine_dvr_modal_overlap,harmonic_sine_dvr_modal_overlap
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_pdvci.block_quadrature import contract_block_overlaps
from matrix_pdvci.product_density import reduced_product_factor
from matrix_trinity.vibronic_common_basis import CommonCoordinateBlock
from matrix_trinity.vibronic_variational import FiniteVibrationalStates
from matrix_trinity.vibronic_block_window import PositiveBlockWindowProposal
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def run(root,source_root=None,output=None,previous_candidates=None,source_cap=3,source_power=20,proposal_power=14):
    started=perf_counter(); output=output or root/'source-aware-acceptors';output.mkdir(exist_ok=True)
    if (output/'candidates.npz').exists(): raise FileExistsError('preserve existing selection; use a fresh output directory')
    ref=json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    source_root=source_root or root/'all27-cubic-control'
    meta=json.loads((root/'preparation.json').read_text())
    if json.loads((source_root/'result.json').read_text())['field_hashes']!=meta['field_hashes']:
        raise ValueError('source and accepting fields differ')
    z=np.load(root/'common-native-cuts.npz');core=np.array(ref['modes_1based'])-1;bath=np.setdiff1d(np.arange(27),core)
    shared=np.load(source_root/'shared-modals.npz');modals=shared['modals'];local=modals.shape[-1]
    initial_width=float(np.diff(shared['axis']).mean()*(len(shared['axis'])+1))
    sources=[np.load(source_root/f'T1-cap{source_cap}-p{source_power}-s{s}.npz') for s in (20261027,20261028)]
    if not np.array_equal(sources[0]['basis'],sources[1]['basis']):raise ValueError('source bases differ')
    initial=sources[0]['basis'];coefficients=np.column_stack([s['vectors'][:,0] for s in sources])
    source_energies=np.array([s['energies_cm'][0] for s in sources])
    groups=np.column_stack([initial[:,bath],np.ravel_multi_index(initial[:,core].T,(local,)*3)])
    core_words=np.array(list(itertools.product(range(local),repeat=3)))
    final_core=np.load(root/'all27-molecular-convergence/core-n40-q96-complete-low.npz')
    ladder_root=root/'all27-molecular-convergence/n255-L20'
    final=np.load(ladder_root/'S0-ladders.npz');old_source=np.load(ladder_root/'T1-ladders.npz')
    final_width=float(np.diff(final['axis']).mean()*(len(final['axis'])+1))
    tables=[sine_dvr_modal_overlap(modals[mode],final['native_vectors'][i],
        initial_width=initial_width,final_width=final_width) for i,mode in enumerate(bath)]
    core_tables=[]
    for order in (256,384):
        one=[harmonic_sine_dvr_modal_overlap(modals[mode],width=initial_width,
            maximum_degree=int(final_core['basis'][:,i].max()),quadrature_count=order) for i,mode in enumerate(core)]
        primitive=np.ones((len(final_core['basis']),len(core_words)))
        for i in range(3):primitive*=one[i][final_core['basis'][:,i,None],core_words[None,:,i]]
        core_tables.append(final_core['vectors'].T@primitive)
    transfer_error=float(np.linalg.norm(core_tables[1]-core_tables[0])/np.linalg.norm(core_tables[1]))
    if transfer_error>1e-10:raise ArithmeticError('core overlap quadrature is not converged')
    tables.append(core_tables[1])
    sizes=tuple([int(local)]*24+[int(local**3)])
    lines=[];ground=0.;block_energies=[]
    for i,table in enumerate(tables):
        populations=np.zeros(len(table))
        for column in range(2):
            factor=reduced_product_factor(groups,coefficients[:,column],sizes,(i,),maximum_workspace_bytes=256*1024**2)
            populations+=.5*np.sum(abs(factor@table.T)**2,axis=0)
        energy=final['native_energies'][i] if i<24 else final_core['energies']
        block_energies.append(energy);ground+=energy[0]
        lines.append((energy-energy[0],populations))
    target=float(source_energies.mean()-ground-ref['gap_final_minus_initial_cm'])
    proposal=PositiveBlockWindowProposal(lines,target_cm=target,sigma_cm=ref['gaussian_sigma_cm'],bin_width_cm=.04)
    old=np.load(previous_candidates or root/'selected-common-acceptors/candidates-p14-d0.04.npz')['configurations']
    samples=[old]
    for seed in (20261124,20261125):
        samples.append(proposal.sample(qmc.Sobol(25,scramble=True,seed=seed).random_base2(proposal_power)))
    candidates=np.unique(np.vstack(samples),axis=0)
    if len(candidates)>20000:raise MemoryError('source-aware proposal exceeds explicit 20000-product scoring budget')
    amplitude=contract_block_overlaps(tables,groups,coefficients,candidates,workers=16,maximum_workspace_bytes=4*1024**3)
    energies=sum(e[candidates[:,i]] for i,e in enumerate(block_energies))
    sigma=ref['gaussian_sigma_cm']
    distances=energies[:,None]-(source_energies-ref['gap_final_minus_initial_cm'])[None,:]
    strength=abs(amplitude)**2*np.exp(-.5*(distances/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    lookup={tuple(row):i for i,row in enumerate(candidates)}
    old_indices=np.array([lookup[tuple(row)] for row in old])
    is_old=np.zeros(len(candidates),bool);is_old[old_indices]=True
    added=np.flatnonzero(~is_old);added=added[np.argsort(strength[added].mean(axis=1))[::-1]]
    permutation=np.r_[old_indices,added];candidates=candidates[permutation]
    amplitude=amplitude[permutation];strength=strength[permutation];energies=energies[permutation]
    # The existing accepting driver independently reconstructs this fixed old
    # block-source density before applying full couplings to any selected space.
    source_core=np.load(root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/T1-common-n34.npz')
    states=[FiniteVibrationalStates(p['basis'],p['energies'],p['vectors'],z['frequencies_cm'][core],{})
            for p in (source_core,final_core)]
    block=CommonCoordinateBlock(tuple(map(int,core)),*states,ref['common_chart_identity'],'coupled')
    old_amplitude=[final['native_vectors'][i].T@old_source['native_vectors'][i][:,0] for i in range(24)]
    old_amplitude.append(block.overlaps(np.array([0]),np.arange(len(final_core['energies'])))[:,0])
    old_energy=float(source_core['energies'][0]+old_source['native_energies'][:,0].sum())
    fixed_strength=abs(np.prod(np.column_stack([a[candidates[:,i]] for i,a in enumerate(old_amplitude)]),axis=1))**2
    fixed_strength*=np.exp(-.5*((energies-old_energy+ref['gap_final_minus_initial_cm'])/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    identity=hashlib.sha256(candidates.tobytes()+source_energies.tobytes()+json.dumps(meta['field_hashes'],sort_keys=True).encode()).hexdigest()
    np.savez_compressed(output/'candidates.npz',configurations=candidates,exact_window_density_contributions=fixed_strength,
        coupled_source_density_contributions=strength,coupled_source_amplitudes=amplitude,identity=identity)
    rate_factor=GOLDEN_RULE_FACTOR*(ref['SOC_cm']/CM_PER_HARTREE)**2
    table=[]
    for limit in sorted(set(min(k,len(candidates)) for k in (len(old),len(old)+512,len(old)+1024,len(candidates)))):
        table.append(dict(products=limit,coupled_source_diagonal_rates_s_1=(rate_factor*strength[:limit].sum(axis=0)).tolist()))
    report=dict(host=socket.getfqdn(),initial_products=len(old),additional_candidates=len(added),field_hashes=meta['field_hashes'],
        source_root=str(source_root),source_cap=source_cap,source_power=source_power,proposal_power=proposal_power,
        previous_candidates=str(previous_candidates) if previous_candidates else None,
        exact_joint_source_coherences_in_ranking=True,reduced_block_populations_are_proposal_only=True,
        core_overlap_relative_error=transfer_error,source_energies_cm=source_energies.tolist(),
        proposal_diagnostics=proposal.diagnostics,finite_diagonal_comparisons=table,
        source_basis_converged=False,accepting_basis_converged=False,full_molecular_rate_converged=False,
        seconds=perf_counter()-started)
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source-root',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--previous-candidates',type=Path);parser.add_argument('--source-cap',type=int,default=3)
    parser.add_argument('--source-power',type=int,default=20);parser.add_argument('--proposal-power',type=int,default=14)
    args=parser.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle compute host required')
    if not 2<=args.source_cap<=5 or not 14<=args.source_power<=21 or not 14<=args.proposal_power<=17:
        raise ValueError('bounded source and proposal controls required')
    with threadpool_limits(16):run(args.root,args.source_root,args.output,args.previous_candidates,
        args.source_cap,args.source_power,args.proposal_power)
