"""Bounded vacuum-dressed internal blocks, with coherent cached operator reuse."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from benzonitrile import load_internal, load_case, classify, metrics
from matrix_trinity.curvilinear_vpt2 import sonic_vpt2_x_matrix
from matrix_trinity.effective_mode_blocks import solve_vacuum_dressed_mode_blocks
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.mode_blocks import VibrationalModePartition


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--internal',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--spectator-mode',type=int,default=1)
    p.add_argument('--merge-spectator',action='store_true')
    p.add_argument('--maximum-gap-error',type=float)
    p.add_argument('--reference-case',type=Path)
    p.add_argument('--partition',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    field,reference,dipole,modal=load_internal(a.internal)
    partition,_=classify(reference,modal,sonic_vpt2_x_matrix(field),float('inf'),1.)
    if a.reference_case is not None:
        certificate=json.loads((a.internal/'common_gauge_certificate.json').read_text())
        if not certificate['verified']:
            raise ValueError('verified common-gauge certificate required')
        for name,path in [('internal_field',a.internal/'internal_field.npz'),('internal_dipole',a.internal/'internal_dipole.npz'),
                          ('original_field',a.reference_case/'field.npz'),('original_dipole',a.reference_case/'dipole.npz')]:
            if hashlib.sha256(path.read_bytes()).hexdigest()!=certificate['input_sha256'][name]:
                raise ValueError('common-gauge certificate does not match the actual operators')
        field,reference,dipole,modal=load_case(a.reference_case)
        for edge in reference.resonances:
            if edge['decision']=='accepted':
                modes=tuple(np.flatnonzero(np.asarray(reference.states[edge['i']])!=reference.states[edge['j']]).tolist())
                partition=partition.merge((modes,))
    # A thermal/hot spectator is part of the occupied domain, not a vacuum bath.
    # Merge its complete resonant group with the highest-frequency carrier group.
    if a.merge_spectator:
        partition=partition.merge(((a.spectator_mode-1,len(modal[0])-1),))
    if a.partition is not None:
        partition=VibrationalModePartition(**json.loads(a.partition.read_text())['partition'])
    comparison_path=a.internal/'reference_comparison.npz' if a.reference_case is None else a.reference_case/'ch_comparison/comparison.npz'
    z=np.load(comparison_path)
    np.testing.assert_array_equal(z['states'],reference.states)
    np.testing.assert_allclose(z['energies_cm'],reference.energies_cm,atol=1e-10)
    pairs,families=z['pairs'],z['families']
    fullgap=reference.energies_cm[pairs[:,0]]-reference.energies_cm[pairs[:,1]]
    history=[]
    audit_op=GVPT2EffectiveOperator(field,resonance_policy='gdv')
    def bare_energy(state):return audit_op.diagonal(tuple(state))
    origin=bare_energy(np.zeros(partition.mode_count,int))
    start=perf_counter()
    operator_workspace={}
    while True:
        local_start=perf_counter()
        bases=[tuple(sorted({tuple(s[i] for i in b) for s in reference.states},key=lambda s:(sum(s),s)))
               for b in partition.blocks]
        model=solve_vacuum_dressed_mode_blocks(field,partition,coordinate_id='internal-common-rdsd',
            candidate_states_per_block=bases,solver_options={'resonance_policy':'gdv'},workspace=operator_workspace)
        configurations=np.array([[r.states.index(tuple(s[i] for i in b)) for b,r in zip(partition.blocks,model.results)]
                                 for s in reference.states])
        energies=model.energies(configurations)
        final_solve_seconds=perf_counter()-local_start
        gap_error=energies[pairs[:,0]]-energies[pairs[:,1]]-fullgap
        if a.maximum_gap_error is None or max(abs(gap_error))<=a.maximum_gap_error:
            break
        worst=int(np.argmax(abs(gap_error)))
        upper,lower=(np.asarray(reference.states[i]) for i in pairs[worst])
        contributions=[]
        for i,left in enumerate(partition.blocks):
            for right in partition.blocks[i+1:]:
                def connected(state):
                    x=np.zeros(partition.mode_count,int);y=x.copy()
                    x[list(left)]=state[list(left)];y[list(right)]=state[list(right)]
                    if not np.any(x) or not np.any(y):return 0.
                    return bare_energy(x+y)-bare_energy(x)-bare_energy(y)+origin
                value=connected(upper)-connected(lower)
                contributions.append((abs(value),left,right,value))
        score,left,right,value=max(contributions)
        if score<1e-10:
            raise ValueError('frequency error has no diagonal pair explanation; audit higher clusters before merging')
        history.append(dict(max_gap_error_cm=float(abs(gap_error[worst])),pair=pairs[worst].tolist(),
            merged_blocks=[left,right],connected_diagonal_contribution_cm=float(value)))
        print('merge',left,right,'connected',value,'max error',gap_error[worst],flush=True)
        partition=partition.merge(((left[0],right[0]),))
    seconds=perf_counter()-start
    columns=np.eye(len(reference.states),dtype=complex)
    for b in reference.blocks:
        ix=np.asarray(b['indices'],int)
        columns[np.ix_(ix,ix)]=np.asarray(b['eigenvectors'])[:,b['basis_to_root']]
    lookup={tuple(s):i for i,s in enumerate(reference.states)}
    full_h=np.diag(reference.deperturbed_cm.astype(complex))
    full_origin=reference.zero_point_cm-np.sum(reference.frequencies_cm)/2
    for block in reference.blocks:
        ix=np.asarray(block['indices'],int)
        full_h[np.ix_(ix,ix)]=block['hamiltonian_cm']-full_origin*np.eye(len(ix))
    local_h_errors=[]
    for block,result in zip(partition.blocks,model.results):
        embedded=[]
        for state in result.states:
            s=np.zeros(partition.mode_count,int);s[list(block)]=state
            embedded.append(lookup[tuple(s)])
        h=np.diag(result.deperturbed_cm.astype(complex))
        for item in result.blocks:
            ix=np.asarray(item['indices'],int);h[np.ix_(ix,ix)]=item['hamiltonian_cm']
        expected=full_h[np.ix_(embedded,embedded)]
        discrepancy=h-expected
        bad=np.argwhere(abs(discrepancy)>1e-7)
        local_h_errors.append(dict(block=block,max_cm=float(abs(discrepancy).max()),
            examples=[dict(a=result.states[i],b=result.states[j],actual=[float(h[i,j].real),float(h[i,j].imag)],
                           expected=[float(expected[i,j].real),float(expected[i,j].imag)]) for i,j in bad[:12]]))
    candidate=np.zeros_like(columns)
    for j,configuration in enumerate(configurations):
        states,weights=model.bare_column(configuration)
        for state,weight in zip(states,weights):
            if tuple(state) not in lookup:
                raise ValueError('selected column leaves the supplied archived domain')
            candidate[lookup[tuple(state)],j]=weight
    overlap=columns.conj().T@candidate
    full_orders=np.concatenate((z['moment_orders_au'],z['linear_moment_orders_au']),axis=2)
    orders=np.empty_like(full_orders,dtype=complex)
    start=perf_counter()
    for row,(upper,lower) in enumerate(pairs):
        # Both archived lower states are isolated. Upper eigenstates may rotate;
        # reuse complex orders only if the complete required row is available.
        lower_support=np.flatnonzero(abs(overlap[:,lower])>1e-12)
        if len(lower_support)!=1:
            raise ValueError('full two-endpoint complex archive required for a mixed lower root')
        lower_ref=int(lower_support[0]);value=np.zeros((3,6),complex)
        for ref_upper in np.flatnonzero(abs(overlap[:,upper])>1e-12):
            found=np.flatnonzero((pairs[:,0]==ref_upper)&(pairs[:,1]==lower_ref))
            if len(found)!=1:
                raise ValueError('incomplete acquired complex operator row; no rates may be substituted')
            value+=overlap[ref_upper,upper].conjugate()*overlap[lower_ref,lower]*full_orders[found[0]]
        orders[row]=value
    contraction=perf_counter()-start
    gap=energies[pairs[:,0]]-energies[pairs[:,1]]
    refgap=reference.energies_cm[pairs[:,0]]-reference.energies_cm[pairs[:,1]]
    strengths=np.array([np.sum(abs(orders[:,:,k:k+3].sum(axis=1))**2,axis=1) for k in (0,3)])
    rates=EINSTEIN_PER_CM3_AU2*np.maximum(gap,0.)**3*strengths
    refrates=z['rates_s_inverse'][[0,2]]
    grid=np.linspace(2800,3400,2401);sigma=10/np.sqrt(8*np.log(2))
    def gaussian(g):return np.exp(-.5*((grid[None]-g[:,None])/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
    comparisons={};spectra=[];refspectra=[]
    for family in np.unique(families):
        selected=families==family
        ss=rates[:,selected]@gaussian(gap[selected]);rs=refrates[:,selected]@gaussian(refgap[selected])
        spectra.append(ss);refspectra.append(rs)
        comparisons[str(family)]={name:dict(rates=metrics(refrates[k,selected],rates[k,selected]),
            profile_L1=float(abs(ss[k]-rs[k]).sum()/rs[k].sum()),
            weighted_frequency_rms_cm=float(np.sqrt(np.sum(refrates[k,selected]*(gap[selected]-refgap[selected])**2)/refrates[k,selected].sum())),
            max_frequency_error_cm=float(abs(gap[selected]-refgap[selected]).max()))
            for k,name in enumerate(('M+E','M'))}
    fundamentals=[reference.states.index(tuple(s)) for s in np.eye(partition.mode_count,dtype=int)]
    report=dict(partition=partition.as_dict(),diagnostics=model.diagnostics,solve_seconds=seconds,
        final_partition_solve_seconds=final_solve_seconds,
        merge_history=history,maximum_gap_error_target_cm=a.maximum_gap_error,
        local_anchored_H_errors=local_h_errors,
        cached_complex_operator_contraction_seconds=contraction,
        fresh_property_cost='Full internal operator acquisition is reported separately; this test reuses complex amplitude orders, never probabilities.',
        max_fundamental_error_cm=float(abs(energies[fundamentals]-reference.fundamentals_cm).max()),
        comparisons=comparisons,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
        neglected='Connected interblock effective-Hamiltonian terms; full effective property retained',
        coordinate_model='Curvilinear internal ESALC-I',new_electronic_jobs=0,cascade_restarted=False)
    report['input_sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
        (a.internal/'internal_field.npz',a.internal/'internal_dipole.npz',a.internal/'polyads.json',
         comparison_path,Path(__file__),
         Path(__file__).resolve().parents[2]/'packages/matrix-trinity/src/matrix_trinity/effective_mode_blocks.py')}
    if a.reference_case is not None:
        report['coordinate_model']='Internal ESALC-I partition; full effective operators transported to the verified archived common gauge before reduction'
        for path in (a.internal/'common_gauge_certificate.json',a.reference_case/'ch_comparison/comparison.npz',
                     a.reference_case/'ch_comparison/polyads.json'):
            report['input_sha256'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    if a.partition is not None:
        report['input_sha256'][str(a.partition)]=hashlib.sha256(a.partition.read_bytes()).hexdigest()
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(a.output/'comparison.npz',configurations=configurations,energies_cm=energies,
        gaps_cm=gap,reference_gaps_cm=refgap,pairs=pairs,families=families,moments=orders,
        rates_s_inverse=rates,reference_rates_s_inverse=refrates,grid_cm=grid,spectra=spectra,reference_spectra=refspectra)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
