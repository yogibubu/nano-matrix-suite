"""Bounded selected-support test of interblock diagonal completion.

This 123-state audit is a correctness control, not a global-product algorithm
or a cascade propagation. Full effective property orders remain archived.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from benzonitrile import load_case
from matrix_trinity.effective_mode_blocks import solve_vacuum_dressed_mode_blocks
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.curvilinear_vpt2 import _candidate_state_pairs
from matrix_trinity.mode_blocks import VibrationalModePartition
from matrix_trinity.occupation_diagonal import build_occupation_diagonal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True)
    p.add_argument('--partition',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    field,reference,_,_=load_case(a.case)
    partition=VibrationalModePartition(**json.loads(a.partition.read_text())['partition'])
    bases=[tuple(sorted({tuple(s[i] for i in b) for s in reference.states},key=lambda s:(sum(s),s))) for b in partition.blocks]
    workspace={};start=perf_counter()
    model=solve_vacuum_dressed_mode_blocks(field,partition,coordinate_id='common',candidate_states_per_block=bases,
        solver_options={'resonance_policy':'gdv'},workspace=workspace)
    solve_seconds=perf_counter()-start
    op=GVPT2EffectiveOperator(field,resonance_policy='gdv',workspace=workspace)
    # Original support has degree-three spectator states, independent of the interpolation nodes.
    states=np.asarray(reference.states)
    checks=states[states.sum(axis=1)>2]
    start=perf_counter();diagonal=build_occupation_diagonal(op,validation_states=checks)
    diagonal_setup=perf_counter()-start
    local_h=[]
    for result in model.results:
        h=np.diag(result.deperturbed_cm.astype(complex))
        for block in result.blocks:
            ix=np.asarray(block['indices'],int);h[np.ix_(ix,ix)]=block['hamiltonian_cm']
        local_h.append(h)
    configs=np.array([[r.states.index(tuple(s[i] for i in b)) for b,r in zip(partition.blocks,model.results)] for s in states])
    start=perf_counter();h=np.zeros((len(states),len(states)),complex)
    for b,local in enumerate(local_h):
        other=np.delete(configs,b,axis=1)
        mask=np.all(other[:,None,:]==other[None,:,:],axis=2)
        h+=local[configs[:,b,None],configs[None,:,b]]*mask
    h+=np.diag(diagonal.interblock_energies(states,partition))
    expected=np.diag(reference.deperturbed_cm.astype(complex))
    origin=reference.zero_point_cm-np.sum(reference.frequencies_cm)/2
    for block in reference.blocks:
        ix=np.asarray(block['indices'],int)
        expected[np.ix_(ix,ix)]=block['hamiltonian_cm']-origin*np.eye(len(ix))
    assembly_seconds=perf_counter()-start
    # Keep mode-changing contacts inside one declared group, but evaluate their
    # spectator dependence from the same full effective operator, not its vacuum.
    conditioned=h.copy();labels=np.empty(partition.mode_count,int)
    for label,block in enumerate(partition.blocks):labels[list(block)]=label
    updated=[];start=perf_counter()
    for i,j,kind in _candidate_state_pairs(tuple(map(tuple,states)),int(states.sum(axis=1).max())):
        changed=np.flatnonzero(states[i]!=states[j])
        if len(set(labels[changed]))!=1:continue
        value=op.coupling(tuple(states[i]),tuple(states[j]))
        if value and kind in {'1-1','2-2','1-3'}:
            screening=abs(value)*(np.sqrt(8) if kind=='2-2' and ((2 in states[i])!=(2 in states[j])) else 1.)
            mixing=abs(value)/max(abs(h[i,i]-h[j,j]),op.denominator_tolerance)
            if not (screening>=10. or kind=='1-1' and mixing>=.3):value=0.
        # Preserve the existing weak fundamental closure of the local solver.
        if kind=='1-1' and sum(states[i])==sum(states[j])==1 and h[i,j] and not value:
            continue
        if abs(value-h[i,j])>1e-7:
            updated.append(dict(indices=[int(i),int(j)],changed_modes_one_based=(changed+1).tolist(),
                                correction_cm=float(np.real(value-h[i,j]))))
        conditioned[i,j]=value;conditioned[j,i]=np.conjugate(value)
    conditioning_seconds=perf_counter()-start
    error=abs(h-expected)
    report=dict(partition=partition.as_dict(),selected_states=len(states),local_state_counts=list(map(len,bases)),
        max_selected_hamiltonian_error_cm=float(error.max()),
        conditioned_max_hamiltonian_error_cm=float(abs(conditioned-expected).max()),
        conditioned_max_eigenvalue_error_cm=float(max(abs(np.linalg.eigvalsh(conditioned)-np.linalg.eigvalsh(expected)))),
        spectator_conditioned_edges=updated,conditioning_seconds=conditioning_seconds,
        max_diagonal_error_cm=float(abs(np.diag(h-expected)).max()),
        max_eigenvalue_error_cm=float(max(abs(np.linalg.eigvalsh(h)-np.linalg.eigvalsh(expected)))),
        discrepant_entries=int(np.sum(error>1e-7)),local_solve_seconds=solve_seconds,
        diagonal_setup_seconds=diagonal_setup,selected_assembly_seconds=assembly_seconds,
        independent_occupation_validation_states=len(checks),diagonal_validation_error_cm=diagonal.validation_max_error_cm,
        scope='Selected archived 123-state matrix audit; no global product space or cascade propagation',
        new_electronic_jobs=0,cascade_restarted=False)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(a.output/'selected_hamiltonian.npz',actual_cm=h,conditioned_cm=conditioned,reference_cm=expected,states=states)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
