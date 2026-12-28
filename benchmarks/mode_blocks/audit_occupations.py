"""Audit occupation dependence without propagating the saved cascade.

Reconstruct only its documented primitive q<=3, 3500 cm-1 support. No archived
population is assigned to a reconstructed root without its eigenvector map.
"""
import argparse
import hashlib
from itertools import combinations_with_replacement
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from benzonitrile import load_case
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.mode_blocks import VibrationalModePartition
from matrix_trinity.occupation_diagonal import build_occupation_diagonal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True)
    p.add_argument('--partition',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    field,reference,_,modal=load_case(a.case)
    w=modal[0];n=len(w);zero=np.zeros(n,int);units=np.eye(n,dtype=int)
    op=GVPT2EffectiveOperator(field,resonance_policy='gdv')
    states={tuple(zero),*map(tuple,units)}
    for degree in (2,3):
        for ids in combinations_with_replacement(range(n),degree):
            if sum(w[i] for i in ids)<=3500:
                states.add(tuple(np.bincount(ids,minlength=n)))
    states=np.array(sorted(states,key=lambda s:(sum(s),s)))
    # Independent q=3 and high-occupation checks, not interpolation nodes.
    high=np.flatnonzero(states.sum(axis=1)==3)
    sample=np.unique(np.r_[high[np.linspace(0,len(high)-1,48,dtype=int)],
                              [next(k for k,s in enumerate(states) if s[i]==3)
                               for i in range(n) if 3*w[i]<=3500]])
    t=perf_counter()
    diagonal=build_occupation_diagonal(op,validation_states=states[sample])
    setup=perf_counter()-t
    linear,quadratic=diagonal.linear_cm,diagonal.quadratic_cm
    direct=GVPT2EffectiveOperator(field,resonance_policy='gdv')
    t=perf_counter();exact=np.array([direct.diagonal(tuple(s))-diagonal.origin_cm for s in states[sample]])
    direct_seconds=perf_counter()-t
    t=perf_counter();energies=diagonal.energies(states)
    evaluation=perf_counter()-t
    error=float(max(abs(energies[sample]-exact)))
    np.testing.assert_allclose(energies[sample],exact,atol=1e-7,rtol=0)
    partition=VibrationalModePartition(**json.loads(a.partition.read_text())['partition'])
    labels=np.empty(n,int)
    for b,modes in enumerate(partition.blocks):labels[list(modes)]=b
    cross=quadratic*(labels[:,None]!=labels[None,:])
    omitted=diagonal.interblock_energies(states,partition)
    lookup={tuple(s):i for i,s in enumerate(states)}
    pairs=[]
    for i,s in enumerate(states):
        for m in np.flatnonzero(s):
            lower=s.copy();lower[m]-=1
            if tuple(lower) in lookup:pairs.append((i,lookup[tuple(lower)],int(m)))
    pairs=np.asarray(pairs)
    shifts=omitted[pairs[:,0]]-omitted[pairs[:,1]]
    strongest=sorted([(abs(2*cross[i,j]),i+1,j+1,float(2*cross[i,j]))
                      for i in range(n) for j in range(i+1,n)],reverse=True)[:15]
    report=dict(domain='Reconstructed primitive support, not population-labelled resonant roots',
        primitive_states=len(states),one_quantum_edges=len(pairs),independent_validation_states=len(sample),
        polynomial_max_validation_error_cm=error,coefficient_setup_seconds=setup,
        direct_validation_seconds=direct_seconds,all_state_polynomial_seconds=evaluation,
        coefficient_bytes=linear.nbytes+quadratic.nbytes,
        maximum_omitted_cross_energy_cm=float(max(abs(omitted))),
        maximum_omitted_cross_transition_shift_cm=float(max(abs(shifts))),
        shift_percentiles_cm=dict(zip(['50','90','99','100'],np.percentile(abs(shifts),[50,90,99,100]).tolist())),
        strongest_cross_pairs_one_based=[dict(modes=[i,j],shift_per_quantum_cm=v) for _,i,j,v in strongest],
        scope='Diagonal effective-Hamiltonian occupation dependence only; no rates or resonant-root cascade accuracy inferred',
        interpretation='Retain cheap interblock diagonal occupation terms; merge blocks for important off-diagonal resonances. No fitted molecular shifts.',
        new_electronic_jobs=0,cascade_restarted=False,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
                      (a.case/'field.npz',a.partition,Path(__file__),
                       Path(__file__).resolve().parents[2]/'packages/matrix-trinity/src/matrix_trinity/occupation_diagonal.py')})
    np.savez_compressed(a.output/'occupation_dependence.npz',states=states,linear_cm=linear,quadratic_cm=quadratic,
        cross_quadratic_cm=cross,omitted_cross_energy_cm=omitted,pairs=pairs,cross_transition_shifts_cm=shifts,
        validation_indices=sample,validation_direct_cm=exact)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
