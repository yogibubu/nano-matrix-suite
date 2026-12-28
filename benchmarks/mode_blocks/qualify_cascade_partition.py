"""Organize a finite resonance graph without discarding accepted bridges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from matrix_trinity.mode_blocks import VibrationalModePartition
from verify_cascade_probabilities import reference_columns,model_columns


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','case','internal','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--maximum-group-modes',type=int,default=16)
    p.add_argument('--group-mixing-ratio',type=float,default=.1)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    certificate=json.loads((a.internal/'common_gauge_certificate.json').read_text())
    if not certificate['verified']:raise ValueError('Qualified internal-coordinate transport required')
    z=np.load(a.model/'reference.npz');states=z['states'];n=states.shape[1]
    lookup={tuple(s):i for i,s in enumerate(states)};unit=np.eye(n,dtype=int);d=z['deperturbed_cm']
    if abs(d[lookup[(0,)*n]])>1e-9:raise ValueError('Excitation diagonal must have zero vacuum')
    fundamental=np.array([d[lookup[tuple(s)]] for s in unit]);quad=np.zeros((n,n));unseen=[]
    for i in range(n):
        doubled=lookup.get(tuple(2*unit[i]))
        if doubled is not None:quad[i,i]=(d[doubled]-2*fundamental[i])/2
        else:unseen.append(i)
        for j in range(i):
            pair=lookup.get(tuple(unit[i]+unit[j]))
            if pair is not None:quad[i,j]=quad[j,i]=(d[pair]-fundamental[i]-fundamental[j])/2
    linear=fundamental-np.diag(quad)
    prediction=states@linear+np.einsum('ni,ij,nj->n',states,quad,states)
    error=float(np.max(abs(prediction-d)))
    if error>1e-8:raise ValueError(f'Quadratic bath is not exact on this finite domain: {error}')
    groups=[{i} for i in range(n)];edges=[];active=set()
    for k in range(int(z['block_count'])):
        ix=z[f'indices_{k}'];h=z[f'h_{k}']
        for i,j in np.argwhere(np.tril(abs(h),-1)>1e-12):
            changed=set(np.flatnonzero(states[ix[i]]!=states[ix[j]]).tolist());active|=changed
            ratio=float(abs(h[i,j])/max(abs(h[i,i]-h[j,j]),1e-6))
            edges.append((ratio,float(abs(h[i,j])),tuple(sorted(changed))))
    for ratio,_,changed in sorted(edges,reverse=True):
        if ratio<a.group_mixing_ratio:continue
        touched=[g for g in groups if g&set(changed)];merged=set().union(*touched)
        if len(merged)<=a.maximum_group_modes:
            groups=[g for g in groups if not g&merged]+[merged]
    harmonic=[i for i in unseen if i not in active]
    diagonal=[i for i in range(n) if i not in active and i not in harmonic]
    coupled=[tuple(sorted(g)) for g in groups if g&active]
    partition=VibrationalModePartition(n,tuple(coupled),tuple(diagonal),tuple(harmonic))
    with np.load(a.case.parent/'reference.npz') as sym:partition.validate_symmetry(sym['symmetry_actions'])
    actual,e,mechanics,_,bridges=model_columns(z,partition,bridge_ratio=0.,harmonic_quadratic=np.diag(quad))
    old=reference_columns(z);coefficient_error=float(abs(actual-old).max())
    if mechanics['omitted_edges'] or mechanics['maximum_energy_error_cm']>1e-8 or coefficient_error>1e-8:
        raise ValueError('Grouped representation changes the full finite reference')
    np.savez_compressed(a.output/'occupation_diagonal.npz',linear_cm=linear,quadratic_cm=quad)
    report=dict(partition=partition.as_dict(),mode_numbering='zero based',
        group_sizes=[len(g) for g in coupled],diagonal_modes_one_based=[i+1 for i in diagonal],
        harmonic_self_ladder_modes_one_based=[i+1 for i in harmonic],
        group_rule='Greedy merge by full effective-resonance |V|/|gap| >= declared ratio, subject to maximum group size. All accepted cross-group bridges retained.',
        maximum_group_modes=a.maximum_group_modes,group_mixing_ratio=a.group_mixing_ratio,
        diagonal_domain_max_error_cm=error,mechanics=mechanics,maximum_eigenvector_coefficient_error=coefficient_error,
        intergroup_bridges=len(bridges),independent_groups=False,
        coordinate_model=certificate['coordinate_model'],
        property_rule='Full six-component effective dipole and all mixed property derivatives unchanged; no intergroup property truncation.',
        virtual_dressing='All virtual modes included before grouping; cross-group bath occupation shifts retained exactly.',
        harmonic_scope='Only modes absent from all accepted resonance edges and with no n>=2 state in the finite domain; exact diagonal retained.',
        new_electronic_jobs=0,source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in
            (a.model/'reference.npz',a.internal/'common_gauge_certificate.json',Path(__file__))})
    (a.output/'partition.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
