"""Prepare a fixed finite cascade from archived fields, preserving the metric.

No electronic acquisition or fitted correction is performed. Property samples
from a different resonance support are never silently reused.
"""
import argparse
from dataclasses import asdict
import gzip
import hashlib
from itertools import combinations_with_replacement
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2, _modalize_sonic_field
from matrix_trinity.targeted_polyads import _encode, _decode
from verify_cascade_probabilities import reference_columns


def load_field(case):
    with np.load(case/'field.npz') as z:
        w,c,q=(z[k] for k in ('frequencies_cm','cubic_cm','semidiagonal_quartic_cm'))
        scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
        g1=z['metric_first_cm'] if 'metric_first_cm' in z else np.zeros_like(c)
        g2=z['metric_second_cm'] if 'metric_second_cm' in z else np.zeros_like(q)
    return SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,
        np.diag(w/scale),g1/scale,g2/scale,0.,quartic_coverage='semidiagonal')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--maximum-quanta',type=int,default=3)
    parser.add_argument('--cutoff-cm',type=float,default=3500.)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    start=perf_counter();field=load_field(args.case);modal=_modalize_sonic_field(field);w=modal[0]
    states=[]
    for degree in range(args.maximum_quanta+1):
        for modes in combinations_with_replacement(range(len(w)),degree):
            if sum(w[list(modes)])<=args.cutoff_cm:
                states.append(tuple(map(int,np.bincount(modes,minlength=len(w)))))
    states=tuple(sorted(states,key=lambda s:(sum(s),s)))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (args.case/'field.npz',args.case/'dipole.npz',Path(__file__))}
    identity=hashlib.sha256(json.dumps(dict(inputs=hashes,states=states,policy='gdv'),sort_keys=True).encode()).hexdigest()
    metadata=dict(identity=identity,states=len(states),modes=len(w),maximum_quanta=args.maximum_quanta,
        cutoff_cm=args.cutoff_cm,metric_first_norm_cm=float(np.linalg.norm(modal[4])),
        metric_second_norm_cm=float(np.linalg.norm(modal[5])),new_electronic_jobs=0,source_sha256=hashes)
    (args.output/'preparation_status.json').write_text(json.dumps(dict(phase='assembling',**metadata),indent=2)+'\n')
    checkpoint=args.output/'polyads.json.gz'
    if checkpoint.exists():
        saved=json.loads(gzip.decompress(checkpoint.read_bytes()),object_hook=_decode)
        if saved['identity']!=identity:raise ValueError('Changed fixed-model inputs')
        result=saved['result']
    else:
        print('Assembling fixed support',len(states),'states; metric retained',metadata,flush=True)
        solved=solve_sonic_gvpt2(field,candidate_states=states,max_quanta=args.maximum_quanta,
            max_mode_quanta=args.maximum_quanta,max_states=len(states),resonance_policy='gdv',
            _workspace={'modalized':modal})
        result=asdict(solved)
        pending=checkpoint.with_suffix('.pending.gz')
        pending.write_bytes(gzip.compress(json.dumps(dict(identity=identity,result=result),default=_encode).encode()))
        pending.replace(checkpoint)
    arrays={k:np.asarray(result[k]) for k in ('states','frequencies_cm','energies_cm','deperturbed_cm','zero_point_cm')}
    arrays.update(identity=np.array(identity),block_count=np.array(len(result['blocks'])))
    for i,b in enumerate(result['blocks']):
        arrays[f'indices_{i}']=np.asarray(b['indices'],int)
        arrays[f'h_{i}']=np.asarray(b['hamiltonian_cm'],complex)
        arrays[f'c_{i}']=np.asarray(b['eigenvectors'],complex)[:,np.asarray(b['basis_to_root'],int)]
    np.savez_compressed(args.output/'reference.npz',**arrays)
    columns=reference_columns(arrays);states=np.asarray(result['states']);n=len(w)
    carrier=np.flatnonzero((w>=2800)&(w<=3400));lookup={tuple(s):i for i,s in enumerate(states)}
    rows=[lookup[tuple(np.eye(n,dtype=int)[i])] for i in carrier]
    with np.load(args.case/'dipole.npz') as z:weights=np.sum(z['D1'][:,carrier]**2,axis=0)
    population=np.asarray(abs(columns[rows,:]).power(2).T@weights).ravel();population/=population.sum()
    np.savez_compressed(args.output/'preparation.npz',identity=identity,initial_population=population,
        frequency_edges_cm=np.arange(0.,3601.,10.),energies_cm=arrays['energies_cm'])
    metadata.update(phase='prepared',seconds=perf_counter()-start,
        resonance_blocks=len(result['blocks']),largest_polyad=max(len(b['indices']) for b in result['blocks']),
        accepted_resonance_edges=sum(r['decision']=='accepted' for r in result['resonances']),
        initially_populated_states=int(np.sum(population>0)),carrier_modes_one_based=(carrier+1).tolist(),
        initial_mean_energy_cm=float(population@arrays['energies_cm']))
    (args.output/'preparation_status.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
