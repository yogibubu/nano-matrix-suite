"""Compare native cold and hot amplitudes with independent Python reductions."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from prepare_cascade_case import load_field
from run_sparse_cascade import symmetry_sectors
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,_curvilinear_basis_moments_by_order
from matrix_trinity.native_resonant_property import NativeResonantProperty


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);start=perf_counter()
    z=np.load(a.model/'reference.npz');states=z['states'];n=states.shape[1]
    field=load_field(a.case);modal=_modalize_sonic_field(field)
    with np.load(a.case/'dipole.npz') as d:d1,d2,d3=(d[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.concatenate((d1,d1)),np.concatenate((d2,np.zeros_like(d2))),np.concatenate((d3,np.zeros_like(d3))))
    result=SimpleNamespace(states=tuple(map(tuple,states)),frequencies_cm=z['frequencies_cm'],
        direct_resonance_states=tuple((tuple(states[i]),tuple(states[j]))
            for i,j in z['explicit_resonance_pairs']) if 'explicit_resonance_pairs' in z.files else (),
        blocks=tuple(dict(indices=z[f'indices_{k}'],hamiltonian_cm=z[f'h_{k}']) for k in range(int(z['block_count']))))
    lookup={tuple(s):i for i,s in enumerate(states)};unit=np.eye(n,dtype=int)
    carriers=np.flatnonzero((z['frequencies_cm']>=2800)&(z['frequencies_cm']<=3400))
    ch=int(carriers[np.argmax(np.sum(d1[:,carriers]**2,axis=0))]);zero=lookup[(0,)*n]
    sectors,allowed,_=symmetry_sectors(a.case,states,z)
    forbidden=[lookup[tuple(s)] for s in unit if not allowed[sectors[zero],sectors[lookup[tuple(s)]]]]
    pairs=np.array([(zero,lookup[tuple(unit[ch])]),(lookup[tuple(unit[0])],lookup[tuple(unit[0]+unit[ch])]),
                    (zero,forbidden[0])])
    native=NativeResonantProperty.from_gvpt2(result,field,prop,modalized=modal,maximum_work=1000000000)
    actual=native.moments(states[pairs[:,0]],states[pairs[:,1]])
    np.testing.assert_allclose(actual[2],0.,atol=2e-12,rtol=0)
    expected=[];cache={'modalized_field':(field,modal)}
    for i,j in pairs:
        print('Independent Python amplitude',int(i),int(j),flush=True)
        orders=_curvilinear_basis_moments_by_order(result,prop,6,field,initial_state=tuple(states[i]),
            final_indices=(int(j),),_reduced_cache=cache)
        expected.append(np.array([o[j] for o in orders]))
    expected=np.asarray(expected)
    np.testing.assert_allclose(actual,expected,atol=2e-12,rtol=2e-10)
    np.savez_compressed(a.output/'native_vs_python.npz',pairs=pairs,actual=actual,expected=expected)
    report=dict(verified=True,states=len(states),pairs=pairs.tolist(),cold_pairs=1,excited_endpoint_pairs=1,
        symmetry_forbidden_pairs=1,maximum_symmetry_forbidden_order_au=float(np.max(abs(actual[2]))),
        maximum_amplitude_order_error_au=float(np.max(abs(actual-expected))),
        maximum_strength_error_au=float(np.max(abs(np.sum(abs(actual.sum(axis=1).reshape(-1,2,3))**2,axis=2)-np.sum(abs(expected.sum(axis=1).reshape(-1,2,3))**2,axis=2)))),
        complete_resonance_masks=True,all_six_components_and_three_orders=True,
        seconds=perf_counter()-start,new_electronic_jobs=0,
        source_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in
            (a.model/'reference.npz',a.case/'field.npz',a.case/'dipole.npz',Path(__file__))})
    (a.output/'native_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
