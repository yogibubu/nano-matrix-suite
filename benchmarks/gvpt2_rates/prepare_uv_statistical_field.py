"""Qualify a frozen occupation-energy field and high-energy native moments.

No rates are extrapolated from a trained cold/hot-band surrogate. The same
acquired force/property tensors are queried at the new integer occupations.
"""
from pathlib import Path
from itertools import combinations
from types import SimpleNamespace
import argparse,json,platform,sys,time
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def setup(directory):
    a=np.load(directory/'field.npz');d=np.load(directory/'dipole.npz');w=a['frequencies_cm'];n=len(w)
    metric_scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    g1=a['metric_first_cm'] if 'metric_first_cm' in a else np.zeros((n,)*3)
    g2=a['metric_second_cm'] if 'metric_second_cm' in a else np.zeros((n,)*4)
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),a['cubic_cm']/CM_PER_HARTREE,
        a['semidiagonal_quartic_cm']/CM_PER_HARTREE,np.diag(w/metric_scale),
        g1/metric_scale,g2/metric_scale,0.,quartic_coverage='semidiagonal')
    z=np.load(directory/'reference.npz')
    result=SimpleNamespace(frequencies_cm=w,states=tuple(map(tuple,z['states'])),
        blocks=tuple(dict(indices=z[f'indices_{i}'],hamiltonian_cm=z[f'h_{i}']) for i in range(int(z['block_count']))))
    prop=SonicPropertyDerivatives(d['D1'],d['D2'],d['D3_repeated_model'])
    return field,prop,result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    out=a.output;out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    field,prop,result=setup(a.inputs);op=GVPT2EffectiveOperator(field);n=len(result.frequencies_cm);unit=np.eye(n,dtype=int)
    saved=out/'quadratic_occupation.npz'
    if not saved.exists():
        zero=op.diagonal((0,)*n);first=np.array([op.diagonal(tuple(e))-zero for e in unit]);X=np.zeros((n,n))
        for i,e in enumerate(unit):X[i,i]=(op.diagonal(tuple(2*e))-zero-2*first[i])/2
        for count,(i,j) in enumerate(combinations(range(n),2)):
            X[i,j]=X[j,i]=(op.diagonal(tuple(unit[i]+unit[j]))-zero-first[i]-first[j])/2
            if count%50==0:
                (out/'progress.json').write_text(json.dumps(dict(phase='extracting complete diagonal operator',mixed_coefficients=count,total=n*(n-1)//2,seconds=time.perf_counter()-start)))
        np.savez_compressed(saved,linear_cm=first-np.diag(X),quadratic_cm=X,origin_cm=zero)
    with np.load(saved) as z:linear=z['linear_cm'];X=z['quadratic_cm'];zero=float(z['origin_cm'])
    rng=np.random.default_rng(20261026);checks=[]
    for energy in (12000.,42000.,53000.):
        for _ in range(8):
            state=np.zeros(n,int)
            while state@result.frequencies_cm<energy:
                i=int(rng.integers(n));state[i]+=1
            exact=op.diagonal(tuple(state))-zero;predicted=float(state@linear+state@X@state)
            checks.append(dict(target_energy_cm=energy,occupation=state.tolist(),exact_diagonal_cm=exact,
                polynomial_diagonal_cm=predicted,error_cm=predicted-exact))
    error=max(abs(x['error_cm']) for x in checks)
    if error>1e-6:raise ValueError('quadratic diagonal does not reproduce the full operator at UV occupations')
    (out/'diagonal_validation.json').write_text(json.dumps(dict(checks=checks,maximum_error_cm=error),indent=2)+'\n')
    print('Diagonal qualified',error,'cm-1',flush=True)
    start_native=time.perf_counter();native=NativeResonantProperty.from_gvpt2(result,field,prop,maximum_work=1000000000)
    initial=[];final=[]
    for record in checks[-2:]:
        state=np.array(record['occupation'])
        for mode in np.flatnonzero((state>0)&(result.frequencies_cm>2800)):
            lower=state.copy();lower[mode]-=1;initial.append(state);final.append(lower)
    moments=native.moments(np.asarray(initial),np.asarray(final))
    np.savez_compressed(out/'UV_pilot_moments.npz',initial=initial,final=final,orders_au=moments)
    (out/'pilot.json').write_text(json.dumps(dict(host=platform.node(),diagonal_validation_max_error_cm=error,
        pilot_pairs=len(initial),native_seconds=time.perf_counter()-start_native,seconds=time.perf_counter()-start,
        scope='Qualification of the frozen diagonal and native bare moments at new occupations; not yet a UV polyad or cascade validation'),indent=2)+'\n')
    print('Native pilot completed',len(initial),time.perf_counter()-start_native,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
