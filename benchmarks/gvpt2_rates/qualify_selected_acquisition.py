"""Qualify sparse, jointly acquired, resumable parallel transition moments.

Uses an existing field and saved moment reference; launches no electronic jobs.
Molecular paths and worker counts are arguments, not implementation constants.
"""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,SonicGVPT2Result,_modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace,assigned_columns
from matrix_trinity.targeted_polyads import _decode
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM


def load_case(directory):
    a,d=np.load(directory/'field.npz'),np.load(directory/'dipole.npz')
    w,c,q=(a[k] for k in ('frequencies_cm','cubic_cm','semidiagonal_quartic_cm'))
    z3,z4=np.zeros_like(c),np.zeros_like(q)
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,
        np.diag(w/(HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE)),z3,z4,0.,quartic_coverage='semidiagonal')
    raw=json.loads((directory/'ch_comparison/polyads.json').read_text(),object_hook=_decode)['result']
    raw['states']=tuple(map(tuple,raw['states']))
    for k in ('frequencies_cm','deperturbed_cm','energies_cm','fundamentals_cm'):raw[k]=np.asarray(raw[k])
    for k in ('blocks','resonances'):raw[k]=tuple(raw[k])
    result=SonicGVPT2Result(**raw)
    prop=SonicPropertyDerivatives(d['D1'],d['D2'],d['D3_repeated_model'])
    linear=SonicPropertyDerivatives(prop.first,np.zeros_like(prop.second),np.zeros_like(prop.third))
    joint=SonicPropertyDerivatives(*(np.concatenate((x,y),axis=0) for x,y in zip(
        (prop.first,prop.second,prop.third),(linear.first,linear.second,linear.third))))
    return field,result,joint,_modalize_sonic_field(field)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pairs',type=int,default=16);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--start-method',choices=['spawn','fork','forkserver'],default='spawn')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    field,result,prop,modal=load_case(a.case)
    saved=np.load(a.case/'ch_comparison/comparison.npz')
    ix=np.unique(np.linspace(0,len(saved['pairs'])-1,a.pairs).astype(int));pairs=saved['pairs'][ix]
    expected=np.concatenate((saved['moment_orders_au'][ix],saved['linear_moment_orders_au'][ix]),axis=2)
    rows=[];answers=[]
    for workers in [1,a.workers]:
        path=a.output/f'bare-{workers}.npz';start=time.perf_counter()
        with SelectedTransitionWorkspace(result,field,prop,modalized=modal,cache_path=path,
                workers=workers,start_method=a.start_method,source_chunk_size=8) as workspace:
            answer=workspace.moments(pairs,progress=lambda x:print(workers,x,flush=True));answers.append(answer)
            acquired=time.perf_counter()-start
            dense=workspace.moments(pairs,columns=assigned_columns(result))
            difference=float(np.max(abs(answer-expected)))
            np.testing.assert_allclose(answer,expected,atol=2e-12,rtol=2e-10)
            np.testing.assert_allclose(answer,dense,atol=2e-14,rtol=2e-12)
            count=len(workspace.bare)
        start=time.perf_counter()
        with SelectedTransitionWorkspace(result,field,prop,modalized=modal,cache_path=path,
                workers=workers,start_method=a.start_method,source_chunk_size=8) as resumed:
            restored=resumed.moments(pairs)
            np.testing.assert_array_equal(restored,answer)
            if resumed._executor is not None:raise AssertionError('resume started workers despite complete cache')
        rows.append(dict(workers=workers,seconds=acquired,resume_seconds=time.perf_counter()-start,
            max_absolute_moment_error_au=difference,acquired_bare_pairs=count,
            dense_and_sparse_agree=True,resume_avoids_contractions=True))
    np.testing.assert_array_equal(*answers)
    report=dict(pairs=len(pairs),modes=len(result.frequencies_cm),states=len(result.states),comparisons=rows,
        scope='Same molecular field and states as saved serial reference; full and linear dipole surfaces acquired as six property components',
        theoretical_dense_column_bytes_100000_states=100000**2*16,
        sparse_column_storage='One block eigenvector per requested endpoint; isolated endpoints store one coefficient')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
