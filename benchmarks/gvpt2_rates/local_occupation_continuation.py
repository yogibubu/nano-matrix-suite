"""Certified local occupation saturation with acquired boundary-gap tails.

E(n)=Omega.n+(L-Omega).t(n)+t(n).X.t(n).  Each t_i equals n_i
up to its onset and approaches a finite ceiling C_i smoothly. The gradient
is a convex combination of Omega_i and L_i+2(X.t)_i. A positive lower
bound on the entire box 0<=t<=C therefore certifies global monotonicity.
This is an effective-operator extrapolation model, not an electronic field.
"""
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits


def saturated_occupations(states,onset,width):
    n=np.asarray(states,float);delta=np.maximum(n-onset,0.)
    return np.minimum(n,onset)-width*np.expm1(-delta/width)


def local_energy(states,linear,quadratic,reference,onset,width):
    n=np.asarray(states,float);t=saturated_occupations(n,onset,width)
    return n@reference+t@(linear-reference)+np.einsum('...i,ij,...j->...',t,quadratic,t,optimize=True)


def local_certificate(linear,quadratic,reference,onset,width):
    ceiling=np.asarray(onset)+width
    lower=np.minimum(reference,linear+2*np.minimum(quadratic,0.)@ceiling)
    return dict(positive_global_gradient_certified=bool(np.all(lower>0)),gradient_lower_bounds_cm=lower.tolist())


def choose_local_box(linear,quadratic,reference,retained_states,reserve=.1,roll_fraction=.2):
    if not 0<reserve<1 or not 0<roll_fraction<1:raise ValueError('positive fractional controls required')
    base=np.maximum(np.asarray(retained_states).max(0),1.).astype(float)
    loss=-2*np.minimum(quadratic,0.)@base
    factors=np.divide(linear-reserve*reference,loss,out=np.full_like(loss,np.inf),where=loss>0)
    factor=float(factors.min())
    if not np.isfinite(factor) or factor<=1:raise ValueError('retained box cannot support a positive stable extension')
    ceiling=factor*base;onset=base+(1-roll_fraction)*(ceiling-base);width=ceiling-onset
    return onset,width,dict(expansion_factor=factor,reserve_fraction=reserve,roll_fraction=roll_fraction,retained_maximum_occupations=base.tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--boundary-continuation',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--boundary-cm',type=float,required=True)
    p.add_argument('--reserve',type=float,default=.1);p.add_argument('--roll-fraction',type=float,default=.2)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    start=time.perf_counter();a.output.mkdir(parents=True,exist_ok=True)
    with np.load(a.boundary_continuation) as z:L=z['linear_cm'];X=z['quadratic_cm'];ref=z['reference_frequencies_cm']
    if a.reference.suffix=='.json':
        source=json.loads(a.reference.read_text())['result'];states=np.asarray(source['states']);e=np.asarray(source['energies_cm']);blocks=source['blocks']
    else:
        with np.load(a.reference) as z:
            states=z['states'];e=z['energies_cm'];blocks=[dict(indices=z[f'indices_{i}']) for i in range(int(z['block_count']))]
    retained=e<=a.boundary_cm+100
    for block in blocks:
        ix=np.asarray(block['indices'],int)
        if retained[ix].any():retained[ix]=True
    onset,width,controls=choose_local_box(L,X,ref,states[retained],a.reserve,a.roll_fraction)
    certificate=local_certificate(L,X,ref,onset,width)
    if not certificate['positive_global_gradient_certified']:raise ArithmeticError('positive gradient certificate failed')
    raw=states@L+np.einsum('bi,ij,bj->b',states,X,states,optimize=True)
    continued=local_energy(states,L,X,ref,onset,width)
    np.testing.assert_allclose(continued[retained],raw[retained],rtol=2e-14,atol=1e-8)
    active=np.any(states>onset,axis=1)
    rows=[]
    for center in (8000.,10000.,12000.,14000.,16000.,18000.):
        shell=abs(e-center)<=100
        if not shell.any():continue
        rows.append(dict(energy_cm=center,assigned_shell_states=int(shell.sum()),active_parents_with_same_labels=int((active&shell).sum()),
            maximum_diagonal_change_cm=float(np.max(abs(continued[shell]-raw[shell])))))
    np.savez_compressed(a.output/'continuation.npz',model='local_occupation',reference_frequencies_cm=ref,linear_cm=L,quadratic_cm=X,
        radius_cm=0.,onset_occupations=onset,roll_width_occupations=width)
    report=dict(host=platform.node(),seconds=time.perf_counter()-start,boundary_cm=a.boundary_cm,controls=controls,certificate=certificate,
        onset_occupations=onset.tolist(),roll_width_occupations=width.tolist(),states=len(states),active_parents=int(active.sum()),
        maximum_retained_diagonal_change_cm=float(np.max(abs(continued[retained]-raw[retained]))),windows=rows,
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.reference,a.boundary_continuation,Path(__file__))},
        scope='Diagonal and activation preflight only; assigned eigenvalues, projected moments and cascade observables require separate qualification.')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
