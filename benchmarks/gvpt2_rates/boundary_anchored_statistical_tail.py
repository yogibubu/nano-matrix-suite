"""Boundary transition-gap reference and monotone radial tangent continuation.

This is a statistical energy continuation, not a new electronic force field.
It preserves the quadratic energy inside the declared reference radius and
removes its radial quadratic growth outside. A conservative analytic gradient
bound must be positive before the continuation is accepted.
"""
import argparse,hashlib,json,platform,sys,time
from pathlib import Path
from itertools import combinations_with_replacement
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]


def boundary_frequencies(states,energies,population):
    """Occupation-weighted assigned E(n)-E(n-e_i), with no negative-gap clipping."""
    states=np.asarray(states,int);lookup={tuple(n):i for i,n in enumerate(states)}
    sums=np.zeros(states.shape[1]);mass=np.zeros_like(sums);minimum=np.full_like(sums,np.inf)
    for n,e,p in zip(states,energies,population):
        if p<=0:continue
        for i in np.flatnonzero(n):
            lower=n.copy();lower[i]-=1;index=lookup.get(tuple(lower))
            if index is None:raise ValueError('missing boundary lower endpoint')
            gap=e-energies[index]
            if gap<=0:raise ValueError('nonpositive assigned boundary gap; resolve state assignment before continuation')
            weight=p*n[i];sums[i]+=weight*gap;mass[i]+=weight;minimum[i]=min(minimum[i],gap)
    if np.any(mass==0):raise ValueError('boundary does not constrain every reference mode')
    return sums/mass,minimum



def mode_boundary_frequencies(states,energies,boundary,width=100.):
    states=np.asarray(states,int);lookup={tuple(n):i for i,n in enumerate(states)}
    means=[];minimum=[];windows=[]
    for mode in range(states.shape[1]):
        candidates=np.flatnonzero((states[:,mode]>0)&(energies<=boundary+width))
        if not len(candidates):raise ValueError('no acquired occupation for reference mode')
        edge=min(boundary,float(energies[candidates].max()))
        chosen=candidates[abs(energies[candidates]-edge)<=width];gaps=[];weights=[]
        for index in chosen:
            lower=states[index].copy();lower[mode]-=1;other=lookup.get(tuple(lower))
            if other is None:raise ValueError('missing boundary lower endpoint')
            gaps.append(energies[index]-energies[other]);weights.append(states[index,mode])
        if min(gaps)<=0:raise ValueError('nonpositive boundary gap')
        means.append(np.average(gaps,weights=weights));minimum.append(min(gaps))
        windows.append(dict(mode_zero_based=mode,center_cm=edge,half_width_cm=width,sources=len(chosen)))
    return np.array(means),np.array(minimum),windows


def continued_energy(states,linear,quadratic,reference,radius):
    states=np.asarray(states,float);R=states@reference
    s=np.minimum(1.,np.divide(radius,R,out=np.ones_like(R),where=R>0))
    Q=np.einsum('...i,ij,...j->...',states,quadratic,states)
    return states@linear+(2*s-s*s)*Q


def monotonicity_certificate(linear,quadratic,reference,radius):
    """Positive bound certifies every partial derivative on n_i>=0 globally.

    For R>=radius, the gradient is a convex combination of the boundary
    and asymptotic gradients along a ray. Bound both over the simplex
    u_i=reference_i*n_i/R using extrema of the scaled quadratic tensor.
    """
    A=quadratic/reference[:,None]/reference[None,:];ell=linear/reference
    boundary=ell+2*radius*np.minimum(A.min(1),0.)
    infinity=ell+2*radius*np.array([(A[i,:,None]+A[i,None,:]-A).min() for i in range(len(reference))])
    bound=reference*np.minimum(boundary,infinity)
    return dict(positive_global_gradient_certified=bool(np.all(bound>0)),gradient_lower_bounds_cm=bound.tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field',type=Path);p.add_argument('--dipole',type=Path)
    p.add_argument('--frozen-inputs',type=Path);p.add_argument('--quadratic',type=Path)
    p.add_argument('--reference-directory',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode-specific-boundary',action='store_true')
    p.add_argument('--boundary-cm',type=float,default=14000.);p.add_argument('--compute-host',required=True)
    a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    from run_prepared_molecular_cascade import prepare
    from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
    start=time.perf_counter();a.output.mkdir(parents=True,exist_ok=True)
    if a.frozen_inputs is None:
        gv,field,_,_,_=prepare(a.field,a.dipole,17500.,14,6500,a.reference_directory)
        states=np.asarray(gv.states);e=np.asarray(gv.energies_cm)
    else:
        from types import SimpleNamespace
        with np.load(a.frozen_inputs/'reference.npz') as z:
            gv=SimpleNamespace(states=z['states'],energies_cm=z['energies_cm'],deperturbed_cm=z['deperturbed_cm'],frequencies_cm=z['frequencies_cm'],blocks=[dict(indices=z[f'indices_{i}']) for i in range(int(z['block_count']))])
        states=np.asarray(gv.states);e=np.asarray(gv.energies_cm)
    population=(abs(e-a.boundary_cm)<=100).astype(float);population/=population.sum()
    windows=None
    if a.mode_specific_boundary:reference,minimum,windows=mode_boundary_frequencies(states,e,a.boundary_cm)
    else:reference,minimum=boundary_frequencies(states,e,population)
    # Retain every parent in a populated low-energy eigenvector, including
    # resonance partners whose diagonal energy can be above the boundary.
    retained=e<=a.boundary_cm+100
    for b in gv.blocks:
        ix=np.asarray(b['indices'])
        if np.any(retained[ix]):retained[ix]=True
    radius=float(np.max(states[retained]@reference))
    if a.quadratic is not None:
        with np.load(a.quadratic) as z:L=z['linear_cm'];X=z['quadratic_cm']
    else:
        op=GVPT2EffectiveOperator(field) if a.frozen_inputs is None else None;unit=np.eye(len(reference),dtype=int);zero=op.diagonal(tuple(np.zeros(len(reference),int)))
        first=np.array([op.diagonal(tuple(n))-zero for n in unit]);X=np.zeros((len(reference),)*2)
        for i,n in enumerate(unit):X[i,i]=(op.diagonal(tuple(2*n))-zero-2*first[i])/2
        for i in range(len(reference)):
            for j in range(i):X[i,j]=X[j,i]=(op.diagonal(tuple(unit[i]+unit[j]))-zero-first[i]-first[j])/2
        L=first-np.diag(X)
    diagonal=states@L+np.einsum('bi,ij,bj->b',states,X,states)
    diagonal_error=float(np.max(abs(diagonal-np.asarray(gv.deperturbed_cm))))
    if diagonal_error>1e-6:raise ValueError('quadratic model does not reproduce acquired deperturbed energies')
    certificate=monotonicity_certificate(L,X,reference,radius)
    # Wider diagonal support diagnoses an 18k preparation without acquiring rates.
    if len(reference)<=6:
        products=[(0,)*len(reference)]
        for degree in range(1,19):
            for indices in combinations_with_replacement(range(len(reference)),degree):
                n=np.bincount(indices,minlength=len(reference))
                if n@gv.frequencies_cm<=25000:products.append(tuple(n))
        products=np.asarray(products);raw=products@L+np.einsum('bi,ij,bj->b',products,X,products)
        regular=continued_energy(products,L,X,reference,radius)
        rows=[]
        for target in (14000.,16000.,18000.):
            keep=abs(raw-target)<=100
            rows.append(dict(energy_cm=target,diagonal_shell_states=int(keep.sum()),
                maximum_required_harmonic_energy_cm=float(np.max(products[keep]@gv.frequencies_cm)),
                required_maximum_total_quanta=int(products[keep].sum(1).max())))
    else:
        products=states;raw=products@L+np.einsum('bi,ij,bj->b',products,X,products)
        regular=continued_energy(products,L,X,reference,radius);rows=[]
    unchanged=products@reference<=radius
    np.testing.assert_allclose(regular[unchanged],raw[unchanged],rtol=2e-14,atol=1e-8)
    np.savez_compressed(a.output/'continuation.npz',reference_frequencies_cm=reference,linear_cm=L,quadratic_cm=X,radius_cm=radius)
    input_paths=[a.field,a.dipole,a.reference_directory/'polyads.json'] if a.frozen_inputs is None else [a.frozen_inputs/'field.npz',a.frozen_inputs/'reference.npz',a.quadratic]
    report=dict(input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),maximum_reference_diagonal_error_cm=diagonal_error,host=platform.node(),seconds=time.perf_counter()-start,boundary_cm=a.boundary_cm,
        mode_boundary_windows=windows,effective_frequencies_cm=reference.tolist(),minimum_assigned_boundary_gaps_cm=minimum.tolist(),radius_cm=radius,
        certificate=certificate,diagonal_support_diagnostic=rows,states_examined=len(products),new_rate_acquisitions=0,
        scope='Occupation-weighted actual assigned boundary gaps; C1 radial tangent regularization of the quadratic diagonal only. Not a new UV spectrum, not a continuation of native transition moments, not a dissociation model.')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    if not certificate['positive_global_gradient_certified']:raise ArithmeticError('continuation not accepted: analytic monotonicity certificate failed')


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
