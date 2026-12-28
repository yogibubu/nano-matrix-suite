"""Exact harmonic lattice counts plus correlated anharmonic MC corrections.

The additive and ratio estimators are tested, not assumed to reduce variance.
Exact means exact on the declared frequency lattice; lattice refinement is
reported separately from importance-sampling errors.
"""
from pathlib import Path
import argparse,hashlib,json,platform,time
import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


@njit(cache=True)
def harmonic_counts(integer_frequencies,maximum):
    rho=np.zeros(maximum+1);rho[0]=1.
    for w in integer_frequencies:
        for e in range(w,maximum+1):rho[e]+=rho[e-w]
    return rho


def exact_shells(w,energies,width,step):
    maximum=int(np.ceil((max(energies)+width)/step))
    rho=harmonic_counts(np.rint(w/step).astype(np.int64),maximum)
    grid=np.arange(len(rho))*step
    return np.array([rho[abs(grid-E)<=width/2].sum() for E in energies])


def weighted_shell_counts(energies,weights,centers,widths):
    order=np.argsort(energies);ordered=energies[order]
    cumulative=np.r_[0.,np.cumsum(weights[order])]
    lo=np.searchsorted(ordered,centers-widths/2,side='left')
    hi=np.searchsorted(ordered,centers+widths/2,side='right')
    return cumulative[hi]-cumulative[lo]


def optimized_control(harmonic,anharmonic,pilot_harmonic,pilot_anharmonic,baseline):
    pilot_harmonic=np.asarray(pilot_harmonic);pilot_anharmonic=np.asarray(pilot_anharmonic)
    dh=pilot_harmonic-pilot_harmonic.mean(0);da=pilot_anharmonic-pilot_anharmonic.mean(0)
    denominator=np.sum(dh*dh,axis=0)
    coefficient=np.divide(np.sum(dh*da,axis=0),denominator,out=np.zeros_like(denominator),where=denominator>0)
    return anharmonic+coefficient*(baseline-harmonic),coefficient


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field',type=Path,required=True);p.add_argument('--diagonal',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--compute-host',required=True)
    p.add_argument('--shifted-reference',action='store_true')
    p.add_argument('--boundary-continuation',type=Path)
    p.add_argument('--replicas',type=int,default=64);p.add_argument('--pilot-replicas',type=int,default=64);p.add_argument('--proposals-per-temperature',type=int,default=4000)
    a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    a.output.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    with np.load(a.field) as z:w=z['frequencies_cm']
    physical_w=w.copy();continuation=None;model='raw quadratic occupation'
    with np.load(a.diagonal) as z:L=z['linear_cm'];X=z['quadratic_cm']
    from continued_operators import energies as occupation_energy,read_continuation
    if a.boundary_continuation is not None:
        continuation=read_continuation(a.boundary_continuation,L,X);w=continuation[0]
        model='boundary-anchored local occupation' if len(continuation)==4 else 'boundary-anchored regularized tangent'
    energies=np.array([10000.,20000.,30000.,42000.,53000.]);width=400.
    steps=(2.,1.,.5,.25);exact=np.array([exact_shells(w,energies,width,step) for step in steps])
    targets=np.r_[1000.,3000.,np.arange(5000.,65001.,5000.)]
    beta=np.array([brentq(lambda b:np.sum(w/np.expm1(b*w))-E,1e-6,.1) for E in targets])
    norm=np.array([np.log(-np.expm1(-b*w)).sum() for b in beta])
    reference_specs=[(shift,scale) for shift in np.arange(0.,8001.,1000.) for scale in (1.,3.)] if a.shifted_reference else [(0.,1.)]
    centers=np.array([energies+shift for shift,scale in reference_specs]).T
    widths=np.array([width*scale for shift,scale in reference_specs])
    step=steps[-1];maximum=int(np.ceil((centers.max()+widths.max())/step))
    href=harmonic_counts(np.rint(w/step).astype(np.int64),maximum);hrefgrid=np.arange(len(href))*step
    if np.max(centers+widths/2)*np.max(physical_w/w)>95000:raise ValueError('harmonic reference shell exceeds the bounded physical domain')
    reference_exact=np.array([[href[abs(hrefgrid-center)<=wid/2].sum() for center,wid in zip(row,widths)] for row in centers])
    results=[];reference_results=[]
    for replica in range(a.pilot_replicas+a.replicas):
        rng=np.random.default_rng(20261027+replica);sums=np.zeros((2,len(energies)));reference_sums=np.zeros_like(centers);total=0
        for b in beta:
            n=rng.geometric(-np.expm1(-b*w),size=(a.proposals_per_temperature,len(w)))-1
            eh=n@w;ea=occupation_energy(n,L,X,continuation)
            q=logsumexp(norm[:,None]-beta[:,None]*eh,axis=0)-np.log(len(beta))
            weight=np.exp(-q)*(n@physical_w<=95000)
            for k,E in enumerate(energies):
                sums[0,k]+=weight[abs(eh-E)<=width/2].sum()
                sums[1,k]+=weight[abs(ea-E)<=width/2].sum()
            reference_sums+=weighted_shell_counts(eh,weight,centers,widths)
            total+=len(n)
        results.append(sums/total);reference_results.append(reference_sums/total)
        (a.output/'progress.json').write_text(json.dumps(dict(replicas=replica+1,total=a.pilot_replicas+a.replicas,seconds=time.perf_counter()-start)))
        print('replica',replica+1,'/',a.pilot_replicas+a.replicas,flush=True)
    values=np.array(results);pilot=values[:a.pilot_replicas];evaluation=values[a.pilot_replicas:]
    harm=evaluation[:,0];anh=evaluation[:,1];baseline=exact[-1]
    controlled,coefficient=optimized_control(harm,anh,pilot[:,0],pilot[:,1],baseline)
    references=np.array(reference_results);reference_pilot=references[:a.pilot_replicas]
    dh=reference_pilot-reference_pilot.mean(0);da=pilot[:,1]-pilot[:,1].mean(0)
    denominator=np.sum(dh*dh,axis=0);covariance=np.sum(dh*da[:,:,None],axis=0)
    coefficients=np.divide(covariance,denominator,out=np.zeros_like(covariance),where=denominator>0)
    score=covariance*coefficients;chosen=np.argmax(score,axis=1)
    selected_reference=references[a.pilot_replicas:,np.arange(len(energies)),chosen]
    selected_exact=reference_exact[np.arange(len(energies)),chosen]
    selected_coefficient=coefficients[np.arange(len(energies)),chosen]
    shifted_control=anh+selected_coefficient*(selected_exact-selected_reference)
    additive=baseline+anh-harm
    ratio=baseline*anh/harm
    rows=[]
    for k,E in enumerate(energies):
        row=dict(energy_cm=float(E),shell_width_cm=width,selected_harmonic_reference_shift_cm=float(reference_specs[chosen[k]][0]),selected_harmonic_reference_width_cm=float(widths[chosen[k]]),selected_control_coefficient=float(selected_coefficient[k]),optimized_control_coefficient=float(coefficient[k]),exact_harmonic_count=float(baseline[k]),
            lattice_relative_changes={str(step):float(exact[j,k]/baseline[k]-1) for j,step in enumerate(steps[:-1])},
            harmonic_MC_relative_bias=float(harm[:,k].mean()/baseline[k]-1),
            harmonic_anharmonic_correlation=float(np.corrcoef(harm[:,k],anh[:,k])[0,1]),estimators={})
        for label,v in (('direct_anharmonic',anh),('exact_harmonic_plus_difference',additive),('exact_harmonic_times_ratio',ratio),('independent_pilot_optimized_control',controlled),('independent_pilot_selected_reference',shifted_control)):
            mean=float(v[:,k].mean());sd=float(v[:,k].std(ddof=1))
            row['estimators'][label]=dict(mean=mean,replica_standard_deviation=sd,relative_standard_error_of_mean=sd/np.sqrt(a.replicas)/abs(mean),
                variance_relative_to_direct=float(v[:,k].var(ddof=1)/anh[:,k].var(ddof=1)),negative_replicas=int(np.sum(v[:,k]<0)))
        rows.append(row)
    np.savez_compressed(a.output/'replicas.npz',energy_cm=energies,harmonic_counts=harm,anharmonic_counts=anh,
        additive_counts=additive,ratio_counts=ratio,optimized_counts=controlled,control_coefficients=coefficient,pilot_counts=pilot,reference_counts=references,reference_specs=reference_specs,selected_reference_indices=chosen,selected_reference_control=shifted_control,exact_harmonic_counts=exact,lattice_steps_cm=steps)
    report=dict(input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.field,a.diagonal,*([a.boundary_continuation] if a.boundary_continuation is not None else []),Path(__file__).with_name('continued_operators.py'),Path(__file__).with_name('local_occupation_continuation.py'))},energy_model=model,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),host=platform.node(),seconds=time.perf_counter()-start,rows=rows,replicas=a.replicas,
        shifted_reference=a.shifted_reference,pilot_replicas=a.pilot_replicas,total_proposals=(a.pilot_replicas+a.replicas)*len(beta)*a.proposals_per_temperature,
        scope='Correlated importance-sampling test of density estimators. Fixed bounded quadratic occupation model; not a correction of an assumed IVR dynamics or a UV spectrum validation.',
        new_electronic_jobs=0)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
