"""Compare conditional UV profiles with Williams--Leone's published shifts.

Only collision kinetics are calibrated. Molecular frequencies and dipoles are
unchanged. This is a conditional spectator/statistical test, not validation of
the low-energy resolved aromatic cascade at UV energies.
"""
from pathlib import Path
import argparse,hashlib,json,platform,sys,time,shutil
import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.collisional_energy_transfer import exponential_collision_generator,exponential_detector_population,single_exponential_down_generator
import matrix_trinity.collisional_energy_transfer as collision_module
from continued_operators import energies,read_continuation


def density_of_states(w,linear,X,output,continuation=None):
    saved=output/'density_of_states.npz'
    if saved.exists():
        with np.load(saved) as z:return z['energy_cm'],z['state_mass'],z['effective_sample_size']
    centers=np.arange(0.,60001.,100.);edges=np.r_[centers-50,centers[-1]+50]
    proposal_w=w if continuation is None else continuation[0]
    targets=np.r_[1000.,3000.,np.arange(5000.,60001.,5000.)]
    betas=np.array([brentq(lambda b:np.sum(proposal_w/np.expm1(b*proposal_w))-target,1e-6,.1) for target in targets])
    lognorm=np.array([np.log(-np.expm1(-b*proposal_w)).sum() for b in betas])
    sums=np.zeros(len(centers));squares=sums.copy();total=0;rng=np.random.default_rng(7651026)
    for b in betas:
        for _ in range(4):
            s=rng.geometric(-np.expm1(-b*proposal_w),size=(12500,len(w)))-1
            harmonic=s@w;e=energies(s,linear,X,continuation)
            logq=logsumexp(lognorm[:,None]-betas[:,None]*(s@proposal_w),axis=0)-np.log(len(betas))
            allowed=(harmonic<=95000)&(e>=0)&(e<=60050)
            weight=np.exp(-logq[allowed])
            sums+=np.histogram(e[allowed],edges,weights=weight)[0]
            squares+=np.histogram(e[allowed],edges,weights=weight**2)[0]
            total+=len(s)
    mass=sums/total;mass[0]=1.
    ess=np.divide(sums**2,squares,out=np.zeros_like(sums),where=squares>0)
    np.savez_compressed(saved,energy_cm=centers,state_mass=mass,effective_sample_size=ess,
        harmonic_domain_cm=95000.,proposals=total)
    return centers,mass,ess


def fwhm(grid,y):
    ix=np.flatnonzero(y>=y.max()/2)
    return float(grid[ix[-1]]-grid[ix[0]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','diagonal','profiles','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--continuation',type=Path)
    p.add_argument('--rate-grid-points',type=int,default=31)
    p.add_argument('--collision-model',choices=('single-exponential-down','metropolis'),default='single-exponential-down')
    p.add_argument('--density-reference',type=Path,help='Reuse a DOS with matching field, diagonal energy and continuation identity')
    p.add_argument('--fixed-collision-reference',type=Path,help='Also compare at the preceding fitted parameters, without recalibration')
    p.add_argument('--zero-support-qualification',type=Path)
    p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    if a.rate_grid_points<2:raise ValueError('at least two nonzero collision rates required')
    a.output.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    with np.load(a.inputs/'field.npz') as z:w=z['frequencies_cm']
    with np.load(a.diagonal) as z:linear=z['linear_cm'];X=z['quadratic_cm']
    source=json.loads((a.profiles/'report.json').read_text());records=source['records']
    record_energies=[r['energy_cm'] for r in records]
    if len(record_energies)!=len(set(record_energies)) or not set([0.,10000.,20000.,30000.,42000.,53000.]).issubset(record_energies):
        raise ValueError('complete cold-to-UV profile grid required before collision comparison')
    continuation=read_continuation(a.continuation,linear,X)
    profile_request=json.loads((a.profiles/'request.json').read_text())
    continuation_hash=hashlib.sha256(a.continuation.read_bytes()).hexdigest() if a.continuation else None
    if profile_request.get('continuation_sha256')!=continuation_hash:raise ValueError('DOS and profiles use different energy continuations')
    identity={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
        [a.inputs/'field.npz',a.diagonal,a.profiles/'request.json',Path(__file__),Path(__file__).with_name('continued_operators.py'),Path(__file__).with_name('boundary_anchored_statistical_tail.py'),Path(__file__).with_name('local_occupation_continuation.py')]}
    identity['continuation_sha256']=continuation_hash
    identity['rate_grid_points']=a.rate_grid_points
    identity['collision_model']=a.collision_model
    identity['collision_implementation_sha256']=hashlib.sha256(Path(collision_module.__file__).read_bytes()).hexdigest()
    zero_support=None
    if a.zero_support_qualification:
        zero_support=json.loads(a.zero_support_qualification.read_text())
        if not zero_support.get('qualified') or zero_support['profile_boundary_cm']!=min(e for e in record_energies if e>0):raise ValueError('unqualified low-emission boundary')
        if zero_support['continuation_sha256']!=continuation_hash or zero_support['input_sha256']!=profile_request['input_sha256']:raise ValueError('zero-support certificate has another molecular field')
        identity['zero_support_qualification_sha256']=hashlib.sha256(a.zero_support_qualification.read_bytes()).hexdigest()
    fixed_report=None
    if a.fixed_collision_reference:
        fixed_report=json.loads((a.fixed_collision_reference/'report.json').read_text())
        if fixed_report.get('collision_model','metropolis')!=a.collision_model:raise ValueError('fixed collision reference uses another kernel')
        fixed_request=json.loads((a.fixed_collision_reference/'request.json').read_text())
        for key in (str(a.inputs/'field.npz'),str(a.diagonal),'continuation_sha256'):
            if fixed_request.get(key)!=identity.get(key):raise ValueError('fixed collision reference differs in molecular identity: '+key)
        identity['fixed_collision_reference_sha256']=hashlib.sha256((a.fixed_collision_reference/'report.json').read_bytes()).hexdigest()
        identity['fixed_spectra_sha256']=hashlib.sha256((a.fixed_collision_reference/'comparison.npz').read_bytes()).hexdigest()
    if a.density_reference:
        old_request=json.loads((a.density_reference/'request.json').read_text())
        for key in (str(a.inputs/'field.npz'),str(a.diagonal),'continuation_sha256'):
            if old_request.get(key)!=identity.get(key):raise ValueError('DOS reference differs in molecular energy identity: '+key)
        density_source=a.density_reference/'density_of_states.npz'
        identity['density_reference_sha256']=hashlib.sha256(density_source.read_bytes()).hexdigest()
    saved_request=a.output/'request.json'
    if saved_request.exists() and json.loads(saved_request.read_text())!=identity:raise ValueError('collision/DOS cache identity changed')
    if not saved_request.exists() and (a.output/'density_of_states.npz').exists():raise ValueError('DOS cache lacks qualified identity')
    saved_request.write_text(json.dumps(identity,indent=2)+'\n')
    if a.density_reference and not (a.output/'density_of_states.npz').exists():
        shutil.copy2(density_source,a.output/'density_of_states.npz')
    e,mass,ess=density_of_states(w,linear,X,a.output,continuation)
    with np.load(a.profiles/'E0/packet_0000.npz') as z:gaps=z['gaps_cm'];power=z['power_relative']
    with np.load(a.profiles/'E0/profiles.npz') as z:grid=z['grid_cm']
    edges=np.r_[grid-.25,grid[-1]+.25];x=np.arange(-400.,400.5,.5)
    kernel=np.sinc(x/(10/.8858929414))**2;kernel/=kernel.sum()
    cold=np.array([np.convolve(np.histogram(gaps,edges,weights=row/gaps**3)[0],kernel,'same') for row in power])
    # A common contour width is calibrated to independent cold absorption only.
    widths=np.arange(0.,40.25,.25)
    broad=[gaussian_filter1d(cold[0],width/np.sqrt(8*np.log(2))/.5) if width else cold[0] for width in widths]
    index=int(np.argmin([abs(fwhm(grid,y)-35.) for y in broad]));width=float(widths[index])
    sigma=width/np.sqrt(8*np.log(2))/.5
    broaden=lambda y: gaussian_filter1d(y,sigma,axis=-1) if sigma else y.copy()
    cold=broaden(cold);coldpeak=float(grid[np.argmax(cold[0])])
    energies=[];spectra=[];scales=[]
    for r in records:
        energy=r['energy_cm']
        if not energy:continue
        lowlo,lowhi=r['sampling']['lower_energy_window_cm']
        lower=r['sampling'].get('exact_lower_state_count',mass[(e>lowlo)&(e<lowhi)].sum());upper=mass[abs(e-energy)<=200].sum()
        if not upper:raise ValueError('unresolved upper density of states')
        factor=float(lower/upper)
        with np.load(a.profiles/f'E{energy:g}/profiles.npz') as z:profile=broaden(z['profiles_relative'])*factor
        energies.append(energy);spectra.append(profile);scales.append(factor)
    energies=np.array(energies);spectra=np.array(spectra)
    # Below the qualified profile range no intensity is extrapolated. Its
    # population is reported explicitly for every predicted gate.
    curves=np.array([[np.interp(e,energies,spectra[:,model,k],left=0.,right=0.) for k in range(len(grid))] for model in range(2)])
    initial=np.zeros((len(e),2))
    for i,energy in enumerate((42000.,53000.)):initial[np.argmin(abs(e-energy)),i]=1.
    observed=np.array([25.,45.]);time_gate=6.8e-6
    log_density=np.log(np.maximum(mass,np.finfo(float).tiny))
    p0=initial
    rows=[];fixed_rows=[];arrays=dict(grid_cm=grid,energy_cm=e,cold_absorption=cold)
    for scale in (100.,300.,1000.):
        if a.collision_model=='single-exponential-down':
            G=single_exponential_down_generator(e,log_density,bath_temperature_K=313.,
                downward_scale_cm=scale,collision_frequency_s_inverse=1.)
        else:
            G=exponential_collision_generator(e,log_density,bath_temperature_K=313.,
                mean_proposal_loss_cm=scale,collision_attempt_rate_s_inverse=1.)
        candidates=[]
        for rate in np.r_[0.,np.geomspace(1e4,1e7,a.rate_grid_points)]:
            pop=exponential_detector_population(G*rate,p0,time_gate,2.5e-6)
            measured=curves[0]@pop
            peaks=grid[np.argmax(measured,axis=0)];shift=coldpeak-peaks
            candidates.append((float(np.sum((shift-observed)**2)),rate,shift,pop))
        best=min(candidates,key=lambda x:x[0]);loss,rate,shift,pop=best
        if fixed_report:
            previous=next(row for row in fixed_report['collision_controls'] if row['exponential_scale_cm']==scale)
            fixed_rate=previous.get('fitted_collision_frequency_s_inverse',previous.get('fitted_collision_attempt_rate_s_inverse'))
            with np.load(a.fixed_collision_reference/'comparison.npz') as old:
                controls=[]
                for gate in (6.8,22.6,38.4):
                    fp=exponential_detector_population(G*fixed_rate,p0,gate*1e-6,2.5e-6);fp/=fp.sum(0)
                    new=np.array([curve@fp for curve in curves]);before=old[f'scale{scale:g}_gate{gate:g}_profiles']
                    newnorm=new/new.sum(1)[:,None,:];oldnorm=before/before.sum(1)[:,None,:]
                    controls.append(dict(time_us=gate,redshifts_cm=(coldpeak-grid[np.argmax(new,axis=1)]).tolist(),
                        peak_change_cm=(grid[np.argmax(new,axis=1)]-grid[np.argmax(before,axis=1)]).tolist(),
                        normalized_profile_L1=np.abs(newnorm-oldnorm).sum(1).tolist(),
                        added_power_fraction=((new.sum(1)-before.sum(1))/new.sum(1)).tolist()))
                    arrays[f'fixed_scale{scale:g}_gate{gate:g}_profiles']=new
            fixed_rows.append(dict(exponential_scale_cm=scale,fixed_collision_frequency_s_inverse=fixed_rate,predictions=controls))
        predictions=[]
        for time_us in (6.8,22.6,38.4):
            pop=exponential_detector_population(G*rate,p0,time_us*1e-6,2.5e-6)
            pop/=pop.sum(axis=0)
            profile=np.array([curve@pop for curve in curves])
            peaks=grid[np.argmax(profile,axis=1)]
            predictions.append(dict(time_us=time_us,predicted_peak_cm=peaks.tolist(),
                redshift_from_calculated_cold_cm=(coldpeak-peaks).tolist(),mean_energy_cm=(e@pop).tolist(),
                population_below_profile_domain=pop[e<energies.min()].sum(0).tolist(),
                probability_error=float(abs(pop.sum(0)-1).max())))
            arrays[f'scale{scale:g}_gate{time_us:g}_profiles']=profile
        transfer=[]
        for energy in (42000.,53000.):
            j=int(np.argmin(abs(e-energy)));column=G[:,j].toarray().ravel()*rate;column[j]=0.;down=e<e[j]
            downward_rate=float(column[down].sum())
            transfer.append(dict(energy_cm=energy,accepted_collision_rate_s_inverse=float(column.sum()),
                deactivating_rate_s_inverse=downward_rate,
                mean_deactivating_transfer_cm=float(column[down]@(e[j]-e[down])/downward_rate) if downward_rate else None,
                net_energy_loss_cm_per_microsecond=float(column@(e[j]-e))*1e-6))
        rows.append(dict(exponential_scale_cm=scale,fitted_collision_frequency_s_inverse=float(rate),
            initial_transfer_moments=transfer,
            fit_data='Only the two reported 6.8 microsecond redshifts (25 and 45 cm-1); not an independent validation',
            fitted_redshifts_cm=shift.tolist(),redshift_RMS_cm=float(np.sqrt(loss/2)),predictions=predictions))
    np.savez_compressed(a.output/'comparison.npz',**arrays)
    report=dict(host=platform.node(),seconds=time.perf_counter()-start,source_profiles=str(a.profiles),
        collision_model=a.collision_model,
        low_energy_zero_support=zero_support,
        normalization='RMG/Arkane successive row/column pair normalization; upward probabilities from detailed balance' if a.collision_model=='single-exponential-down' else 'Symmetric exponential proposal with Metropolis acceptance',
        cold_absorption=dict(observed_FWHM_cm=35.,calculated_FWHM_cm=fwhm(grid,cold[0]),
            common_Gaussian_contour_FWHM_cm=width,calculated_peak_cm=coldpeak,observed_main_peaks_cm=[3058.,3065.],
            molecular_frequency_offset_fitted=False),
        experiment=dict(doi='10.1086/175559',argon_pressure_Pa=40.,times_us=[6.8,22.6,38.4],
            assumed_initial_internal_energies_cm=[42000.,53000.],wavelengths_nm=[248.,193.],early_redshifts_cm=[25.,45.],
            late_peak_shifts_quantified_by_authors=False,temporal_response_us=[2.,3.]),
        scope='Conditional statistical spectator model; not a closed UV polyad/cascade validation. Fixed molecular field. Scalar common rotational contour calibrated on cold absorption. Collision fit is phenomenological.',
        detector_model='Causal single-exponential response, assumed time constant 2.5 microseconds within the reported 2--3 microsecond response; exact augmented master equation',
        missing_controls=['detector response-shape sensitivity','UV packet closure and lower-endpoint resonance mixing','sampling/profile-domain convergence','radiative cooling during microsecond gates'],
        density_scope='Independent geometric mixture importance sampling; fixed original harmonic domain <=95000 cm-1',
        continuation=str(a.continuation) if a.continuation else None,
        collision_attempt_rate_grid_points=a.rate_grid_points,
        minimum_DOS_effective_sample_size_above_10000=float(ess[e>=10000].min()),
        conditional_profile_energies_cm=energies.tolist(),lower_to_upper_state_count_factors=scales,
        collision_controls=rows,fixed_reference_controls=fixed_rows,new_electronic_jobs=0)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
