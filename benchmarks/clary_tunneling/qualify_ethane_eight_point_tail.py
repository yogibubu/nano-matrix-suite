"""Finite approved ethane spectral test; no adaptive PES acquisition.

Eight scalar energies on the original PES, in two fixed native SAM profiles.
The resident SMITH inverse, Gaussian regularizer, Hermite fit, DVR quadrature
and spectral counting owners are reused. Production archives are read-only.
"""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
OUT = ROOT/'docs/reports/kinetic_tail_closure_20261101/ethane'
SOURCE = ROOT/'docs/reports/ethane_local_torsion_20261026/original_field_+0.00.npz'


def host_guard():
    if socket.getfqdn() != 'oracle.sns.it':
        if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip() != 'Mac Studio di Vincenzo':
            raise RuntimeError('Verified Mac Studio or Oracle required')


def save(path, value):
    import numpy as np
    def serial(v):
        if isinstance(v,np.ndarray): return v.tolist()
        if isinstance(v,np.generic): return v.item()
        raise TypeError(type(v).__name__)
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,default=serial,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def acquisition():
    host_guard()
    import numpy as np
    from extend_polyatomic_campaign import chemical_chart, MASSES, ETHANE
    from matrix_smith.local_torsion import build_local_torsion_section
    from matrix_smith.frozen_gic_realization import frozen_gic_realization
    from matrix_smith.evaluation import build_gic_b_matrix
    from matrix_dvr.analytic_surface import validate_sample_plan
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM,CM_PER_HARTREE
    from qualify_public_pes import Surface, EH_KCAL, BOHR_ANG
    p=np.load(SOURCE);xyz=p['xyz'];frequencies=p['frequencies_cm']
    selected=np.argsort(np.where(frequencies>0,frequencies,np.inf))[:2]
    if not np.array_equal(selected,[1,2]): raise ValueError('Approved two-mode selection changed')
    plan=json.loads((OUT/'acquisition_plan.json').read_text())
    if plan['status']!='approved' or plan['new_scalar_PES_evaluation_budget']!=8:
        raise ValueError('Explicit eight-point approval required')
    validate_sample_plan(sample_count=8,sample_budget=8)
    rows=json.loads((ETHANE/'path_chemical.json').read_text())['points']
    center=next(r for r in rows if r['arc_A_sqrt_amu']==0.)
    cov=np.asarray(center['tangent'])*np.repeat(np.sqrt(MASSES),3)
    section=build_local_torsion_section(chemical_chart(),xyz,MASSES,fixed_cartesian_covectors=cov[None])
    kscale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE*BOHR_ANG**2
    full=p['vectors']/np.repeat(np.sqrt(MASSES),3)[:,None]*np.sqrt(kscale/abs(frequencies))[None,:]
    b=np.asarray(build_gic_b_matrix(section.definition,coordinates_angstrom=xyz).rows)
    frame_error=float(np.max(abs(b@full-p['coordinate_displacements'])))
    if frame_error>1e-8: raise ValueError('Native coordinate frame differs from acquired source')
    geom=frozen_gic_realization(section.definition,xyz,MASSES,full[:,selected],OUT/'geometry')
    configurations=[]
    for axis in range(2):
        for v in (-3.,-1.5,1.5,3.):
            q=np.zeros(2);q[axis]=v;x,j,_=geom(q)
            if np.max(abs(section.torsion_displacement(x)))>1e-8:
                raise ValueError('Local torsion not held fixed')
            configurations.append(dict(axis=axis,source_mode=int(selected[axis]),q=q,xyz=x,
                inverse_metric_cm=kscale/np.sum(np.repeat(MASSES,3)*j[:,axis]**2),
                held_out=abs(v)==1.5))
    identity=hashlib.sha256(SOURCE.read_bytes()+(OUT/'acquisition_plan.json').read_bytes()).hexdigest()
    path=OUT/'samples.json'
    ledger=json.loads(path.read_text()) if path.exists() else dict(source_fingerprint=identity,
        original_PES_calls=0,samples=[],host=socket.getfqdn(),frame_error=frame_error,
        origin_cm=float(p['electronic_hartree'])*CM_PER_HARTREE,
        source_modes=selected,source_frequencies_cm=frequencies[selected],
        units='cm^-1 relative to acquired electronic saddle energy')
    if ledger['source_fingerprint']!=identity: raise ValueError('Acquisition checkpoint identity changed')
    completed={tuple(r['q']) for r in ledger['samples']}
    pes=None
    for r in configurations:
        if tuple(r['q']) in completed:continue
        if ledger['original_PES_calls']>=8:raise RuntimeError('Approved PES budget exhausted; no retry or automatic point')
        if pes is None:pes=Surface('C2H6H-rev2019')
        ledger['original_PES_calls']+=1;save(path,ledger)
        energy=float(pes(r['xyz']))/EH_KCAL*CM_PER_HARTREE-ledger['origin_cm']
        if not np.isfinite(energy):raise ValueError('Nonfinite acquired energy')
        r.update(energy_cm=energy);ledger['samples'].append(r);save(path,ledger)
        print('ACQUIRED',r['source_mode'],r['q'].tolist(),energy,'held_out',r['held_out'],flush=True)
    if len(ledger['samples'])!=8:raise RuntimeError('Incomplete finite acquisition')
    print('ACQUISITION COMPLETE',flush=True)


def fitted_profiles():
    import numpy as np
    from matrix_dvr.hermite_field import fit_hermite_residual_field
    from matrix_dvr.regularized_modes import regularized_transverse_potential, completed_diagonal_metric
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    p=np.load(SOURCE);data=json.loads((OUT/'samples.json').read_text());profiles=[];diagnostics=[]
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    for axis,mode in enumerate(data['source_modes']):
        w=float(p['hessian'][mode,mode])*CM_PER_HARTREE
        cubic=float(p['cubic'][mode,mode,mode])*CM_PER_HARTREE
        quartic=float(p['quartic'][mode,mode,mode,mode])*CM_PER_HARTREE
        # Source-jet algebra selects the confining parent; held-out energies
        # do not choose a radius or a functional family.
        margin=w-3*cubic*cubic/(8*quartic) if quartic>0 else -1.
        parent='quartic-single-well' if margin>0 else 'protected-gaussian'
        def baseline(q,w=w,c=cubic,f=quartic,parent=parent):
            return regularized_transverse_potential(q,w,c,f,model=parent,damping_radius=3.,wall_height_cm=0.)[0]
        train=sorted([r for r in data['samples'] if r['axis']==axis and not r['held_out']],key=lambda r:r['q'][axis])
        q=np.array([[r['q'][axis]] for r in train]);y=np.array([r['energy_cm'] for r in train])-baseline(q[:,0])
        residual,audit=fit_hermite_residual_field(q,[(0,)],y[None,:,None],lengthscales=[3.],relative_ridge=1e-12,
            zero_jet_orders=[(i,) for i in range(5)])
        def potential(q,base=baseline,res=residual):
            q=np.asarray(q);return base(q)+res.evaluate(q.reshape(-1,1))[:,0].reshape(q.shape)
        metric0=float(p['G'][mode,mode])*scale
        g1=float(p['G1'][mode,mode,mode])*scale
        g2=float(p['G2'][mode,mode,mode,mode])*scale
        def metric(q,w=metric0,a=g1,b=g2):return completed_diagonal_metric(q,w,a,b,damping_radius=3.)[0]
        checks=[dict(q=r['q'][axis],source_cm=r['energy_cm'],error_cm=float(potential(np.array([r['q'][axis]]))[0]-r['energy_cm']))
            for r in data['samples'] if r['axis']==axis and r['held_out']]
        scan=np.linspace(-12,12,2401);v=potential(scan)
        if np.min(v)<-1e-6: raise ValueError('Fitted profile has a lower remote well')
        diagnostics.append(dict(source_mode=mode,frequency_cm=w,cubic_cm=cubic,quartic_cm=quartic,
            metric_zero_cm=metric0,metric_first_cm=g1,metric_second_cm=g2,
            residual=residual.to_dict(),training=audit,held_out=checks,
            maximum_held_out_error_cm=max(abs(r['error_cm']) for r in checks),
            parent=parent,unique_minimum_margin_cm=margin,
            radius=3.,lengthscale=3.,reference_jet_preserved_through=4))
        profiles.append((potential,metric))
    save(OUT/'fit.json',dict(profiles=diagnostics,held_out_used_in_fit=False,
        maximum_held_out_error_cm=max(r['maximum_held_out_error_cm'] for r in diagnostics),
        fit_source='source-certified confining QFF (protected Gaussian otherwise) plus zero-four-jet Gaussian Hermite residual',
        asymptotic_parent='source-certified confining parent; not a dissociation spectrum',
        independent_reference_scope='conditional one-mode spectra fitted to original-PES samples, source metric jets retained'))
    return profiles,diagnostics


def spectra():
    host_guard()
    import numpy as np
    from scipy.linalg import eigh
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    profiles,diags=fitted_profiles()
    if max(r['maximum_held_out_error_cm'] for r in diags)>10.:
        raise ValueError('Independent profile energy gate exceeds 10 cm^-1; no new points authorized')
    beta=1.438776877/np.array([200.,250.,300.,400.,500.,600.,800.,1000.]);all_levels=[]
    for axis,(potential,metric) in enumerate(profiles):
        controls=[]
        for half,basis in ((7.,100),(7.,140),(9.,140),(9.,180)):
            path=OUT/f'spectrum_mode{axis+1}_L{half:g}_N{basis}.npz'
            if path.exists():r=np.load(path);energies=r['energies_cm']
            else:
                rule=sine_product_quadrature([[-half,half]],[basis],[2*basis+12])
                q=rule['points'][:,0];B=rule['values'];D=-rule['momenta'][:,0,:].imag
                H=(D.T*(metric(q)/2))@D+(B.T*potential(q))@B
                energies=eigh(H,eigvals_only=True,check_finite=False)
                np.savez_compressed(path,energies_cm=energies,half_width=half,basis=basis)
            levels=energies-energies[0];logq=np.log(np.exp(-beta[:,None]*levels).sum(axis=1))
            controls.append(dict(half_width=half,basis=basis,log_partition=logq,first_levels_cm=levels[:16]))
        all_levels.append(levels[:65])
        save(OUT/f'spectral_control_mode{axis+1}.json',dict(controls=controls,
            maximum_partition_resolution_change=float(max(abs(np.expm1(controls[1]['log_partition']-controls[0]['log_partition'])))),
            maximum_partition_box_change=float(max(abs(np.expm1(controls[3]['log_partition']-controls[1]['log_partition'])))),
            source_PES_calls_for_quadrature=0))
        print('SPECTRUM',axis,levels[:8],flush=True)
    np.savez_compressed(OUT/'independent_levels.npz',levels_cm=np.asarray(all_levels),temperatures_K=1.438776877/beta)
    save(OUT/'spectra_summary.json',dict(temperatures_K=1.438776877/beta,
        levels_cm=all_levels,original_PES_calls=json.loads((OUT/'samples.json').read_text())['original_PES_calls'],new_IRC_points=0,new_electronic_points=0))


def support():
    """Thermal probability outside the acquired interval, from saved profiles."""
    host_guard()
    import numpy as np
    from scipy.linalg import eigh
    from scipy.special import roots_legendre
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    profiles,_=fitted_profiles();rows=[]
    beta=1.438776877/np.array([200.,250.,300.,400.,500.,600.,800.,1000.])
    for i,(potential,metric) in enumerate(profiles):
        rule=sine_product_quadrature([[-9.,9.]],[180],[372])
        q=rule['points'][:,0];B=rule['values'];D=-rule['momenta'][:,0,:].imag
        energies,U=eigh((D.T*(metric(q)/2))@D+(B.T*potential(q))@B,check_finite=False)
        old=np.load(OUT/f'spectrum_mode{i+1}_L9_N180.npz')['energies_cm']
        if max(abs(energies-old))>1e-8:raise ValueError('Saved spectral operator changed')
        exterior=np.zeros(len(energies));normal=np.zeros(len(energies));momenta=np.arange(1,181)*np.pi/18
        for lo,hi in ((-9.,-3.),(-3.,3.),(3.,9.)):
            x,w=roots_legendre(600);x=(hi+lo)/2+x*(hi-lo)/2;w*=((hi-lo)/2)
            psi=(np.sin((x[:,None]+9)*momenta[None,:])/3)@U
            integral=(w[:,None]*psi**2).sum(axis=0);normal+=integral
            if lo!=-3.:exterior+=integral
        if max(abs(normal-1))>1e-9:raise ValueError('Saved-state normalization failed')
        weights=np.exp(-beta[:,None]*(energies-energies[0]))
        rows.append(dict(mode=i+1,thermal_probability_outside_sampled_interval=weights@exterior/weights.sum(axis=1),
            maximum_normalization_error=float(max(abs(normal-1)))))
    save(OUT/'sampled_domain_support.json',dict(temperatures_K=1.438776877/beta,modes=rows,
        interval=[-3.,3.],source_PES_calls=0,
        interpretation='probability coverage of fitted reference, not a bound on unobserved original-PES errors'))


def rates(replacement_count=None, output_name="rates.json", joint_pair=None, joint_pair_levels=None):
    host_guard()
    import numpy as np
    from dataclasses import replace
    from scipy.special import logsumexp
    from matrix_kinetics.rates import HC_OVER_KB_CM_K,C_CM_S
    from matrix_trinity.statistical_partition import matched_occupation_partition
    from matrix_trinity.spectral_tail import anchor_mode_spectra,spectral_matched_tail_factors
    source=ROOT/'ethane_kinetic_source'
    d,_,_=pickle.loads((source/'prepared_inputs.pickle').read_bytes())['inputs']
    T=d['T'];beta=HC_OVER_KB_CM_K/T
    directory=ROOT/'docs/reports/ethane_adiabatic_lam_sam_20261027/selected_SAM'
    shift=json.loads((directory/'model_b121_g4096.json').read_text())
    rnew=np.load(directory/'path_levels_b121_g4096.npz')['reactant_levels_cm']
    rold=np.load(ROOT/'docs/reports/ethane_local_torsion_rates_20261026/reactant_torsion.npz')['levels_cm']
    logq=logsumexp(-beta[:,None]*rnew,axis=1)-logsumexp(-beta[:,None]*rold,axis=1)
    model=replace(d['model'],zero_point_cm=d['model'].zero_point_cm+shift['TS_LAM_ground_change_cm'])
    matched=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=d['maximum'])
    records=sorted((source/'thermal').glob('channel_*.npz'))
    old=json.loads((source/'thermal/rates.json').read_text())
    if len(records)!=old['completed_LAM_channels']:raise ValueError('Incomplete saved torsional channel set')
    thermal=sum(np.load(p)['thermal'] for p in records)/3.
    rot=logsumexp(np.log(d['rotation_weights'])[None,:]-beta[:,None]*d['rotation_energy'],axis=1)
    factor=C_CM_S*np.exp(d['logvolume']+rot-d['logden']-logq-beta*(d['origin']+shift['reactant_LAM_ground_change_cm']))
    lookup={tuple(n):i for i,n in enumerate(d['states'])};ids=[lookup[tuple(n)] for n in matched['tail_anchor_states']]
    oldproducts=np.array([np.expm1(-np.log(-np.expm1(-beta[:,None]*g[np.isfinite(g)])).sum(axis=1))
        for g in matched['tail_frequencies_cm']])
    finite=np.einsum('ls,smt->lmt',d['weights'],thermal)
    oldtail=np.einsum('amt,at->mt',thermal[ids],oldproducts)
    original=(finite+oldtail[None])*factor
    reproduced=original.mean(axis=0)/np.asarray(old['rates'])-1
    if np.max(abs(reproduced))>1e-9:raise ValueError('Saved complete molecular rate not reproduced')
    raw=np.load(OUT/'independent_levels.npz')['levels_cm']
    count=raw.shape[0] if replacement_count is None else int(replacement_count)
    raw=raw[:count]
    selected=list(range(count))
    anchored=anchor_mode_spectra(raw,model.fundamentals_cm[:count],np.diag(model.x_matrix_cm)[:count])['levels_cm']
    n=np.arange(raw.shape[1]);L=model.fundamentals_cm[:,None]*n;L[:count]=anchored
    if joint_pair is None:
        result=spectral_matched_tail_factors(model,matched,L,inverse_temperatures=beta,replacement_modes=selected)
    else:
        from matrix_trinity.joint_spectral_tail import joint_spectral_tail_factors
        result=joint_spectral_tail_factors(model,matched,L,inverse_temperatures=beta,replacement_modes=selected,pair=joint_pair,pair_levels_cm=joint_pair_levels)
    newtail=np.einsum('amt,at->mt',thermal[ids],result['residual_products'])
    updated=(finite+newtail[None])*factor
    shorter=spectral_matched_tail_factors(model,matched,L[:,:49],inverse_temperatures=beta,replacement_modes=selected)
    shorttail=np.einsum('amt,at->mt',thermal[ids],shorter['residual_products'])
    conditional=[]
    for i,levels in enumerate(raw):
        exact=np.exp(-beta[:,None]*levels).sum(axis=1)
        gap=levels[2]-levels[1]
        completed=np.exp(-beta[:,None]*levels[:3]).sum(axis=1)+np.exp(-beta*levels[2])/np.expm1(beta*gap)
        harmonic=1/(-np.expm1(-beta*levels[1]))
        conditional.append(dict(mode=i+1,variational_partition=exact,last_gap_partition=completed,
            last_gap_error_percent=100*(completed/exact-1),harmonic_error_percent=100*(harmonic/exact-1)))
    joint_exact=np.prod([r['variational_partition'] for r in conditional],axis=0)
    joint_last=np.prod([r['last_gap_partition'] for r in conditional],axis=0)
    output=dict(schema='matrix.ethane.eight_point_spectral_control.v1',host=socket.getfqdn(),
        temperatures_K=T,names=['SCTST+SCT'],original_PES_calls=json.loads((OUT/'samples.json').read_text())['original_PES_calls'],source_modes=list(range(1,count+1)),
        baseline_rates=original.mean(axis=0),spectral_rates=updated.mean(axis=0),
        relative_rate_change=updated.mean(axis=0)/original.mean(axis=0)-1,
        baseline_reproduction_relative_error=reproduced,
        baseline_tail_fraction=oldtail*factor/original.mean(axis=0),
        spectral_tail_fraction=newtail*factor/updated.mean(axis=0),
        spectral_table_remainder=result['maximum_relative_table_completion'],
        levels_48_to_64_relative_rate_change=(newtail-shorttail)*factor/updated.mean(axis=0),
        conditional_spectral_controls=conditional,
        joint_separable_last_gap_error_percent=100*(joint_last/joint_exact-1),
        low_HDC_ground_fundamentals_overtones_preserved=True,
        unselected_modes=f'{len(model.fundamentals_cm)-count} native geometric cones retained exactly',
        transverse_added_quanta_cross_terms='same anchor couplings as baseline; no new all-quanta cross model',
        reference='independent conditional variational spectra from held-out-validated original-PES profile fits; source kinetic metric jets',
        validation_scope=f'{count} selected SAM profiles, not a complete 19-mode variational spectrum',
        finite_WL_measure_and_transmissions_unchanged=True,LAM_and_rotational_convolution_unchanged=True,
        model_accuracy_claim='conditional spectral and molecular completion sensitivity, not full-dimensional exact kinetics',
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [SOURCE,OUT/'samples.json',OUT/'fit.json',OUT/'independent_levels.npz',
             Path(__file__),ROOT/'packages/matrix-trinity/src/matrix_trinity/spectral_tail.py',
             source/'prepared_inputs.pickle',*records]})
    if joint_pair is not None:
        output.update(joint_pair=joint_pair,joint_pair_levels_cm=joint_pair_levels,
            joint_boundary_spacings_cm=result['joint_boundary_spacings_cm'],
            joint_table_completion_fraction=result['joint_table_completion_fraction'])
        output.pop('levels_48_to_64_relative_rate_change',None)
        output['transverse_added_quanta_cross_terms']='selected joint spectrum, common local pair coupling removed before HDC matching; all other mixed terms unchanged'
    save(OUT/output_name,output)
    print('MOLECULAR CHANGE PERCENT',100*output['relative_rate_change'],flush=True)
    print('TWO-MODE PARTITION ERROR PERCENT',output['joint_separable_last_gap_error_percent'],flush=True)


def figure():
    host_guard()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    profiles,diagnostics=fitted_profiles()
    samples=json.loads((OUT/'samples.json').read_text());data=json.loads((OUT/'rates.json').read_text())
    raw=np.load(OUT/'independent_levels.npz')['levels_cm'];T=np.array(data['temperatures_K'])
    colors=['#277da8','#cc713d']
    with plt.rc_context({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','pdf.fonttype':42}):
        fig,ax=plt.subplots(2,2,figsize=(7.1,5.5),layout='constrained')
        q=np.linspace(-3,3,401)
        for i,(potential,_) in enumerate(profiles):
            c=colors[i];ax[0,0].plot(q,potential(q),color=c,label=f'Mode {i+1}')
            for held in (False,True):
                r=[r for r in samples['samples'] if r['axis']==i and r['held_out']==held]
                ax[0,0].scatter([r['q'][i] for r in r],[r['energy_cm'] for r in r],s=27,
                    facecolor='white' if held else c,edgecolor=c,zorder=3)
            n=np.arange(9);gap=raw[i,2]-raw[i,1]
            frozen=np.r_[raw[i,:3],raw[i,2]+gap*np.arange(1,7)]
            ax[0,1].plot(n,raw[i,:9],'-o',color=c,ms=3,label=f'Mode {i+1}: variational')
            ax[0,1].plot(n,frozen,'--',color=c,lw=1,label=f'Mode {i+1}: fixed final gap')
            ax[1,0].plot(T,data['conditional_spectral_controls'][i]['last_gap_error_percent'],color=c,lw=1.5,label=f'Mode {i+1}')
        ax[0,0].set(title='(a) Original-PES profile checks',xlabel='Dimensionless internal displacement',ylabel='Potential / cm$^{-1}$')
        ax[0,0].legend(frameon=False,fontsize=8)
        ax[0,1].set(title='(b) Conditional excitation spectra',xlabel='Occupation number',ylabel='Excitation / cm$^{-1}$')
        ax[0,1].legend(frameon=False,fontsize=7)
        ax[1,0].plot(T,data['joint_separable_last_gap_error_percent'],color='#333333',lw=1.8,label='Two-profile product')
        ax[1,0].set(title='(c) Fixed-gap completion error',xlabel='Temperature / K',ylabel='Partition error / %')
        ax[1,0].legend(frameon=False,fontsize=8)
        ax[1,1].plot(T,100*np.array(data['relative_rate_change'])[0],'-o',color='#367e69',ms=4)
        ax[1,1].axhline(0,color='#999999',lw=.7)
        ax[1,1].set(title='(d) Complete molecular rate',xlabel='Temperature / K',ylabel='Spectral replacement change / %')
        fig.savefig(OUT/'ethane_spectral_control.pdf');fig.savefig(OUT/'ethane_spectral_control.png',dpi=220);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['acquire','spectra','support','rates','figure']);args=parser.parse_args()
    {'acquire':acquisition,'spectra':spectra,'rates':rates,'support':support,'figure':figure}[args.stage]()
