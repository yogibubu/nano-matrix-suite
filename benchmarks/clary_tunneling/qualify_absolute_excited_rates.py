"""Absolute-error and excited-channel qualification, without reference tuning.

The isolated-diatomic dense grids use only a validated analytic function via
registered KeyMaker owner. No new electronic jobs, no remote calculations.
A failed qualification is retained as data; invalid saddle channels are not
clipped, deleted, or replaced by a purportedly qualified molecular rate.
"""
import json
import time
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import logsumexp
from scipy.constants import atomic_mass, h, k
from bkmp3_matched_rates import (
    BKMP3,
    CM_PER_HARTREE,
    C_CM_S,
    HC_OVER_KB_CM_K,
    MASS_H,
    PUBLISHED,
    PchipInterpolator,
    PrimitiveReparametrization,
    REPORT,
    SOURCE_SHA256,
    field_in_chart,
    integrate_rates,
    json_value,
    kinetic_scale_cm,
    local_coefficients,
    metric,
    solve,
    transverse_spectra,
)
from matrix_dvr.analytic_surface import run_analytic_surface_request


def log_reactant_partition(levels_cm, temperatures_K, reduced_mass_amu):
    levels=np.asarray(levels_cm,float);T=np.asarray(temperatures_K,float)
    if levels.ndim!=1 or len(levels)==0 or np.any(np.diff(levels)<=0) or not np.all(np.isfinite(levels)):
        raise ValueError('ordered finite molecular levels required')
    if np.any(T<=0) or not np.all(np.isfinite(T)) or reduced_mass_amu<=0:
        raise ValueError('positive temperatures and relative translational mass required')
    beta=HC_OVER_KB_CM_K/T
    vib=logsumexp(-beta[:,None]*levels,axis=1)
    tr=.5*np.log(2*np.pi*reduced_mass_amu*atomic_mass*k*T)-np.log(h)-np.log(100.)
    return vib,tr


def unitarity_tail_bound(levels_cm, first_omitted, T, log_vib, log_tr):
    """Bound for omitted INCOMING bound channels, not TS transverse labels.

    Assumes total reactive probability per incoming channel <=1. The finite
    supplied bound-state list must contain the channels being bounded. This
    does not bound unrepresented continuum or an unqualified channel mapping.
    """
    if not 0<=first_omitted<=len(levels_cm):raise ValueError('invalid incoming truncation')
    beta=HC_OVER_KB_CM_K/np.asarray(T)
    weights=np.sum(np.exp(-beta[:,None]*np.asarray(levels_cm)[None,first_omitted:]),axis=1)
    return C_CM_S/beta*np.exp(-log_vib-log_tr)*weights


def local_channel_rejections(A,B,C):
    reasons=[]
    if B<=0:reasons.append('nonpositive saddle action slope')
    if C<=0:reasons.append('unsupported central action curvature')
    return reasons


def isolated_spectra(pes):
    out=REPORT/'absolute_excited';out.mkdir(exist_ok=True)
    # Frozen finite analytic-PES acquisition: 321 points, including 160 holdouts.
    # Grid convergence NEVER changes this acquisition or evaluates the PES.
    r=.55+(8.-.55)*(1-np.cos(np.pi*np.arange(321)/320))/2
    _,minimum=pes.minimum()
    values=np.array([(pes([x,30.])-minimum)*CM_PER_HARTREE for x in r])
    axis=np.linspace(.55,8.,8003)
    request=dict(schema='matrix.dvr.analytic_surface_request.v1',sample_budget=321,
        training_coordinates=r.tolist(),energies_cm=values.tolist(),validation_indices=list(range(1,320,2)),
        degree=80,family='chebyshev',max_validation_error_cm=.01,
        grid_axes=[axis.tolist()],output_directory='isolated_analytic_fit',
        provenance=dict(source_sha256=SOURCE_SHA256,source='published analytic BKMP3; no electronic jobs',
                        acquisition_budget_frozen_before_fit=True))
    req=out/'isolated_request.json';req.write_text(json.dumps(request,indent=2)+'\n')
    result_path=run_analytic_surface_request(req);control=json.loads(result_path.read_text())
    data=np.load(control['artifact']);V=data['potential_cm'];records={}
    for label,mu in [('H2',MASS_H/2),('HD',2*MASS_H/3)]:
        rows=[]
        for count in [2001,4001,8001]:
            q=np.linspace(axis[0],axis[-1],count+2)
            # Evaluate the SAME accepted analytic function, never PES callbacks.
            from matrix_dvr.analytic_surface import AnalyticSurface
            model=AnalyticSurface(data['coefficients'],tuple(map(tuple,data['terms'])),data['center'],data['scale'],str(data['family']))
            gridV=model.evaluate(q[1:-1]);dr=q[1]-q[0];hop=kinetic_scale_cm()/(2*mu*dr*dr)
            levels=eigh_tridiagonal(gridV+2*hop,np.full(count-1,-hop),select='i',select_range=(0,19),eigvals_only=True)
            rows.append(dict(interior_points=count,levels_cm=levels))
        bound=rows[-1]['levels_cm']<float(V[-1])
        records[label]=dict(levels_cm=rows[-1]['levels_cm'][bound],grids=rows,
            finite_box_bound_state_count=int(sum(bound)),bound_spectrum_completeness_qualified=False,
            continuum_box_states_excluded=int(sum(~bound)),
            bound_state_filter='below fitted outer potential; highest near-dissociation states not domain-qualified',
            finest_refinement_cm=rows[-1]['levels_cm']-rows[-2]['levels_cm'])
    return records,control


def run():
    start=time.perf_counter();pes=BKMP3();fields=np.load(REPORT/'path_fields.npz');_,minimum=pes.minimum()
    spectra,fit=isolated_spectra(pes)
    cert=json.loads((REPORT/'sct_wagner_protocol_certificate.json').read_text())
    cached_c1=json.loads((REPORT/'c1_continuation_qualification.json').read_text())
    json.loads((REPORT/'standalone_rate_comparison.json').read_text())
    archived=json.loads((REPORT/'path_rates.json').read_text())
    oldlevels=np.array(archived['reactant_vibrational_levels_cm'])
    T=np.array(PUBLISHED['temperatures_K']);beta=HC_OVER_KB_CM_K/T
    levels=np.array(spectra['H2']['levels_cm']);HD=np.array(spectra['HD']['levels_cm'])
    out=dict(schema='matrix.sctst.absolute_excited_qualification.v1',temperatures_K=T,
        units='cm molecule^-1 s^-1',absolute_relative_error_target=.05,energy_control_cm=10.,
        machine='local laptop',electronic_jobs=0,reference_rate_fitting=False,
        isolated_spectra=spectra,analytic_fit=fit,
        physical_incoming_to_TS_channel_mapping_qualified=False,
        TS_quantum_number_is_not_an_incoming_channel_label=True,
        missing_continuum_not_bounded=True,isotopes={})
    for iso,masses in [('HHH',[MASS_H]*3),('DHH',[2*MASS_H,MASS_H,MASS_H])]:
        mu=masses[0]*sum(masses[1:])/sum(masses)
        lv,lt=log_reactant_partition(levels,T,mu);oldlv,_=log_reactant_partition(oldlevels,T,mu)
        norm=np.exp(oldlv-lv)
        cached=cached_c1['isotopes'][iso]['configurations']['0.18']
        oldE=np.array(cached['energies_cm']);oldLP=np.array(cached['models']['C1_SCT']['log_probability'])
        E=np.r_[levels[0],oldE[oldE>levels[0]]]
        lp=np.r_[float(PchipInterpolator(oldE,oldLP)(levels[0])),oldLP[oldE>levels[0]]]
        ground=integrate_rates(E,lp,T,lv,lt)
        exact=np.array(PUBLISHED[iso]['exact'])
        arc=fields[iso+'_arc'];coords=fields[iso+'_coords_bohr']
        spec=transverse_spectra(pes,fields,iso,masses)['spectrum']
        electronic=np.array([(pes(q)-minimum)*CM_PER_HARTREE for q in coords])
        atts=int(np.argmin(abs(arc)));chart=PrimitiveReparametrization(('inverse_distance',)*2,tuple(pes.saddle()))
        g,g1,g2,u=chart.transform_metric_jet(metric(masses));configs={}
        for width in [.14,.18,.20]:
            jets,control=field_in_chart(pes,width,chart);nf=solve(jets,g,g1,g2,u*kinetic_scale_cm(),pes,iso)
            channels=[]
            for n in range(8):
                A,B,C=local_coefficients(nf,n)
                v=electronic+spec[:,0]+spec[:,1]*n+spec[:,2]*n*(n+1)
                increment=spec[:,1]+2*n*spec[:,2]  # E_n - E_(n-1), n>=1
                nextinc=spec[:,1]+2*(n+1)*spec[:,2]
                peak=int(np.argmax(v));product=levels[n] if iso=='HHH' else HD[n]
                reasons=local_channel_rejections(A,B,C)
                if n and np.min(increment)<=0:reasons.append('nonpositive transverse occupation increment on path')
                if peak in [0,len(v)-1]:reasons.append('path maximum at finite endpoint; bottleneck not enclosed')
                channels.append(dict(occupation=n,local_A_B_C_cm=[A,B,C],
                    same_index_reactant_level_cm_diagnostic_only=levels[n],same_index_product_level_cm_diagnostic_only=product,
                    state_retained_in_TS_sum=True,asymptotic_threshold_used_to_remove_TS_state=False,
                    minimum_occupation_increment_cm=None if n==0 else min(increment),
                    minimum_next_increment_cm=min(nextinc),
                    path_peak_cm=max(v),path_peak_arc=arc[peak],
                    path_peak_shift_from_TS_cm=max(v)-v[atts],
                    endpoint_energies_cm=v[[0,-1]],
                    endpoint_minus_physical_threshold_cm=v[[0,-1]]-np.array([product,levels[n]]),
                    scalar_continuation_preconditions_passed=not reasons,rejection_reasons=reasons,
                    channel_rate_qualified=False))
            configs[str(width)]=dict(energy_control=control,channels=channels)
        lower_error=np.maximum(ground/exact-1,0.)
        bounds={str(n):unitarity_tail_bound(levels,n,T,lv,lt) for n in [1,2,3,4]}
        row=dict(reactant_relative_mass_amu=mu,partition_log_vibrational=lv,partition_log_translation=lt,
            normalization_rate_multiplier_from_new_spectrum=norm,
            physical_ground_threshold_cm=levels[0],
            partition_rate_sensitivity_to_finest_grid=np.expm1(logsumexp(-beta[:,None]*np.array(spectra['H2']['grids'][-2]['levels_cm'])[None,:],axis=1)-lv),
            ground_contribution=ground,published_exact=exact,ground_relative_error=ground/exact-1,
            positive_channel_addition_minimum_overestimate=lower_error,
            ground_within_5_percent=abs(ground/exact-1)<=.05,
            field_relative_range=cert['isotopes'][iso]['field_width_relative_rate_range'],
            finite_TS_channels=configs,
            incoming_bound_channel_tail_upper_bounds=bounds,
            incoming_bound_channel_tail_scope='unitarity bound on omitted incoming bound channels; NOT a TS-label truncation certificate',
            absolute_molecular_rate_qualified=False,excited_channel_sum_qualified=False,
            failed_controls=['absolute error and/or field sensitivity exceeds target',
                'local saddle polynomial loses monotonicity; states retained, full rate not certified',
                'global cumulative reaction probability not certified',
                'excited-state SCT effective-mass construction not qualified',
                'endpoint transverse spectra differ from isolated channel spectra'])
        if iso=='DHH':
            reverse_lv,reverse_lt=log_reactant_partition(HD,T,3*MASS_H/4)
            factor=np.exp(lv+lt-reverse_lv-reverse_lt)
            row['detailed_balance_control']=dict(forward='D + H2 -> HD + H',reverse='H + HD -> H2 + D',
                reverse_to_forward_rate_factor_for_identical_CRP=factor,
                reverse_ground_diagnostic=ground*factor,
                published_reference_direction='D + H2 as printed in Table IV; not relabelled to improve agreement',
                forward_reverse_flux_relative_residual=np.expm1(np.log(factor)+reverse_lv+reverse_lt-lv-lt))
        out['isotopes'][iso]=row
        print(iso,'ground relative errors',row['ground_relative_error'],'all eight TS states retained',True,flush=True)
    out['elapsed_s']=time.perf_counter()-start
    out['status']='qualification completed; absolute accuracy and excited-channel molecular sum FAIL current criteria'
    target=REPORT/'absolute_excited_qualification.json';target.write_text(json.dumps(json_value(out),indent=2)+'\n')
    return out

if __name__=='__main__':run()
