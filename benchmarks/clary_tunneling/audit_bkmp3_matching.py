"""Controlled SCT/matching comparisons and independent finite-core action audit.

No rate-reference fitting, no electronic jobs, no remote calculation. Reuses
BKMP3 analytic PES, archived paths, and a declared finite transverse bath.
The finite local SCT fit is tested against the actual SCT action, not judged
only by potential-energy residuals or by extrapolated fourth derivatives.
"""
import json,time,itertools
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize_scalar,brentq
from scipy.special import logsumexp,log_expit
from scipy.constants import h,k,atomic_mass
from bkmp3_matched_rates import (
    BKMP3,
    CM_PER_HARTREE,
    HC_OVER_KB_CM_K,
    MASS_H,
    PUBLISHED,
    PrimitiveReparametrization,
    REPORT,
    SCTPath,
    constant_mass_coordinate,
    field_in_chart,
    integrate_rates,
    json_value,
    kinetic_scale_cm,
    math,
    metric,
    morse_scale,
    transverse_spectra,
)
from run_bkmp3_path_rates import vector_log_transmission
from matrix_kinetics.barrier_completion import sct_local_action_overlap
from matrix_trinity.transition_state import TransitionStateField,solve_transition_state_normal_form


def finite_core_fit(potential,center,radius):
    nodes=np.linspace(-1,1,51);top=float(potential(center))
    design=np.array([nodes**degree for degree in [2,3,4]]).T
    coeff=np.linalg.lstsq(design,potential(center+radius*nodes)-top,rcond=None)[0]
    def polynomial(z):
        u=(np.asarray(z)-center)/radius
        return top+sum(c*u**degree for c,degree in zip(coeff,[2,3,4]))
    check=np.linspace(-.98,.98,54)
    error=float(max(abs(polynomial(center+radius*check)-potential(center+radius*check))))
    jets=[coeff[i]*[2,6,24][i]/radius**degree for i,degree in enumerate([2,3,4])]
    K=kinetic_scale_cm();B=np.sqrt(-K*jets[0]);C4=K*K*jets[2]/(16*B*B);C3=5*K**3*jets[1]**2/(48*B**4)
    return polynomial,dict(radius=radius,maximum_holdout_cm=error,energy_passed=error<=10,
        top_cm=top,second_third_fourth=jets,common_classical_A_B_C_cm=[top,B,C3+C4],
        common_C_from_cubic_squared_cm=C3,common_C_from_quartic_cm=C4,
        constant_mass_coordinate='dx=sqrt(m_SCT(s))*ds; mass derivatives included before fitting')


def segment_action(potential,energy,left,right,mass=None):
    # Integrate each allowed/forbidden interval explicitly; endpoint square
    # roots are handled by adaptive quadrature on the supplied smooth fit.
    nodes=np.linspace(left,right,81);f=potential(nodes)-energy;roots=[]
    for a,b,fa,fb in zip(nodes[:-1],nodes[1:],f[:-1],f[1:]):
        if fa*fb<0:roots.append(brentq(lambda x:float(potential(x))-energy,a,b))
    breaks=potential.x[(potential.x>left)&(potential.x<right)] if isinstance(potential,PchipInterpolator) else []
    edges=np.unique(np.r_[left,roots,breaks,right]);total=0.
    for a,b in zip(edges[:-1],edges[1:]):
        if potential((a+b)/2)<=energy:continue
        total+=quad(lambda x:np.sqrt(max(0.,2*(1. if mass is None else float(mass(x)))*(float(potential(x))-energy)/kinetic_scale_cm())),
                    a,b,epsabs=2e-8,epsrel=1e-7,limit=150)[0]
    return total


def complex_coupling_model(coupling=120.,fermi=80.):
    """Three modes; q_r Q1 Q2 does not bend the IRC at the saddle.

    This is a local mechanism test, not a molecular accuracy benchmark. A
    transverse 2:1 Fermi term supplies a genuine resonant matrix block.
    """
    C=np.zeros((3,)*3)
    for ids in set(itertools.permutations((0,1,2))):C[ids]=coupling
    for ids in set(itertools.permutations((1,1,2))):C[ids]=fermi
    field=TransitionStateField([-1200.,600.,1200.],C,np.zeros((3,)*4),
        barrier_energy_cm=4000.,basis_id='two-transverse-mechanism')
    nf=solve_transition_state_normal_form(field)
    # The saddle IRC curvature source C_a,r,r is exactly zero, while mixed
    # reactive/transverse information and resonant transverse blocks survive.
    basis=np.array(list(itertools.product(range(5),range(3))))
    from matrix_trinity.transition_state import transition_state_channel_matrix
    M=transition_state_channel_matrix(nf,0.,basis).real
    diag=np.diag(M);eig=np.linalg.eigvalsh(M)
    T=np.array([150.,300.,600.,1000.]);beta=HC_OVER_KB_CM_K/T
    ratio=np.exp(logsumexp(-beta[:,None]*eig,axis=1)-logsumexp(-beta[:,None]*diag,axis=1))
    ground=np.array([transition_state_channel_matrix(nf,I,[[0,0]])[0,0].real for I in [-1.,0.,1.]])
    A=ground[1];B=(ground[2]-ground[0])/2;cc=(ground[2]+ground[0]-2*ground[1])/2
    return dict(model_only=True,absolute_rate_or_accuracy_claimed=False,
        signed_frequencies_cm=field.signed_frequencies_cm,cubic_r12_cm=coupling,
        transverse_fermi_112_cm=fermi,IRC_curvature_generating_cubics=[0.,0.],
        ground_QNF_A_B_C_cm=[A,B,cc],bath_states=basis,
        maximum_resonant_matrix_element_cm=float(max(abs((M-np.diag(diag)).ravel()))),
        temperatures_K=T,resonant_to_diagonal_local_partition_ratio=ratio,
        bath_truncation_qualified=False,
        interpretation='Nonzero information beyond saddle IRC curvature; no superiority claim over SCT with the same anharmonic bath')


def reactive_slice_action_control(pes,masses,width,kind):
    """Direct finite-region action check, not coupled-channel qualification."""
    alpha=morse_scale(pes);reference=np.array(pes.saddle())
    chart=PrimitiveReparametrization((kind,)*2,tuple(reference),(alpha,)*2)
    jets,fit=field_in_chart(pes,width,chart);G=metric(masses)
    eig,U=np.linalg.eigh(G);root=(U*np.sqrt(eig))@U.T
    _,modes=np.linalg.eigh(root@jets[2]@root);b=root@modes[:,0]
    def extent(z):
        points=chart.inverse(np.array([-z,z])[:,None]*b)-reference
        uv=points@np.array([[.5,.5],[.5,-.5]])
        return float(max(abs(uv).ravel()))
    radius=brentq(lambda z:extent(z)-width,1e-6,.5)
    origin=pes(reference)
    def actual(z):
        z=np.asarray(z);flat=z.ravel()
        values=[(pes(chart.inverse(b*t))-origin)*CM_PER_HARTREE for t in flat]
        return np.array(values).reshape(z.shape)
    coefficients={degree:np.einsum(tensor,list(range(degree)),*[item for i in range(degree) for item in (b,[i])],[])*CM_PER_HARTREE
                  for degree,tensor in jets.items()}
    def fitted(z):
        return sum(coefficients[degree]*np.asarray(z)**degree/math.factorial(degree) for degree in [2,3,4])
    cov=np.linalg.inv(G)
    def induced(z):
        q=b*z
        if kind=='linear':jac=np.ones(2)
        elif kind=='inverse_distance':jac=(1-q/reference)**-2
        else:jac=(1-alpha*q)**-1
        v=jac*b;return v@cov@v
    depth=min(-float(actual(-radius)),-float(actual(radius)),-float(fitted(-radius)),-float(fitted(radius)))
    if depth<=0:raise ValueError('finite reactive cut is not decreasing on both sides')
    deficits=depth*np.array([.1,.25,.5,.75])
    exact=np.array([segment_action(actual,-d,-radius,radius,induced) for d in deficits])
    approximation=np.array([segment_action(fitted,-d,-radius,radius,induced) for d in deficits])
    log_exact=log_expit(-2*exact);log_approx=log_expit(-2*approximation)
    return dict(kind=kind,width_bohr=width,field_holdout_cm=fit['maximum_holdout_energy_error_cm'],
        radius_mass_weighted=radius,deficits_cm=deficits,actual_slice_actions=exact,
        fitted_slice_actions=approximation,maximum_log_transmission_error=float(max(abs(log_approx-log_exact))),
        maximum_relative_transmission_change=float(max(abs(np.expm1(log_approx-log_exact)))),
        action_control_passed=bool(max(abs(np.expm1(log_approx-log_exact)))<=.05),
        scope='frozen transverse reactive cut, same nonlinear metric; not multidimensional SCTST action validation')


def run():
    start=time.perf_counter();pes=BKMP3();fields=np.load(REPORT/'path_fields.npz')
    standalone=json.loads((REPORT/'standalone_rate_comparison.json').read_text())
    matched=json.loads((REPORT/'matched_rate_constants.json').read_text())
    archived=json.loads((REPORT/'path_rates.json').read_text());levels=np.array(archived['reactant_vibrational_levels_cm'])
    T=np.array(PUBLISHED['temperatures_K']);beta=HC_OVER_KB_CM_K/T
    logqr=logsumexp(-beta[:,None]*levels,axis=1);_,e0=pes.minimum()
    out=dict(schema='matrix.bkmp3.matching_audit.v1',temperatures_K=T,
        units='cm molecule^-1 s^-1',rate_budget=.05,energy_control_cm=10.,
        primary_scientific_comparison='local SCTST versus SCTST with SCT deep-tunnelling continuation',
        established_comparator='Wagner 2013 three-segment composite Eckart, DOI 10.1021/jp409720s',
        reference_values_used_for_fitting=False,common_occupations=[0,1,2,3],
        same_above_barrier_treatment='all uniform comparisons use open-lead 1D quantum propagation',
        isotopes={},complex_model_controls=[complex_coupling_model(0.,0.),complex_coupling_model(120.,0.),complex_coupling_model(120.,80.)])
    for label,masses in [('HHH',[MASS_H]*3),('DHH',[2*MASS_H,MASS_H,MASS_H])]:
        s=fields[label+'_arc'];curv=fields[label+'_curvature'];q=fields[label+'_coords_bohr']
        spec=transverse_spectra(pes,fields,label,masses)['spectrum'];turn=np.sqrt(kinetic_scale_cm()/spec[:,1]);a=curv*turn
        mass=np.exp(np.minimum(-2*a-a*a+np.gradient(turn,s,edge_order=2)**2,0.))
        electronic=np.array([(pes(z)-e0)*CM_PER_HARTREE for z in q]);V=electronic+spec[:,0]
        path=SCTPath(s,V,mass,turn,curv,'unregularized_perturbative_transverse_ground_state',label,'curvilinear_surface',True)
        x=constant_mass_coordinate(path);p=PchipInterpolator(x,V);j=int(np.argmax(V))
        center=float(minimize_scalar(lambda z:-p(z),bounds=(x[j-2],x[j+2]),method='bounded',options={'xatol':1e-13}).x)
        top=float(p(center));floor=max(float(max(V[[0,-1]])),levels[0])
        E=np.unique(np.r_[np.linspace(floor+1e-4,top,181),np.linspace(top+1,top+22000,181)])
        logP=vector_log_transmission(path,E,'sct',order=48)
        mu=masses[0]*sum(masses[1:])/sum(masses)
        logtr=.5*np.log(2*np.pi*mu*atomic_mass*k*T)-np.log(h)-np.log(100.)
        base=integrate_rates(E,logP,T,logqr,logtr)
        ground=dict(center_constant_mass_coordinate=center,local_fits=[])
        for radius in [.025,.04,.06,.08,.10,.14]:
            polynomial,row=finite_core_fit(p,center,radius)
            delta=np.zeros(len(E))
            for i,e in enumerate(E):
                if e>=top:continue
                delta[i]=segment_action(polynomial,e,center-radius,center+radius)-segment_action(p,e,center-radius,center+radius)
            below=E<top;theta=np.zeros(len(E));theta[below]=.5*np.log(np.expm1(-logP[below]))
            if np.any(theta[below]+delta[below]<0):raise ValueError('negative corrected penetration action')
            corrected=logP.copy();corrected[below]=log_expit(-2*(theta[below]+delta[below]))
            changed=integrate_rates(E,corrected,T,logqr,logtr)
            row.update(maximum_penetration_action_error=float(max(abs(delta))),
                maximum_log_probability_error=float(max(abs(corrected-logP))),
                ground_rate_relative_change=changed/base-1,
                thermal_action_control_passed=bool(max(abs(changed/base-1))<=.05))
            # Local series is checked only where BOTH turning points lie inside
            # the finite fit domain, never extrapolated down to the asymptote.
            A,B,C=row['common_classical_A_B_C_cm'];depth=min(top-float(p(center-radius)),top-float(p(center+radius)))
            deficits=depth*np.array([.05,.1,.2,.4,.7])
            actual=np.array([segment_action(p,top-d,center-radius,center+radius) for d in deficits])
            series=np.pi*(deficits/B+C*deficits**2/B**3)
            row['local_series_deficits_cm']=deficits;row['local_series_action_errors']=series-actual
            # Cross-check the production variable-mass overlap adapter when
            # its documented sign domain admits this finite fit.
            if C>=0:
                common,diag=sct_local_action_overlap(top_cm=top,potential_second_cm=row['second_third_fourth'][0],
                    potential_third_cm=row['second_third_fourth'][1],potential_fourth_cm=row['second_third_fourth'][2],
                    mass_ratio=1.,mass_first=0.,mass_second=0.,basis_id=label)
                row['adapter_C_error_cm']=float(-common.x_ff_cm-C)
            else:row['adapter_status']='outside documented x_ff<=0 scalar adapter domain'
            ground['local_fits'].append(row)
        old=standalone['isotopes'][label];ref=np.array(PUBLISHED[label]['exact']);quantum=np.array(old['SCT_quantum_path_operator'])
        models={}
        for name,result in matched['isotopes'][label]['models'].items():
            rates=sum((np.array(c['rates']) for c in result['channels'] if c['occupation']<=3),np.zeros(len(T)))
            models[name]=dict(rates=rates,relative_to_same_quantum_SCT=rates/quantum-1,
                relative_error_to_external_reference=rates/ref-1,
                closer_than_same_quantum_SCT=abs(rates-ref)<abs(quantum-ref),
                quartic_field_holdout_cm=result['field']['maximum_holdout_energy_error_cm'])
        defaults=models['inverse_R_w0.18_curv0.35_0.1']['rates']
        samefit=[v['rates'] for key,v in models.items() if key.startswith('inverse_R_w0.18_')]
        samewindow=[v['rates'] for key,v in models.items() if key.startswith('inverse_R_') and key.endswith('curv0.35_0.1')]
        windowspread=np.ptp(np.array(samefit),axis=0)/defaults
        fitspread=np.ptp(np.array(samewindow),axis=0)/defaults
        out['isotopes'][label]=dict(SCT_action=old['SCT'],SCT_quantum_path=quantum,external_quantum_reference=ref,
            uniform_models=models,window_spread_relative_to_default=windowspread,
            inverse_R_field_width_spread_relative_to_default=fitspread,
            matching_window_passes_5_percent=bool(max(windowspread)<=.05),
            local_common_action_audit=ground,
            target_field_reactive_slice_controls=[reactive_slice_action_control(pes,masses,w,kind)
                for kind,w in [('inverse_distance',.14),('inverse_distance',.18),('inverse_distance',.20),('linear',.18),('morse_stretch',.18)]],
            operational_choice='compare local SCTST against SCT continuation; SCT alone is a secondary control; continuation remains provisional',
            absolute_molecular_rate_qualified=False,
            isotope_reference_discrepancy_unresolved=label=='DHH')
        print(label,'window spread',windowspread,'field spread',fitspread,flush=True)
    out['elapsed_s']=time.perf_counter()-start
    (REPORT/'matching_audit.json').write_text(json.dumps(json_value(out),indent=2)+'\n')
    return out

if __name__=='__main__':run()
