"""Actual-PES collinear harmonic SCT rates, compared with published 2D rates.

No local quartic fit is used to extrapolate the physical path. A separate
source regularity audit records why direct quartic refinement is inadmissible.
The thermal integral includes the explicit reflected continuation of the
existing SCT kernel; its approximation is stated, not equated to exact 2D
quantum dynamics. No fit to reference rates or parameter adjustment is made.
"""
import json,time
import numpy as np
from scipy.integrate import solve_ivp,simpson
from scipy.linalg import eigh_tridiagonal
from scipy.constants import h,k,atomic_mass
from scipy.special import logsumexp
from bkmp3_collinear import (
    BKMP3,
    CM_PER_HARTREE,
    MASS_H,
    PUBLISHED,
    REPORT,
    SOURCE_SHA256,
    json_value,
    metric,
)
from matrix_gf.tunneling_path import internal_path_geometry
from matrix_kinetics.advanced_tunneling import build_sct_path,sct_log_transmission,kinetic_scale_cm,HC_OVER_KB_CM_K
from matrix_kinetics.rates import C_CM_S


def reactant_levels(pes,e0,n=2001):
    # Independent 1D bound-state finite difference for the reactant partition.
    r=np.linspace(.35,9.,n+2)[1:-1];dr=r[1]-r[0]
    hop=kinetic_scale_cm()/(2*(MASS_H/2)*dr*dr)
    V=np.array([(pes([x,30.])-e0)*CM_PER_HARTREE for x in r])
    return eigh_tridiagonal(V+2*hop,np.full(n-1,-hop),select='i',select_range=(0,19),eigvals_only=True)


def make_path(pes,masses,nodes=1601,endpoint=6.):
    qts=pes.saddle();G=metric(masses);ev,U=np.linalg.eigh(G);root=(U*np.sqrt(ev))@U.T
    lam,Z=np.linalg.eigh(root@pes.hessian(qts,2e-5)@root)
    t=root@Z[:,0];t*=np.sign(t[0]);eps=2e-5
    branches=[]
    for sign in [-1,1]:
        def rhs(s,q):
            g=pes.jet1(q)[1];return -G@g/max(np.sqrt(g@G@g),1e-15)
        def event(s,q):return max(q)-endpoint
        event.terminal=True;event.direction=1
        def stationary(s,q):
            g=pes.jet1(q)[1];return np.sqrt(g@G@g)-1e-5
        stationary.terminal=True;stationary.direction=-1
        sol=solve_ivp(rhs,(eps,30.),qts+sign*eps*t,method='Radau',rtol=2e-8,atol=2e-10,
            max_step=.025,dense_output=True,events=[event,stationary])
        if not sol.success or not any(len(v) for v in sol.t_events):raise RuntimeError('IRC did not reach a finite endpoint or stationary region')
        print('IRC branch',sign,'endpoint',sol.y[:,-1],'steps',len(sol.t),'evaluations',sol.nfev,flush=True)
        branches.append(sol)
    left,right=[float(v.t[-1]) for v in branches]
    # Include the exact saddle and a finely spaced central interval.
    s=np.unique(np.r_[np.linspace(-left,right,nodes),np.linspace(-.5,.5,301),0.])
    s[np.abs(s)<eps]=0.;s=np.unique(s)
    q=np.array([qts if x==0 else branches[int(x>0)].sol(abs(x)) for x in s])
    geometries=[];_,e0=pes.minimum()
    for x,z in zip(s,q):
        if x==0:
            # A central limiting curvature from the physical IRC avoids assigning
            # a nonexistent global ordinary third derivative to the cusp sector.
            a=branches[0].sol(.0005);b=branches[1].sol(.0005)
            curve=(a+b-2*qts)/(.0005**2)
            stable=root@Z[:,1:];g=np.linalg.inv(G);comp=stable.T@g@curve
            from matrix_gf.tunneling_path import InternalPathGeometry
            geo=InternalPathGeometry(t,stable@comp,comp,stable,np.sqrt(lam[1:])*__import__('matrix_gf.harmonic',fromlist=['HESSIAN_EIGENVALUE_TO_CM']).HESSIAN_EIGENVALUE_TO_CM,
                float(np.linalg.norm(comp)),0.,'symmetric physical IRC limiting curvature','curvilinear_surface')
        else:
            try:
                geo=internal_path_geometry(pes.jet1(z)[1],pes.hessian(z),G,np.zeros((2,)*3),path_tolerance=1e-5)
            except ValueError:
                print('Invalid transverse surface at arc',x,'bonds',z,'gradient',pes.jet1(z)[1],flush=True)
                raise
        geometries.append(geo)
    electronic=np.array([(pes(z)-e0)*CM_PER_HARTREE for z in q])
    return build_sct_path(s,electronic,geometries,basis_id='BKMP3:collinear:'+str(masses[0]),allow_subbarrier_extrema=True),q,np.array([g.frequencies_cm[0] for g in geometries])


def vector_log_transmission(path,energies,model,order=24):
    """Gauss integration per interpolating interval, retaining every turning point.

    Independent scalar adaptive quadrature checks this accelerated benchmark
    evaluator; it is not a replacement for the production SCT API.
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.special import log_expit
    from numpy.polynomial.legendre import leggauss
    nodes,weights=leggauss(order)
    s=path.arc_bohr_sqrt_amu;V=PchipInterpolator(s,path.adiabatic_potential_cm)
    mass=PchipInterpolator(s,path.effective_mass_ratio if model=='sct' else np.ones(len(s)))
    top=float(max(path.adiabatic_potential_cm));floor=float(max(path.adiabatic_potential_cm[[0,-1]]));K=kinetic_scale_cm()
    def below(E):
        if E<=floor:return -np.inf
        roots=V.solve(E,extrapolate=False);roots=np.unique(roots[np.isfinite(roots)&(roots>=s[0])&(roots<=s[-1])])
        action=0.
        for l,r in zip(roots[:-1],roots[1:]):
            if V((l+r)/2)<=E:continue
            edges=np.r_[l,s[(s>l)&(s<r)],r];mid=(edges[:-1]+edges[1:])/2;width=np.diff(edges)/2
            q=mid[:,None]+width[:,None]*nodes
            integrand=np.sqrt(np.maximum(0.,2*mass(q)*(V(q)-E)/K))
            action+=np.sum(width*(integrand@weights))
        return float(log_expit(-2*action))
    return np.array([-np.log(2.) if E==top else below(E) if E<top else np.log1p(-np.exp(below(2*top-E))) for E in energies])


def run():
    start=time.perf_counter();REPORT.mkdir(parents=True,exist_ok=True)
    pes=BKMP3();_,e0=pes.minimum();levels=reactant_levels(pes,e0)
    refined=reactant_levels(pes,e0,4001)
    T=np.array(PUBLISHED['temperatures_K']);beta=HC_OVER_KB_CM_K/T
    logqr=logsumexp(-beta[:,None]*refined[None,:],axis=1)
    out=dict(schema='matrix.bkmp3.collinear_path_rates.v1',source_sha256=SOURCE_SHA256,
        temperatures_K=T,units='cm molecule^-1 s^-1',machine='local laptop only',
        reactant_vibrational_levels_cm=refined,reactant_levels_refinement_cm=refined-levels,
        transverse_model='harmonic ground adiabatic channel; no excited scattering channels',
        above_barrier_model='existing SCT reflected path continuation',
        absolute_quantum_accuracy_claimed=False,isotopes={},published=PUBLISHED)
    target=REPORT/'path_rates.json'
    def save():target.write_text(json.dumps(json_value(out),indent=2)+'\n')
    arrays={}
    for label,masses in [('HHH',[MASS_H]*3),('DHH',[2*MASS_H,MASS_H,MASS_H])]:
        print('Building',label,flush=True)
        path,q,w=make_path(pes,masses)
        floor=float(max(path.adiabatic_potential_cm[[0,-1]]));top=float(max(path.adiabatic_potential_cm))
        # Includes thermally negligible upper tail to >20 kBT above the top.
        E=np.unique(np.r_[np.linspace(floor+1e-5,top,401),np.linspace(top,top+22000.,601)])
        mu=masses[0]*sum(masses[1:])/sum(masses)
        logtranslation=.5*np.log(2*np.pi*mu*atomic_mass*k*T)-np.log(h)-np.log(100.)
        row=dict(masses_amu=masses,adiabatic_top_cm=top,endpoint_threshold_cm=floor,
            path_points=len(q),minimum_transverse_frequency_cm=float(w.min()),
            maximum_curvature_turning_product=float(max(path.curvature_norm*path.turning_distance_bohr_sqrt_amu)),
            rate_models={})
        out['isotopes'][label]=row;save()
        for model in ['zct','sct']:
            logP=vector_log_transmission(path,E,model)
            refinement=vector_log_transmission(path,E,model,48)
            sample=floor+(top-floor)*np.array([.01,.1,.5,.9,.99])
            independent=np.array([sct_log_transmission(path,e,model=model) for e in sample])
            adaptive_difference=float(max(abs(independent-vector_log_transmission(path,sample,model,48))))
            logP=refinement
            integral=np.array([simpson(np.exp(logP-b*E),x=E) for b in beta])
            rate=C_CM_S*integral*np.exp(-logqr-logtranslation)
            coarse=np.array([simpson(np.exp(logP[::2]-b*E[::2]),x=E[::2]) for b in beta])
            row['rate_models'][model]=dict(rates=rate,relative_error_to_published_exact=rate/np.array(PUBLISHED[label]['exact'])-1,
                energy_grid_relative_change=coarse/integral-1,
                maximum_gauss_refinement_logP_change=float(max(abs(refinement-vector_log_transmission(path,E,model)))),
                maximum_independent_adaptive_logP_difference=adaptive_difference,
                discarded_upper_tail_rate_bound=C_CM_S*np.exp(-beta*E[-1])/beta*np.exp(-logqr-logtranslation))
            arrays[label+'_'+model+'_logP']=logP
            print(label,model,rate,flush=True);save()
        arrays.update({label+'_energy_cm':E,label+'_arc':path.arc_bohr_sqrt_amu,
            label+'_potential_cm':path.adiabatic_potential_cm,label+'_mass':path.effective_mass_ratio,
            label+'_coords_bohr':q,label+'_frequencies_cm':w,label+'_curvature':path.curvature_norm})
    out['elapsed_s']=time.perf_counter()-start;out['status']='finite-grid harmonic-path comparison, not a matched SCTST rate qualification'
    np.savez_compressed(REPORT/'path_fields.npz',**arrays);save()
    return out


if __name__=='__main__':run()
