"""Thermal rates for the experimental quartic-core / SCT-tail 1D operator.

All electronic values are evaluations of the already distributed analytic
BKMP3 fit, not new electronic-structure jobs. Dense propagation grids sample
only the constructed effective potential. Published exact 2D rates are external
comparison values and never fit targets. Reactant levels reuse the existing
archived calculation; no new DVR electronic grid is acquired.
"""
import argparse,hashlib,json,time
import numpy as np
from scipy.constants import h,k,atomic_mass
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp
from bkmp3_collinear import (
    BKMP3 as BKMP3,
    CM_PER_HARTREE as CM_PER_HARTREE,
    MASS_H as MASS_H,
    PUBLISHED as PUBLISHED,
    REPORT as REPORT,
    SOURCE_SHA256 as SOURCE_SHA256,
    json_value as json_value,
    math as math,
    metric as metric,
)
from compare_bkmp3_primitive_fields import field_in_chart,solve,morse_scale
from matrix_gf.primitive_reparametrization import PrimitiveReparametrization
from matrix_gf.tunneling_path import internal_path_geometry
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
from matrix_kinetics.advanced_tunneling import SCTPath,kinetic_scale_cm,HC_OVER_KB_CM_K
from matrix_kinetics.rates import C_CM_S
from matrix_kinetics.quartic_path_core import (QuarticNormalFormCore,SpatialQuarticCompletion,
    constant_mass_coordinate,discrete_1d_transmission)
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_vpt2
from matrix_trinity.transition_state import transition_state_channel_matrix


def transverse_spectra(pes,fields,label,masses,*,radius=.4,primitive_kind='inverse_distance'):
    fingerprint=hashlib.sha256((REPORT/'path_fields.npz').read_bytes()).hexdigest()[:12]
    target=REPORT/f'{label}_transverse_{primitive_kind}_pt_{radius:g}_{fingerprint}.npz'
    if target.exists():return dict(np.load(target))
    q=fields[label+'_coords_bohr'];arc=fields[label+'_arc'];G=metric(masses)
    values,vectors=np.linalg.eigh(G);root=(vectors*np.sqrt(values))@vectors.T
    spectrum=[];errors=[];K=kinetic_scale_cm();nodes=np.linspace(-1,1,13);alpha=morse_scale(pes)
    matrix=np.array([nodes**3,nodes**4]).T
    last=None
    for i,z in enumerate(q):
        H=pes.hessian(z);gradient_R=pes.jet1(z)[1]
        chart=PrimitiveReparametrization((primitive_kind,)*2,tuple(z),(alpha,)*2)
        # Recentring/scaling a fixed reciprocal/Morse primitive is an affine
        # chart change; no new transverse surface or fitted reference is chosen.
        derivatives=chart.inverse_derivatives()
        Hq=H+np.diag(gradient_R*derivatives[1])
        _,native_G1,_,_=chart.transform_metric_jet(G)
        if arc[i]==0:
            eig,U=np.linalg.eigh(root@H@root);B=(root@U)[:,1];w=np.sqrt(eig[1])*HESSIAN_EIGENVALUE_TO_CM
        else:
            geo=internal_path_geometry(gradient_R,Hq,G,native_G1,path_tolerance=1e-5)
            B=geo.transverse_modes[:,0];w=geo.frequencies_cm[0]
        if last is not None and last@np.linalg.inv(G)@B<0:B=-B
        last=B
        length=radius*np.sqrt(K/w);F2=float(B@Hq@B);gradient=gradient_R@B
        energy=pes(z)
        residual=np.array([pes(chart.inverse(B*length*t))-energy-gradient*length*t-.5*F2*(length*t)**2 for t in nodes])
        coeff=np.linalg.lstsq(matrix,residual,rcond=None)[0]
        C=6*coeff[0]/length**3;Q=24*coeff[1]/length**4
        covmetric=np.linalg.inv(G);v=B;v1=derivatives[1]*B*B;v2=derivatives[2]*B**3
        induced_first=2*v1@covmetric@v
        induced_second=2*v2@covmetric@v+2*v1@covmetric@v1
        reduced_G1=-induced_first;reduced_G2=2*induced_first**2-induced_second
        scalar=K*(induced_second/8-7*induced_first**2/32)
        field=SonicVPT2Input(np.array([[F2]]),np.full((1,)*3,C),np.full((1,)*4,Q),
            np.ones((1,1)),np.full((1,)*3,reduced_G1),np.full((1,)*4,reduced_G2),scalar,'complete')
        pt=solve_sonic_vpt2(field)
        spectrum.append([pt.zero_point_cm,pt.frequencies_cm[0],pt.x_matrix_cm[0,0]])
        check=np.linspace(-.94,.94,16)
        exact=np.array([pes(chart.inverse(B*length*t))-energy-gradient*length*t-.5*F2*(length*t)**2 for t in check])
        errors.append(max(abs(coeff[0]*check**3+coeff[1]*check**4-exact))*CM_PER_HARTREE)
    result=dict(spectrum=np.array(spectrum),maximum_holdout_cm=np.array(max(errors)),radius=np.array(radius))
    np.savez_compressed(target,**result)
    print(label,'transverse PT completed','max fit error',max(errors),flush=True)
    return result


def local_coefficients(nf,n):
    E=np.array([transition_state_channel_matrix(nf,I,[[n]])[0,0].real for I in [-1.,0.,1.]])
    return E[1],(E[2]-E[0])/2,(E[2]+E[0]-2*E[1])/2


def curvature_window(path,inner_cut=.35,outer_cut=.1):
    a=path.curvature_norm*path.turning_distance_bohr_sqrt_amu;s=path.arc_bohr_sqrt_amu
    x=constant_mass_coordinate(path,0.)
    def envelope(cut):
        ids=np.where(a>=cut)[0]
        if len(ids)<2 or not s[ids[0]]<0<s[ids[-1]]:raise ValueError('curvature envelope does not enclose saddle')
        return float(x[ids[0]]),float(x[ids[-1]])
    li,ri=envelope(inner_cut);lo,ro=envelope(outer_cut)
    return [lo,li,ri,ro]


def integrate_rates(E,logT,T,logqr,logtranslation):
    beta=HC_OVER_KB_CM_K/T
    values=np.array([simpson(np.exp(logT-b*E),x=E) for b in beta])
    return C_CM_S*values*np.exp(-logqr-logtranslation)


def run(quick=False):
    start=time.perf_counter();pes=BKMP3();fields=np.load(REPORT/'path_fields.npz')
    archived=json.loads((REPORT/'path_rates.json').read_text());T=np.array(PUBLISHED['temperatures_K'])
    beta=HC_OVER_KB_CM_K/T;levels=np.array(archived['reactant_vibrational_levels_cm'])
    logqr=logsumexp(-beta[:,None]*levels[None,:],axis=1)
    alpha=morse_scale(pes);ref=tuple(pes.saddle());_,e0=pes.minimum()
    out=dict(schema='matrix.bkmp3.matched_thermal_rates.v1',temperatures_K=T,units='cm molecule^-1 s^-1',
        machine='local laptop only',source_sha256=SOURCE_SHA256,
        model='quantum propagation of quartic-QNF-core / SCT-tail effective 1D operator',
        quantum_2D_reference_used_for_fitting=False,physical_multidimensional_accuracy_qualified=False,
        reactant_levels_source='existing path_rates.json; unchanged archived spectrum',
        isotopes={},published_reference=PUBLISHED)
    target=REPORT/('matched_rates_quick.json' if quick else 'matched_rate_constants.json')
    def save():target.write_text(json.dumps(json_value(out),indent=2)+'\n')
    for label,masses in [('HHH',[MASS_H]*3),('DHH',[2*MASS_H,MASS_H,MASS_H])]:
        print('Starting rates',label,flush=True)
        arc=fields[label+'_arc'];coords=fields[label+'_coords_bohr'];harmonic=fields[label+'_frequencies_cm'];curv=fields[label+'_curvature']
        mass=fields[label+'_mass'];turn=np.sqrt(kinetic_scale_cm()/harmonic)
        electronic=np.array([(pes(q)-e0)*CM_PER_HARTREE for q in coords])
        pt=transverse_spectra(pes,fields,label,masses);spec=pt['spectrum']
        # Physical curvature is unchanged; frequencies and SCT turning distance
        # belong to the consistently transformed internal transverse surface.
        turn=np.sqrt(kinetic_scale_cm()/spec[:,1]);a=curv*turn
        mass=np.exp(np.minimum(-2*a-a*a+np.gradient(turn,arc,edge_order=2)**2,0.))
        mu=masses[0]*sum(masses[1:])/sum(masses)
        logtranslation=.5*np.log(2*np.pi*mu*atomic_mass*k*T)-np.log(h)-np.log(100.)
        basepath=SCTPath(arc,electronic+spec[:,0],mass,turn,curv,
            'unregularized_perturbative_transverse_ground_state','BKMP3:'+label,'curvilinear_surface',True)
        x=constant_mass_coordinate(basepath);window=curvature_window(basepath)
        row=dict(transverse_fit_maximum_holdout_cm=float(pt['maximum_holdout_cm']),
            transverse_ground_model='ground-only VPT2, not HDCPT2',
            transverse_primitive='scaled inverse bond length with full intrinsic kinetic jet',
            default_window_constant_mass_units=window,models={})
        out['isotopes'][label]=row;save()
        configurations=[('inverse_R',.18,.35,.1)] if quick else [
            ('inverse_R',w,.35,.1) for w in [.14,.18,.20]]+[
            ('R',.18,.35,.1),('Morse',.18,.35,.1),
            ('inverse_R',.18,.4,.15),('inverse_R',.18,.3,.075)]
        # The physical-path channel is never discarded when a local slope fails.
        for name,width,inner,outer in configurations:
            kind={'R':'linear','inverse_R':'inverse_distance','Morse':'morse_stretch'}[name]
            chart=PrimitiveReparametrization((kind,)*2,ref,(alpha,)*2)
            jets,fit=field_in_chart(pes,width,chart);g,g1,g2,U=chart.transform_metric_jet(metric(masses))
            if not fit['energy_control_passed']:
                raise RuntimeError('selected central field fails 10 cm^-1 energy control')
            nf=solve(jets,g,g1,g2,U*kinetic_scale_cm(),pes,label)
            win=curvature_window(basepath,inner,outer)
            modelid=f'{name}_w{width:g}_curv{inner:g}_{outer:g}'
            result=dict(field=fit,curvature_cuts=[inner,outer],channels=[],summed_rates=np.zeros(len(T)),
                sum_grid_refinement=np.zeros(len(T)),sum_energy_coarsening=np.zeros(len(T)))
            row['models'][modelid]=result;save()
            maxn=3 if quick else 6
            for n in range(maxn+1):
                # Occupation increments are explicitly required positive on every supplied node.
                if np.min(spec[:,1]+2*spec[:,2]*(n+1))<=0:
                    result['spectral_domain_failure_at_next_occupation']=n+1;break
                pathV=electronic+spec[:,0]+spec[:,1]*n+spec[:,2]*n*(n+1)
                path=SCTPath(arc,pathV,mass,turn,curv,'unregularized_perturbative_transverse_ground_state',
                    'BKMP3:'+label,'curvilinear_surface',True)
                A,B,C=local_coefficients(nf,n);route='quartic_SCTST_core_SCT_tail'
                try:
                    core=QuarticNormalFormCore(A,B,C);completed=SpatialQuarticCompletion(path,core,win)
                    potential=completed.potential;metadata=completed.metadata()
                except ValueError as error:
                    route='full_SCT_path_fallback';potential=PchipInterpolator(x,pathV)
                    metadata=dict(reason=str(error),no_channel_deleted=True)
                floor=max(float(potential(x[0])),float(potential(x[-1])),float(levels[n]))
                # First 12 kBT above all barriers plus an explicit remaining tail bound.
                top=max(float(max(potential(x))),A+C/4)
                E=np.unique(np.r_[np.linspace(floor+1e-4,max(floor+1.,top+2000.),401),
                    np.linspace(max(floor+1.,top+2000.),max(top+2000.,floor)+22000.,201)])
                N=3001 if quick else 5001
                grid=np.linspace(x[0],x[-1],N)
                transmitted=discrete_1d_transmission(grid,potential(grid),E,check_flux=True)
                logT=transmitted['log_transmission'];rate=integrate_rates(E,logT,T,logqr,logtranslation)
                coarse=integrate_rates(E[::2],logT[::2],T,logqr,logtranslation)
                refined_grid=np.linspace(x[0],x[-1],2*N-1)
                refined=discrete_1d_transmission(refined_grid,potential(refined_grid),E)
                rr=integrate_rates(E,refined['log_transmission'],T,logqr,logtranslation)
                upper_tail=C_CM_S*np.exp(-beta*E[-1])/beta*np.exp(-logqr-logtranslation)
                result['channels'].append(dict(occupation=n,route=route,local_A_B_C_cm=[A,B,C],
                    physical_reactant_threshold_cm=levels[n],integration_floor_cm=floor,metadata=metadata,
                    rates=rr,relative_lattice_refinement=rate/rr-1,relative_energy_coarsening=coarse/rate-1,
                    upper_energy_tail_rate_bound=upper_tail,maximum_flux_error=transmitted['maximum_flux_error']))
                result['summed_rates']+=rr;result['sum_grid_refinement']+=rate;result['sum_energy_coarsening']+=coarse
                print(label,modelid,'channel',n,route,'rates',rr,flush=True);save()
            result['relative_error_to_published_quantum']=result['summed_rates']/np.array(PUBLISHED[label]['exact'])-1
            result['relative_lattice_refinement']=result['sum_grid_refinement']/result['summed_rates']-1
            del result['sum_grid_refinement'];del result['sum_energy_coarsening']
            result['status']='finite-channel effective-model calculation; bath and model controls required'
            save()
    out['elapsed_s']=time.perf_counter()-start;out['status']='completed effective-model calculations with explicit channel routes'
    save();return out

if __name__=='__main__':run(argparse.ArgumentParser().parse_known_args()[1]==['--quick'])
