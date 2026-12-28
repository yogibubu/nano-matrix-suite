"""Matched-surface H3 diagnostic: original analytic PES versus frozen ZAFF.

Same fixed geometric IRC, normal-slice VPT2, partition, channel and SCT kernel.
No electronic jobs, refitting, new observations, or quantum propagation.
Original analytic-PES samples are diagnostic only, never passed to the fit.
"""
import json,sys,time,csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from compute_native_zaff_pollak_rates import (
    CM,
    D,
    HC_OVER_KB_CM_K,
    MASS_H,
    OUT,
    PUBLISHED,
    SCTPath,
    atomic_mass,
    h,
    integrate,
    json_value,
    k,
    kinetic_scale_cm,
    load_native,
    normal_slice_vpt2,
    quad,
    rebuild,
    vector_log_transmission,
    xyz,
)
from bkmp3_collinear import BKMP3,SOURCE_SHA256
from qualify_irc_hessian_refinement import ANG
from matrix_kinetics import ActionLogitCurve,MillerActionChannel,PollakC1Continuation
from scipy.special import log_expit,logsumexp

OUT_COMPARE=OUT/'matched_surface_comparison'

class OriginalBondSurface:
    """Restricted bond-PES lift for the existing normal-slice evaluator only.

    This is not a full Cartesian Hessian. D.T@lift=identity ensures the exact
    bond derivatives are recovered by that evaluator; no other use is made.
    """
    def __init__(self,pes):
        self.pes=pes;self.lift=D@np.linalg.inv(D.T@D);self.calls=0
    def bonds(self,x):
        x=np.asarray(x).reshape(3,3)
        return np.linalg.norm(np.diff(x,axis=0),axis=1)/ANG
    def energy(self,x):self.calls+=1;return self.pes(self.bonds(x))
    def __call__(self,x):
        q=self.bonds(x);self.calls+=5;e,g=self.pes.jet1(q);H=self.pes.hessian(q)
        return SimpleNamespace(energy_hartree=e,gradient_hartree_per_bohr=self.lift@g,
            hessian_hartree_per_bohr2=self.lift@H@self.lift.T)


def path_probability(arc,V,w,curvature,kind,order=48,points=801):
    turning=np.sqrt(kinetic_scale_cm()/w);a=curvature*turning
    mass=np.exp(np.minimum(-2*a-a*a+np.gradient(turning,arc,edge_order=2)**2,0.))
    path=SCTPath(arc,V,mass,turning,curvature,'same_normal_slice_VPT2','matched-original-ZAFF',
        'curvilinear_surface',True)
    floor=float(max(V[[0,-1]]));top=float(max(V));E=np.linspace(floor+1e-4,top,points)
    lp=vector_log_transmission(path,E,kind,order=order)
    curve=ActionLogitCurve(E,np.log(-np.expm1(lp))-lp,source_id=kind)
    def logp(e):
        if e<=E[0]:return -np.inf
        if e<=top:return float(log_expit(-curve(e)))
        reflected=2*top-e
        return 0. if reflected<=E[0] else float(log_expit(curve(reflected)))
    return logp,dict(source_floor_cm=floor,source_top_cm=top,minimum_mass=float(min(mass))),curve


def run():
    start=time.perf_counter();OUT_COMPARE.mkdir(exist_ok=True)
    data=json.loads((OUT/'rates_HHH_refined.json').read_text());json.loads((OUT/'final_rates_HHH_refined.json').read_text())
    raw=load_native(return_model=True);labels=raw['coordinates'][:,1]-raw['coordinates'][:,0]
    labels=np.sort(np.r_[labels,.5*(labels[1:]+labels[:-1])]);trace=raw['trace'];inv=raw['inverse_root_metric'];root=raw['root_metric']
    arc=np.array([quad(lambda x:np.linalg.norm(inv@trace(x,1)),0.,v,epsabs=1e-9,limit=300)[0] for v in labels])
    v1=np.array([inv@trace(x,1) for x in labels]);v2=np.array([inv@trace(x,2) for x in labels]);speed=np.linalg.norm(v1,axis=1);tangent=v1/speed[:,None]
    curvature=np.linalg.norm((v2-tangent*np.sum(tangent*v2,axis=1)[:,None])/speed[:,None]**2,axis=1)
    native,meta=rebuild(raw,projection_labels=labels);pes=BKMP3();original=OriginalBondSurface(pes)
    emin=pes.minimum()[1];native_emin=data['electronic_minimum_origin_cm'];native_rows=data['transverse_rows']
    original_rows=[];Eoriginal=[];Enative=[]
    for i,s in enumerate(labels):
        q=trace(s);B=root@np.array([-tangent[i,1],tangent[i,0]])
        row=normal_slice_vpt2(original,q,B,radius=.4);original_rows.append(row)
        Eoriginal.append((pes(row['relaxed_bonds_bohr'])-emin)*CM)
        Enative.append(native.energy(xyz(native_rows[i]['relaxed_bonds_bohr']))*CM-native_emin)
        if i%24==0:print('original normal slice',i,'ZPE',row['zpe_cm'],flush=True)
    Eoriginal=np.array(Eoriginal);Enative=np.array(Enative)
    zn=np.array([r['zpe_cm'] for r in native_rows]);zo=np.array([r['zpe_cm'] for r in original_rows]);wn=np.array([r['frequency_cm'] for r in native_rows]);wo=np.array([r['frequency_cm'] for r in original_rows])
    T=np.array(data['temperatures_K']);beta=HC_OVER_KB_CM_K/T;threshold=data['minimum']['perturbative_zpe_cm']
    logqr=np.array(data['minimum']['matched_partition']['log_partition']);mu=2*MASS_H/3
    logtr=.5*np.log(2*np.pi*mu*atomic_mass*k*T)-np.log(h)-np.log(100.)
    high=max(max(Eoriginal+zo),max(Enative+zn))+22000
    result=dict(schema='matrix.zaff_original_sct_comparison.v1',temperatures_K=T,units=data['units'],
        same_IRC=True,IRC_reintegrated_on_fit=False,same_reactant_partition=True,same_transverse_slice=True,
        channel='transverse ground channel only',normalization='native H2 partition, unchanged from native Pollak table',
        original_PES_sha256=SOURCE_SHA256,new_QM_points=0,fit_updated=False,models={},original_rows=original_rows,
        profile=dict(arc=arc,curvature=curvature,original_electronic_cm=Eoriginal,native_electronic_cm=Enative,
            original_ZPE_cm=zo,native_ZPE_cm=zn,original_frequency_cm=wo,native_frequency_cm=wn),
        electronic_profile_maximum_difference_cm=float(max(abs(Enative-Eoriginal))),
        ZPE_profile_maximum_difference_cm=float(max(abs(zn-zo))))
    profiles={'original':(Eoriginal+zo,wo),'ZAFF':(Enative+zn,wn),
        'original_electronic_ZAFF_transverse':(Eoriginal+zn,wn),
        'ZAFF_electronic_original_transverse':(Enative+zo,wo)}
    functions={};curves={}
    for name,(V,w) in profiles.items():
        for kind in ['zct','sct']:
            key=name+'_'+kind;fn,meta,curve=path_probability(arc,V,w,curvature,kind)
            rates,errors=integrate(SimpleNamespace(log_transmission=fn),high,T,logqr,logtr,threshold,[meta['source_floor_cm'],meta['source_top_cm']])
            result['models'][key]=dict(rates=rates,quadrature_error=errors,**meta);functions[key]=fn;curves[key]=curve
            print(key,rates,flush=True)
    # Same native local channel and same near-top rule, replacing ONLY the
    # external physical-metric action by that from the original PES profile.
    local=MillerActionChannel(*data['local_A_B_C_cm']);shift=data['Pollak_scalar_cm'];Emax=data['integration_energy_limit_cm']
    for name,rows in [('original',original_rows),('ZAFF',native_rows)]:
        center=int(np.argmin(abs(labels)));r=rows[center];included=r['zpe_cm']-.5*r['frequency_cm']-.25*r['x_cm']
        src=curves[name+'_zct'];top=src.energies_cm[-1];contact=min(local.A_cm,top+shift-included)-10
        model=PollakC1Continuation(src,local,quantum_shift_cm=shift,source_included_shift_cm=included,
            contact_energy_cm=contact,matching_span_cm=10.,physical_threshold_cm=threshold)
        rates,errors=integrate(model,Emax,T,logqr,logtr,threshold,[contact-10,contact])
        result['models'][name+'_tail_native_local_Pollak']=dict(rates=rates,quadrature_error=errors,qualification=model.qualification(Emax))
        print(name,'tail native local Pollak',rates,flush=True)
    # Pure local SCTST on the native increasing branch (explicit finite support).
    fn=lambda E:float(log_expit(-local.logit(E)))
    rates,errors=integrate(SimpleNamespace(log_transmission=fn),Emax,T,logqr,logtr,threshold,[local.A_cm])
    result['models']['native_SCTST_formal']=dict(rates=rates,quadrature_error=errors,
        status='local field extrapolated to threshold, diagnostic only',upper_energy_limit_cm=Emax)
    # Cheap independent action quadrature and energy-interpolation controls.
    result['controls']={}
    for name in ['original','ZAFF']:
        V,w=profiles[name]
        for label,points,order in [('energy401',401,48),('Gauss24',801,24)]:
            fn,meta,_=path_probability(arc,V,w,curvature,'sct',order,points)
            values,_=integrate(SimpleNamespace(log_transmission=fn),high,T,logqr,logtr,threshold,[meta['source_floor_cm'],meta['source_top_cm']])
            result['controls'][name+'_'+label]=dict(rates=values,relative_change=values/result['models'][name+'_sct']['rates']-1)
    # Isolate reactant normalization from all numerators, without changing it.
    old=json.loads((ROOT/'docs/reports/bkmp3_tunneling_20261024/path_rates.json').read_text())
    oldqr=logsumexp(-beta[:,None]*np.array(old['reactant_vibrational_levels_cm']),axis=1)
    result['native_to_archived_reactant_normalization_factor']=np.exp(logqr-oldqr)
    result['original_PES_analytic_evaluations_for_slices']=original.calls
    result['published_reference']=PUBLISHED;result['elapsed_seconds']=time.perf_counter()-start
    add_profile_controls(result)
    (OUT_COMPARE/'comparison.json').write_text(json.dumps(json_value(result),indent=2)+'\n')
    with (OUT_COMPARE/'comparison.csv').open('w') as f:
        keys=list(result['models']);writer=csv.writer(f);writer.writerow(['T_K',*keys])
        for i,t in enumerate(T):writer.writerow([t,*[result['models'][x]['rates'][i] for x in keys]])
    return result

def add_profile_controls(result):
    """Reuse saved fitted profiles; no native or reference PES evaluation."""
    profile=result['profile'];arc=np.array(profile['arc']);curv=np.array(profile['curvature'])
    T=np.array(result['temperatures_K']);data=json.loads((OUT/'rates_HHH_refined.json').read_text())
    threshold=data['minimum']['perturbative_zpe_cm'];logqr=np.array(data['minimum']['matched_partition']['log_partition'])
    logtr=.5*np.log(2*np.pi*(2*MASS_H/3)*atomic_mass*k*T)-np.log(h)-np.log(100.)
    high=max(max(result['models'][n+'_sct']['source_top_cm'] for n in ['original','ZAFF']),threshold)+22000
    for name,prefix in [('original','original'),('ZAFF','native')]:
        V=np.array(profile[prefix+'_electronic_cm'])+profile[prefix+'_ZPE_cm'];w=np.array(profile[prefix+'_frequency_cm'])
        fn,meta,_=path_probability(arc[::2],V[::2],w[::2],curv[::2],'sct')
        rates,_=integrate(SimpleNamespace(log_transmission=fn),high,T,logqr,logtr,threshold,
                          [meta['source_floor_cm'],meta['source_top_cm']])
        result['controls'][name+'_profile49']=dict(rates=rates,relative_change=rates/np.array(result['models'][name+'_sct']['rates'])-1)
    # User-requested SCT action as tail reference; this is an effective action,
    # not a newly constructed geometrical tunnelling trajectory.
    local=MillerActionChannel(*data['local_A_B_C_cm']);Emax=data['integration_energy_limit_cm']
    result['SCT_tail_diagnostic']={}
    for name,prefix in [('original','original'),('ZAFF','native')]:
        V=np.array(profile[prefix+'_electronic_cm'])+profile[prefix+'_ZPE_cm'];w=np.array(profile[prefix+'_frequency_cm'])
        _,meta,curve=path_probability(arc,V,w,curv,'sct')
        r=result['original_rows'][len(arc)//2] if name=='original' else data['transverse_rows'][len(arc)//2]
        inc=r['zpe_cm']-.5*r['frequency_cm']-.25*r['x_cm']
        output={}
        for corrected in [False,True]:
            shift=data['Pollak_scalar_cm'] if corrected else 0.;included=inc if corrected else 0.
            contact=min(local.A_cm,meta['source_top_cm']+shift-included)-10.
            variants={}
            for span in [5.,10.,20.]:
                join=PollakC1Continuation(curve,local,quantum_shift_cm=shift,source_included_shift_cm=included,
                    contact_energy_cm=contact,matching_span_cm=span,physical_threshold_cm=threshold)
                rates,errors=integrate(join,Emax,T,logqr,logtr,threshold,[contact-span,contact])
                variants[str(span)]=dict(rates=rates,quadrature_error=errors,qualification=join.qualification(Emax))
            output['with_Pollak' if corrected else 'without_Pollak']=variants
        result['SCT_tail_diagnostic'][name]=output
    return result

if __name__=='__main__':
    if '--controls-only' in sys.argv:
        p=OUT_COMPARE/'comparison.json';result=add_profile_controls(json.loads(p.read_text()))
        p.write_text(json.dumps(json_value(result),indent=2)+'\n')
    else:run()
