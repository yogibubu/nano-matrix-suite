"""SCTST/SCT kinetic references with explicit SAM--LAM--rotation convolution.

Reuse the shared core, SCT kernel, WL sampler, positive occupation reservoirs
and spectral convolution. The only molecular inputs are the finite frozen
published-PES fields and the independent, already fitted LAM DVR spectra.
"""
import argparse,ctypes,json,pickle,subprocess,sys,time,hashlib,csv
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.constants import h,k,atomic_mass
from complete_reference_lam_paths import ROOT,DIRECTORY,DEST,SPECS,serial
from freeze_reference_sctst_sct import compute_spectra,complete_statistics
from produce_complete_h2co_constants import production_model
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.mixed_statistical import occupation_shells
from matrix_trinity.statistical_partition import matched_occupation_partition,matched_occupation_energies
from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
from matrix_gf.tunneling_path import InternalPathGeometry
from matrix_kinetics.advanced_tunneling import build_sct_path
from matrix_kinetics.rates import HC_OVER_KB_CM_K
from wagner2013_reference import compile_reference,PARAMETERS,AUTHOR_KCAL_PER_CM,SHA256 as WAGNER_SHA

T=np.array([200.,250.,300.,400.,500.,600.,800.,1000.])
NAMES=['SCT','SCTST','Wagner','SCTST+SCT']


def occupation_domain(nf,maximum):
    """Largest COMPLETE shell admitting the prescribed local increasing core.

    States beyond it remain in disjoint harmonic occupation reservoirs. They
    are not assigned zero weight, and no negative slope is made positive.
    """
    audit=[];chosen=None
    for shell in range(maximum+1):
        n=len(nf.field.signed_frequencies_cm)-1;states=np.array(list(occupation_shells(n,shell)),int)
        lo=production_model(nf,-1).energies(states);A=production_model(nf,0).energies(states);hi=production_model(nf,1).energies(states)
        B=(hi-lo)/2;C=(hi+lo)/2-A
        try:matched_occupation_partition(production_model(nf,0),inverse_temperatures=HC_OVER_KB_CM_K/T,max_total_quanta=shell);positive=True
        except ValueError:positive=False
        good=bool(np.all(B>0)and np.all(C>0)and positive)
        audit.append(dict(shell=shell,states=len(states),nonpositive_slope_states=int(sum(B<=0)),nonpositive_C_states=int(sum(C<=0)),positive_occupation_domain=positive,admitted=good))
        if good and all(row['admitted']for row in audit):chosen=(shell,states,A,B,C)
    if chosen is None:raise ValueError('ground SCTST core is inadmissible; no surrogate or sign repair')
    return chosen,audit


def source_path(case,states,*,fields_directory=None):
    folder=DEST/case/'owner_aligned_fields' if fields_directory is None else Path(fields_directory)
    manifest=json.loads((folder/'fields.json').read_text())
    rows=[dict(np.load(ROOT/x['file']))for x in manifest['nodes']];rows.sort(key=lambda x:float(x['arc']))
    center=next(i for i,r in enumerate(rows)if float(r['arc'])==0.)
    if center==0 or center==len(rows)-1:raise ValueError('two-sided source path required')
    # Physical source vector frame is the original archived IRC frame.
    for sign in [-1,1]:
        last=rows[center]['vectors']
        for r in sorted([x for x in rows if sign*float(x['arc'])>0],key=lambda x:abs(float(x['arc']))):
            order=linear_sum_assignment(-abs(last.T@r['vectors']))[1]
            for key in ['frequencies_cm','fundamentals_cm']:r[key]=r[key][order]
            r['x_matrix_cm']=r['x_matrix_cm'][np.ix_(order,order)];r['vectors']=r['vectors'][:,order];last=r['vectors']
    s=np.array([float(r['arc'])/.529177210903 for r in rows]);tangent=np.array([r['tangent']for r in rows]);cur=np.gradient(tangent,s,axis=0,edge_order=2)
    cur-=np.sum(cur*tangent,axis=1)[:,None]*tangent
    geom=[];values=[];regularization=[];missing=[]
    lam0=json.loads((DIRECTORY/case/'TS_torsion_DVR.json').read_text())['ground_energy_cm']if case=='OH_CH4'else 0.
    for i,r in enumerate(rows):
        comp=r['vectors'].T@cur[i];retained=r['vectors']@comp
        missing.append(float(np.linalg.norm(cur[i]-retained)))
        geom.append(InternalPathGeometry(tangent[i],retained,comp,r['vectors'],r['frequencies_cm'],float(np.linalg.norm(comp)),0.,'frozen IRC / owner-aligned Cs SAM field','curvilinear_surface'))
        model=HDCPolynomialEnergy(float(r['electronic_cm']+r['zero_point_cm']+lam0),r['fundamentals_cm'],r['x_matrix_cm'])
        for shell in range(int(max(states.sum(axis=1))),-1,-1):
            try:
                m=matched_occupation_partition(model,inverse_temperatures=HC_OVER_KB_CM_K/T,max_total_quanta=shell)
                energy=matched_occupation_energies(model,states,m);break
            except ValueError:continue
        else:raise ValueError('no positive source occupation reservoir')
        values.append(energy);regularization.append(dict(arc_A_sqrt_amu=float(r['arc']),low_HDC_shell=shell))
    electronic=np.array([r['electronic_cm']for r in rows]);vac=np.array([r['zero_point_cm']+lam0 for r in rows])
    path=build_sct_path(s,electronic,geom,transverse_zero_point_cm=vac,basis_id=case+':owner_SMITH_Cs:SAM_LAM',allow_subbarrier_extrema=True)
    return path,np.array(values),dict(nodes=len(rows),arc_A_sqrt_amu=[float(r['arc'])for r in rows],
        occupation_regularization=regularization,LAM_ground_included_in_source_once_cm=lam0,
        maximum_unrepresented_curvature_norm=max(missing),rejected_field_diagnostics=manifest['failed'])


def frozen_measure(model,states,shell,folder):
    fingerprint=hashlib.sha256(model.fundamentals_cm.tobytes()+model.x_matrix_cm.tobytes()+states.tobytes()).hexdigest()
    cache=folder/'frozen_WL_measure.npz';report=folder/'frozen_WL_measure.json'
    if cache.exists():
        meta=json.loads(report.read_text())
        if meta['fingerprint']!=fingerprint:raise ValueError('frozen WL input identity differs')
        return np.load(cache)['weights'],meta
    lookup={tuple(s):i for i,s in enumerate(states)}
    def indicator(rows):
        out=np.zeros((len(rows),len(states)));out[np.arange(len(rows)),[lookup[tuple(n)]for n in rows]]=1.;return out
    controls=dict(energy_bins=96,window_bins=48,ladders=8,adaptation_steps=1000000,measurement_steps=4500000,
        burn_in_steps=50000,target_log_modification_factor=.001,observable_stride=512,
        energy_max_cm=_certified_polynomial_cutoff(model.fundamentals_cm,model.x_matrix_cm,None,shell)[1])
    sample=sample_integer_windowed_wang_landau(model.fundamentals_cm,model.x_matrix_cm,inverse_temperatures=HC_OVER_KB_CM_K/T,
        max_total_quanta=shell,observables={'occupation_measure':indicator},seed=917371,**controls)
    if not sample.diagnostics['measurement_complete']or sample.diagnostics['energy_range_truncated']:raise ValueError('incomplete frozen WL measure')
    rho=sample.diagnostics['density_of_states_by_ladder'];means=sample.microcanonical_properties['occupation_measure']['mean_by_ladder'].real.copy()
    means[:,0,:]=0.;means[:,0,0]=1.
    if np.any((rho>1e-10)&~np.all(np.isfinite(means),axis=2)):raise ValueError('unmeasured nonempty occupation bin')
    weights=np.einsum('lb,lbs->ls',rho,np.nan_to_num(means))
    metadata=dict(fingerprint=fingerprint,controls=controls,converged=sample.diagnostics['converged'],measurement_complete=True,
        occupation_state_count=len(states),ground_weight_by_ladder=weights[:,0])
    np.savez_compressed(cache,weights=weights,density_by_ladder=rho,states=states)
    report.write_text(json.dumps(serial(metadata),indent=2)+'\n');return weights,metadata


def input_data(case,maximum=None):
    folder=DEST/case;source=DIRECTORY/case
    nf=pickle.loads((folder/'owner_aligned_fields/normal_form.pickle').read_bytes());maximum=(4 if case=='H_NH3'else 3)if maximum is None else maximum
    (shell,states,A,B,C),domain=occupation_domain(nf,maximum)
    print(case,'joint positive domain shell',shell,'states',len(states),'audit',domain,flush=True)
    path,values,psummary=source_path(case,states);model=production_model(nf,0.)
    weights,wl=frozen_measure(model,states,shell,folder)
    stat=json.loads((source/'complete_statistics.json').read_text());reference=json.loads((source/'references.json').read_text())
    re=np.load(source/'quantum_rotation_spectra.npz');masses=np.array(SPECS[case]['masses']);ids=reference['reactant_molecular_indices'];m1=masses[ids].sum();m2=masses.sum()-m1;mu=m1*m2/(m1+m2)*atomic_mass
    volume=1.5*np.log(h*h/(2*np.pi*mu*k*T))+np.log(1e6)+np.log(stat['electronic_spin_orbit_rate_factor'])
    R0=json.loads((source/'reactant_bound_hdc.json').read_text())['zero_point_cm'];extra=[]
    if case=='H_NH3':
        inv=json.loads((source/'inversion_DVR.json').read_text());R0+=inv['ground_energy_cm']
        rse=np.array(json.loads((source/'reactant_SAM_statistics.json').read_text())['WL_relative_standard_error'])
    else:
        R0+=json.loads((source/'OH_bound_hdc.json').read_text())['zero_point_cm']
        torsion=json.loads((source/'TS_torsion_DVR.json').read_text());levels=np.load(source/'TS_torsion_DVR.npz')['levels_cm'];exc=levels-levels[0]
        if min(exc)<-1e-9:raise ValueError('invalid LAM excitation origin')
        extra=[dict(label='LAM torsion',energies_cm=np.maximum(exc,0.),weights=np.full(len(exc),1/3),ground_included_in_source_cm=torsion['ground_energy_cm'])]
        rse=np.hypot(json.loads((source/'reactant_SAM_statistics.json').read_text())['WL_relative_standard_error'],json.loads((source/'OH_reactant_SAM_statistics.json').read_text())['WL_relative_standard_error'])
    E=R0+np.arange(0.,50000.1,10.)
    return dict(case=case,T=T,path=path,allow_endpoint_maximum=True,states=states,values=values,A=A,B=B,C=C,keep=np.ones(len(states),bool),
        output_directory=folder,weights=weights,model=model,maximum=shell,energies=E,R0=R0,origin=R0,
        rotation_energy=re['TS_energies_cm'],rotation_weights=re['TS_weights'],
        extra_spectral_sectors=extra,logden=np.array(stat['complete_reactant_log_partition']),logvolume=volume,
        wagner=np.zeros((len(states),len(E))),source_summary=psummary,occupation_domain=domain,WL=wl,
        reactant_WL_RSE=rse,nf=nf,units='cm3 molecule^-1 s^-1')


def wagner_worker(request_path):
    r=np.load(request_path);lib=ctypes.CDLL(str(compile_reference()));D=ctypes.c_double
    table=np.load(Path(request_path).with_name('wagner.npy'),mmap_mode='r+');done=np.load(Path(request_path).with_name('wagner_done.npy'),mmap_mode='r+')
    for j in range(len(r['A'])):
        if done[j]:continue
        A,B,C,left,right,R0=[float(r[k][j])if k!='R0'else float(r[k])for k in ['A','B','C','left','right','R0']]
        high=max(left,right,R0);low=max(min(left,right),R0);E=r['E'];mask=(E>high)&(E<A)
        if mask.any():
            pars={key:D(0.)for key in PARAMETERS};initial=dict(v1=(A-high)*AUTHOR_KCAL_PER_CM,rho=np.sqrt((A-low)/(A-high)),amass=1.,hwf=B,d=B*B/(4*C)*AUTHOR_KCAL_PER_CM)
            for key,value in initial.items():pars[key]=D(value)
            lib.papprep_(*[ctypes.byref(pars[key])for key in PARAMETERS])
            for index in np.flatnonzero(mask):
                args=dict(pars,egy=D((E[index]-high)*AUTHOR_KCAL_PER_CM),theta=D(),prob=D(),probc=D())
                order='egy Db v1 rho headr headp headb zbr zbp zrb zpb theta fpia prob probc'.split()
                lib.thetamaker_(*[ctypes.byref(args[key])for key in order]);p=args['probc'].value
                if not np.isfinite(p)or not 0<=p<=1:raise ValueError('invalid original Wagner probability')
                table[j,index]=p
        done[j]=True;table.flush();done.flush()


def run(case,controls=False):
    folder=DEST/case;folder.mkdir(parents=True,exist_ok=True);started=time.perf_counter();d=input_data(case)
    E,table,diagnostics=compute_spectra(d)
    # Common finite lead convention; orient the author's comparator exoergically
    # even for a forward endoergic reaction, keeping the FORWARD denominator.
    np.save(folder/'wagner.npy',table[:,1]);np.save(folder/'wagner_done.npy',np.zeros(len(d['states']),bool))
    req=folder/'wagner_request.npz';np.savez(req,A=d['A'],B=d['B'],C=d['C'],E=E,left=d['values'][0],right=d['values'][-1],R0=d['R0'])
    with (folder/'wagner_original.log').open('w')as log:
        w=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--wagner-worker',str(req)],stdout=log,stderr=subprocess.STDOUT)
    complete=bool(w.returncode==0 and np.all(np.load(folder/'wagner_done.npy')))
    names=NAMES
    if complete:table[:,2]=np.load(folder/'wagner.npy')
    else:
        print(case,'Wagner author construction incomplete; no substituted comparator',flush=True)
        table=table[:,[0,1,3]];names=[NAMES[i]for i in [0,1,3]]
    result=complete_statistics(d,E,table)
    hybrid=names.index('SCTST+SCT');result.update(case=case,names=names,temperatures_K=T,units=d['units'],
        source_PES=SPECS[case]['file'],source_DOI=SPECS[case]['doi'],coordinate_contract='current owner chemical-analysis SMITH, maximum Cs',
        source_summary=d['source_summary'],occupation_domain_screening=d['occupation_domain'],frozen_WL=d['WL'],
        additional_Pollak_shift=False,source_LAM_DVR_plan_changed=False,new_QM_points=0,
        SAM_LAM_coupling='separable frozen TS torsion for OH_CH4; reactant inversion DVR for NH3',
        LAM_ground_energy_included_once=True,rotation='positive quantum B0 spectral convolution, separable',
        extra_spectral_sectors=[{k:v for k,v in x.items()if k not in ['energies_cm','weights']}for x in d['extra_spectral_sectors']],
        higher_occupations='infinite disjoint harmonic reservoirs beyond largest complete positive-slope low HDC shell; no occupation state is assigned zero weight',
        wagner_complete=complete,Wagner_source_sha256=WAGNER_SHA,Wagner_convention='same finite channel leads, high/low orientation, forward reactant denominator unchanged',
        reactant_WL_relative_standard_error=d['reactant_WL_RSE'],combined_WL_relative_standard_error=np.hypot(result['WL_relative_standard_error'],d['reactant_WL_RSE']),
        absolute_molecular_accuracy_qualified=False,finite_path_support=True,
        source_endpoint_maximum_channels=int(np.count_nonzero(np.isin(np.argmax(d['values'],axis=0),[0,len(d['values'])-1]))),protocol='same C2 SCTST core/SCT tails, inner=.1 outer=.8')
    if controls:
        result['controls']={}
        for label,settings in [('spatial8',dict(subdivisions=8)),('energy5',dict(de=5.)),('switch_inner',dict(inner=.08,outer=.75)),('switch_outer',dict(inner=.12,outer=.85))]:
            ec,tc,_=compute_spectra(d,only_hybrid=True,**settings);rc=complete_statistics(d,ec,tc,save_spectra=False)
            result['controls'][label]=dict(rates=rc['rates'][0],relative_change=rc['rates'][0]/result['rates'][hybrid]-1)
    result['elapsed_seconds']=time.perf_counter()-started
    (folder/'rates.json').write_text(json.dumps(serial(result),indent=2,allow_nan=False)+'\n')
    with (folder/'rates.csv').open('w')as f:
        writer=csv.writer(f);writer.writerow(['T_K',*names])
        for i,t in enumerate(T):writer.writerow([t,*result['rates'][:,i]])
    print(case,'RATES',result['rates'],'seconds',result['elapsed_seconds'],flush=True);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case',choices=list(SPECS),nargs='?');p.add_argument('--controls',action='store_true');p.add_argument('--wagner-worker');args=p.parse_args()
    if args.wagner_worker:wagner_worker(args.wagner_worker)
    else:run(args.case,args.controls)
