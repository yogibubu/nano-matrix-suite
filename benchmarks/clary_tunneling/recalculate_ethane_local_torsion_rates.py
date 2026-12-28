"""Complete ethane kinetics from the acquired fixed-local-torsion fields.

No source PES calls, new IRC geometries, or angular DVR acquisitions. Every
statistical sector and the saddle normal form use the new local SAM fields.
"""
import argparse,csv,hashlib,json,pickle,shutil,socket,subprocess,sys,time
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.constants import h,k,atomic_mass
from scipy.special import logsumexp
import qualify_ethane_local_torsion as local
import extend_polyatomic_campaign as campaign
import complete_h_c2h6_kinetics as old
from qualify_pas_hch4 import serial,KANG
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
from matrix_trinity.sonic_thermochemistry import solve_sonic_hdcpt2
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_trinity.hdc_statistical import sample_hdc_windowed_wang_landau
from matrix_kinetics.rates import HC_OVER_KB_CM_K
from compute_reference_lam_rates import occupation_domain,frozen_measure,source_path
from produce_complete_h2co_constants import production_model
from freeze_reference_sctst_sct import compute_spectra,complete_statistics
from hch4_statistical_fields import intrinsic_restriction

ROOT=local.ROOT;SOURCE=local.OUT;DATA=local.DATA;CM=local.CM
OUT=ROOT/'docs/reports/ethane_local_torsion_rates_20261026'
T=campaign.TEMPERATURES;NAMES=old.NAMES


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):Path(path).write_text(json.dumps(serial(value),indent=2,allow_nan=False)+'\n')


def initialize():
    if socket.gethostname()!='Mac.homenet.telecomitalia.it':
        raise RuntimeError('verified Mac Studio compute host required')
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ('reference_preparation.json','TS_torsion.json','TS_torsion.npz',
                 'reactant_torsion.json','reactant_torsion.npz'):
        target=OUT/name
        if target.exists():
            if digest(target)!=digest(DATA/name):raise ValueError('frozen molecular input differs: '+name)
        else:shutil.copy2(DATA/name,target)


def normal_form():
    source=SOURCE/'original_field_+0.00.npz';target=OUT/'TS_local_field_cm.npz'
    record=OUT/'TS_local_normal_form.json'
    if record.exists():
        r=json.loads(record.read_text())
        if r.get('local_source_sha256')!=digest(source):raise ValueError('different TS source field')
        if r['completed']:return
        raise ValueError('inspect incomplete saddle checkpoint before restarting')
    packet=dict(np.load(source))
    for name in ('hessian','cubic','quartic'):packet[name]=packet[name]*CM
    np.savez_compressed(target,**packet)
    campaign.ETHANE=OUT
    result=campaign.normal_form(source_field=target.name,output_stem='TS_local_normal_form')
    result.update(local_source_sha256=digest(source),local_torsion_fixed=True,
        phase_selection='geometric mass-dual relative fragment rotation; no normal-mode selection')
    save(record,result)
    if not result['completed']:raise ValueError('complete local saddle normal form failed')


def reactant_statistics():
    source=SOURCE/'original_field_reactant.npz';target=OUT/'reactant_statistics.json'
    if target.exists():
        r=json.loads(target.read_text())
        if r['source_field_sha256']!=digest(source):raise ValueError('different reactant field')
        if not r['qualified']:raise ValueError('reactant statistics did not qualify')
        return
    packet=dict(np.load(source));field=local.field_to_sonic(packet)
    vacuum=anharmonic_zero_point_energy(field)
    hdc=solve_sonic_hdcpt2(field,temperatures_K=tuple(T),partition_model='oscillator')
    model=HDCPolynomialEnergy(vacuum['zero_point_cm'],hdc.fundamentals_cm,hdc.x_matrix_cm)
    beta=HC_OVER_KB_CM_K/T;matched={}
    for shell in (4,5,6):
        m=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=shell,max_partition_states=150000)
        matched[str(shell)]={key:m[key] for key in ('log_partition','tail_fraction','explicit_state_count','maximum_explicit_quanta')}
    previous=json.loads((DATA/'reactant_statistics.json').read_text());controls=previous['controls']
    print('LOCAL_REACTANT_WL_START',controls,flush=True)
    sampled=sample_hdc_windowed_wang_landau(model,temperatures_K=tuple(T),**controls)
    reference=matched['5'];finite=reference['log_partition']+np.log1p(-reference['tail_fraction'])
    total=np.logaddexp(sampled['log_partition_vibrational'],reference['log_partition']+np.log(reference['tail_fraction']))
    error=np.expm1(sampled['log_partition_vibrational']-finite)
    shell_change=np.expm1(matched['6']['log_partition']-reference['log_partition'])
    # The same physical geometry/masses/symmetry use the archived quantum rotor.
    previous_field=dict(np.load(DATA/'reactant_SAM_field.npz'))
    if not np.allclose(previous_field['xyz'],packet['xyz'],atol=1e-12,rtol=0):
        raise ValueError('reactant rotor geometry differs')
    rotor=dict(np.load(DATA/'reactant_statistics.npz'))
    re,rw=rotor['rotation_energies_cm'],rotor['rotation_weights']
    rotation=logsumexp(np.log(rw)[None,:]-beta[:,None]*re,axis=1)
    lam=json.loads((OUT/'reactant_torsion.json').read_text())
    sampling=sampled['sampling'];rse=sampling.partition_standard_error/sampling.partition_sums
    result=dict(schema='matrix.ethane.local_torsion.reactant_statistics.v1',temperatures_K=T,
        source_field_sha256=digest(source),zero_point_cm=vacuum['zero_point_cm'],vacuum=vacuum,
        fundamentals_cm=hdc.fundamentals_cm,x_matrix_cm=hdc.x_matrix_cm,controls=controls,
        SAM_modes=17,LAM_modes=1,converged=sampled['converged'],diagnostics=sampling.diagnostics,
        complete_SAM_log_partition=total,complete_rovibrational_log_partition=total+rotation+np.array(lam['log_partition_including_LAM_ZPE']),
        WL_relative_error_same_finite_model=error,WL_relative_standard_error=rse,
        tail_shell_5_to_6_relative_change=shell_change,matched_domain_controls=matched,
        internal_rotor_symmetry_number_once=3,external_rotor_symmetry_number_once=6,
        sectors='local conditional SAM; existing periodic torsional DVR; same quantum external rotation',
        regularization='finite HDCPT2 occupation polynomial and disjoint positive last-gap infinite cones',
        qualified=bool(sampled['converged'] and max(abs(error))<.02 and max(abs(shell_change))<.01))
    np.savez_compressed(OUT/'reactant_statistics.npz',energy_bin_edges_cm=sampling.energy_bin_edges_cm,
        density_of_states=sampling.density_of_states,rotation_energies_cm=re,rotation_weights=rw)
    save(target,result);print('LOCAL_REACTANT_WL_DONE',result['qualified'],error,shell_change,flush=True)
    if not result['qualified']:raise ValueError('new local reactant statistics did not qualify')


def path_fields():
    folder=OUT/'path_fields';folder.mkdir(exist_ok=True);manifest=dict(nodes=[],failed=[])
    preparation=json.loads((DATA/'reference_preparation.json').read_text())
    source_rows={float(r['arc_A_sqrt_amu']):r for r in local.rows()}
    for arc,row in sorted(source_rows.items()):
        source=SOURCE/f'original_field_{arc:+.2f}.npz';target=folder/f'node_{arc:+.2f}.npz'
        if target.exists():
            packet=dict(np.load(target))
            if str(packet['source_field_sha256'])!=digest(source):raise ValueError('different path source field')
        else:
            packet=dict(np.load(source));active=np.arange(len(packet['hessian']))
            if arc==0:
                active=active[1:];compatible=dict(packet)
                for name in ('hessian','cubic','quartic'):compatible[name]=compatible[name]*CM
                field=intrinsic_restriction(compatible,active)
            else:field=local.field_to_sonic(packet)
            freq,displacement,*_=_modalize_sonic_field(field)
            vacuum=anharmonic_zero_point_energy(field)
            hdc=solve_sonic_hdcpt2(field,temperatures_K=tuple(T),partition_model='oscillator')
            if np.any(hdc.fundamentals_cm<=0):raise ValueError('nonpositive local path fundamental')
            linear=packet['vectors'][:,active]*np.sqrt(KANG/abs(packet['frequencies_cm'][active]))[None,:]
            vectors=linear@displacement;vectors/=np.linalg.norm(vectors,axis=0)
            packet=dict(arc=arc,xyz=packet['xyz'],tangent=np.array(row['tangent']),vectors=vectors,
                frequencies_cm=freq,zero_point_cm=vacuum['zero_point_cm'],
                fundamentals_cm=hdc.fundamentals_cm,x_matrix_cm=hdc.x_matrix_cm,
                electronic_cm=row['electronic_cm'] if 'electronic_cm' in row else
                    (float(packet['electronic_hartree'])-float(np.load(SOURCE/'original_field_+0.00.npz')['electronic_hartree']))*CM+preparation['electronic_barrier_cm'],
                source_field_sha256=digest(source),local_torsion_fixed=True)
            np.savez_compressed(target,**packet)
        manifest['nodes'].append(dict(arc=arc,file=str(target.relative_to(ROOT))))
        save(folder/'fields.json',manifest);print('LOCAL_PATH_FIELD',arc,flush=True)


def inputs():
    normal=json.loads((OUT/'TS_local_normal_form.json').read_text())
    if not normal['completed']:raise ValueError('incomplete local saddle normal form')
    nf=pickle.loads((OUT/'TS_local_normal_form.pickle').read_bytes())
    (shell,states,A,B,C),domain=occupation_domain(nf,4)
    print('LOCAL_CHANNELS',len(states),'shell',shell,flush=True)
    model=production_model(nf,0.);weights,wl=frozen_measure(model,states,shell,OUT)
    path,values,summary=source_path('H_C2H6',states,fields_directory=OUT/'path_fields')
    preparation=json.loads((OUT/'reference_preparation.json').read_text())
    lam0=preparation['TS_torsion']['ground_energy_cm']
    if abs(nf.field.barrier_energy_cm-preparation['electronic_barrier_cm']-lam0)>1e-7:
        raise ValueError('TS scalar does not contain its LAM ground energy exactly once')
    # The saddle normal form already includes this scalar once. Ethane's path
    # owner returns SAM only, so add it exactly once there as well.
    path=replace(path,adiabatic_potential_cm=path.adiabatic_potential_cm+lam0);values=values+lam0
    reactant=json.loads((OUT/'reactant_statistics.json').read_text())
    if not reactant['qualified']:raise ValueError('unqualified local reactant measure')
    R0=reactant['zero_point_cm']+preparation['reactant_torsion']['ground_energy_cm']
    rotor=dict(np.load(old.OUT/'TS_quantum_rotation.npz'))
    mu=campaign.MASSES[-1]*campaign.MASSES[:-1].sum()/campaign.MASSES.sum()*atomic_mass
    volume=1.5*np.log(h*h/(2*np.pi*mu*k*T))+np.log(1e6)
    levels=np.load(OUT/'TS_torsion.npz')['levels_cm']
    if abs(float(levels[0])-lam0)>1e-7:raise ValueError('TS DVR excitation origin differs')
    d=dict(case='H_C2H6_local_torsion',T=T,path=path,values=values,states=states,A=A,B=B,C=C,
        keep=np.ones(len(states),bool),model=model,nf=nf,maximum=shell,weights=weights,WL=wl,
        energies=R0+np.arange(0.,50000.1,10.),R0=R0,origin=R0,logvolume=volume,
        logden=np.array(reactant['complete_rovibrational_log_partition']),
        reactant_WL_RSE=np.array(reactant['WL_relative_standard_error']),
        rotation_energy=rotor['energies_cm'],rotation_weights=rotor['weights'],
        extra_spectral_sectors=[dict(label='physical local TS torsion DVR',energies_cm=levels-lam0,
            weights=np.full(len(levels),1/3),ground_included_in_source_cm=lam0)],
        allow_endpoint_maximum=True,output_directory=OUT,
        wagner=np.zeros((len(states),5001)),units='cm3 molecule^-1 s^-1')
    return d,domain,summary


def wagner(d,energy,saddle,*,output_directory=None):
    """Resume the existing isolated author worker, keeping completed rows."""
    folder=(OUT if output_directory is None else Path(output_directory))/'author_wagner';folder.mkdir(exist_ok=True)
    expected=dict(A=d['A'],B=d['B'],C=d['C'],E=energy,
        left=d['values'][0],right=d['values'][-1],R0=d['R0'])
    request=folder/'wagner_request.npz'
    if request.exists():
        old_request=np.load(request)
        if any(not np.array_equal(old_request[key],value) for key,value in expected.items()):
            raise ValueError('Wagner checkpoint has different channel inputs')
    else:
        np.savez(request,**expected)
        np.save(folder/'wagner.npy',saddle.copy())
        np.save(folder/'wagner_done.npy',np.zeros(len(d['states']),bool))
    if not np.all(np.load(folder/'wagner_done.npy')):
        with (folder/'wagner_original.log').open('a') as log:
            status=subprocess.run([sys.executable,str(ROOT/'benchmarks/clary_tunneling/compute_reference_lam_rates.py'),
                '--wagner-worker',str(request)],stdout=log,stderr=subprocess.STDOUT)
        if status.returncode or not np.all(np.load(folder/'wagner_done.npy')):
            raise ValueError('incomplete original Wagner construction; checkpoint preserved')
    return np.load(folder/'wagner.npy')


def rates():
    started=time.perf_counter();d,domain,summary=inputs()
    cache=OUT/'channel_probabilities.npz'
    numerical=hashlib.sha256(b''.join(np.asarray(d[key]).tobytes() for key in ('states','A','B','C','values','energies'))).hexdigest()
    numerical=hashlib.sha256(numerical.encode()+d['path'].effective_mass_ratio.tobytes()
        +d['path'].arc_bohr_sqrt_amu.tobytes()).hexdigest()
    statistical=hashlib.sha256(numerical.encode()+d['weights'].tobytes()+d['logden'].tobytes()).hexdigest()
    if cache.exists():
        p=np.load(cache)
        if str(p['fingerprint'])!=numerical:raise ValueError('different transmission checkpoint')
        E,table=p['energies_cm'],p['probabilities'];diagnostics=json.loads(str(p['diagnostics']))
    else:
        basecache=OUT/'base_channel_probabilities.npz'
        if basecache.exists():
            p=np.load(basecache)
            if str(p['fingerprint'])!=numerical:raise ValueError('different SCT/SCTST transmission checkpoint')
            E,table=p['energies_cm'],p['probabilities'];diagnostics=json.loads(str(p['diagnostics']))
        else:
            E,table,diagnostics=compute_spectra(d)
            np.savez_compressed(basecache,energies_cm=E,probabilities=table,
                fingerprint=numerical,diagnostics=json.dumps(serial(diagnostics)))
        table[:,2]=wagner(d,E,table[:,1])
        np.savez_compressed(cache,energies_cm=E,probabilities=table,fingerprint=numerical,diagnostics=json.dumps(serial(diagnostics)))
    raw=complete_statistics(d,E,table,save_spectra=False)
    rows=[dict(np.load(ROOT/x['file'])) for x in json.loads((OUT/'path_fields/fields.json').read_text())['nodes']]
    cvt=old.harmonic_vtst(rows);gamma=cvt['Gamma'];controls={}
    for label,settings in [('energy5',dict(de=5.)),('spatial8',dict(subdivisions=8))]:
        target=OUT/(label+'.json')
        if target.exists():
            control=json.loads(target.read_text())
            if control['input_fingerprint']!=statistical:raise ValueError('different convergence-control inputs')
        else:
            ec,pc,dc=compute_spectra(d,only_hybrid=True,**settings)
            rc=complete_statistics(d,ec,pc,save_spectra=False)
            control=dict(rates=rc['rates'][0],relative_change=rc['rates'][0]/raw['rates'][3]-1,
                diagnostics=dc,input_fingerprint=statistical)
            save(target,control)
        controls[label]=control
    previous=json.loads((old.OUT/'rates.json').read_text())
    previous_full=json.loads((old.OUT/'full_pa_rate_comparison.json').read_text())
    references=json.loads((DATA/'published_reference_rates.json').read_text())
    result=dict(schema='matrix.ethane.local_torsion.complete_rates.v1',names=NAMES,temperatures_K=T,
        raw_rates=raw['rates'],raw_replica_rates=raw['replica_rates'],Gamma_harmonic=gamma,
        hybrid_with_VTST=raw['rates'][3]*gamma,units=d['units'],
        previous_normal_mode_full_quartic_rates=previous_full['full_reference_rates'],
        relative_change_from_previous_normal_mode_full_quartic_rates=raw['rates']/np.array(previous_full['full_reference_rates'])-1,
        previous_normal_mode_reduced_derivative_rates=previous['raw_rates'],
        references=references,occupation_domain=domain,source_summary=summary,
        explicit_channels=len(d['states']),occupation_cutoff=d['maximum'],
        WL=d['WL'],combined_WL_RSE=np.hypot(raw['WL_relative_standard_error'],d['reactant_WL_RSE']),
        tail_fraction=raw['tail_fraction'],controls=controls,diagnostics=diagnostics,
        complete_statistics=raw,reactant_ground_cm=d['R0'],
        TS_LAM_ground_once_cm=d['extra_spectral_sectors'][0]['ground_included_in_source_cm'],
        model='local geometric torsion; conditional internal SAM; full quartic Miller SCTST; SCT outer continuation',
        source_PES='original C2H6H-rev2019.f',source_DOI='10.1039/D0CP02238A',
        source_field_sha256={p.name:digest(p) for p in SOURCE.glob('original_field_*.npz')},
        separation='independent local SAM, existing fitted periodic DVR, quantum external rotation',
        new_source_PES_calls=0,new_DVR_angles=0,new_IRC_centers=0,
        original_Wagner_code_used=True,absolute_accuracy_qualified=False,elapsed_seconds=time.perf_counter()-started)
    save(OUT/'rates.json',result)
    with (OUT/'rates.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(['T_K',*NAMES,'Gamma_harmonic','hybrid_with_VTST'])
        for j,t in enumerate(T):writer.writerow([t,*raw['rates'][:,j],gamma[j],raw['rates'][3,j]*gamma[j]])
    comparison=[]
    for j,t in enumerate(T):
        for method in ('CVT_LAT','RPMD','experiment'):
            if method=='experiment':value=references['experimental_table_entries'].get(str(int(t)))
            else:
                index=np.flatnonzero(np.array(references['temperatures_K'])==t)
                value=references[method][index[0]] if len(index) else None
            if value is None:continue
            comparison.append(dict(T_K=t,reference=method,reference_rate=value,
                **{name:raw['rates'][i,j] for i,name in enumerate(NAMES)},
                hybrid_error_percent=100*(raw['rates'][3,j]/value-1),
                hybrid_VTST_error_percent=100*(raw['rates'][3,j]*gamma[j]/value-1)))
    save(OUT/'reference_comparison.json',comparison)
    with (OUT/'reference_comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparison[0]),lineterminator='\n');writer.writeheader();writer.writerows(comparison)
    print('LOCAL_ETHANE_RATES',raw['rates'],'GAMMA',gamma,flush=True)


def convolution():
    """Independent microcanonical SAM--DVR--rotation convolution check."""
    d,_,_=inputs();p=np.load(OUT/'channel_probabilities.npz')
    value=complete_statistics(d,p['energies_cm'],p['probabilities'],save_spectra=True)
    reference=json.loads((OUT/'rates.json').read_text())
    same=np.asarray(value['rates'])/np.asarray(reference['raw_rates'])-1
    if np.max(abs(same))>1e-12:raise ValueError('canonical rate changed during spectral validation')
    result=dict(schema='matrix.ethane.local_torsion.spectral_convolution.v1',
        temperatures_K=T,names=NAMES,canonical_rates=value['rates'],
        independently_convolved_rates=value['convolved_microcanonical_rates'],
        microcanonical_canonical_relative_difference=value['microcanonical_canonical_relative_difference'],
        unchanged_canonical_rates_relative_difference=same,
        density_source='new frozen Wang-Landau SAM occupation measure',
        convolution='positive direct SAM + physical torsional DVR + quantum external rotation',
        spectral_bin_width_cm=10.,symmetry_numbers_applied_once=True)
    save(OUT/'spectral_convolution_validation.json',result)
    print('LOCAL_SPECTRAL_CONVOLUTION',result['microcanonical_canonical_relative_difference'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['normal','reactant','path','rates','convolution'],required=True)
    phase=parser.parse_args().phase;initialize()
    {'normal':normal_form,'reactant':reactant_statistics,'path':path_fields,'rates':rates,'convolution':convolution}[phase]()
