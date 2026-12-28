#!/usr/bin/env python3
"""Reuse the qualified five-mode spectrum for residual TI sampling and TD checks."""
import argparse,hashlib,json,os,resource,signal,socket,sys,time
from pathlib import Path


def load_observable(campaign,overlay,joint,reference):
    import numpy as np
    from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
    from matrix_trinity.vibronic_contracted_rates import ContractedSpectatorObservable
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum,PreparedGaussianSpectrum
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
    ref=json.loads((reference/'result.json').read_text());parent=json.loads((joint/'result.json').read_text())
    if not ref['completed'] or ref['accuracy_kind']!='basis' or ref['expanded_raw_ho_cap']!=8:
        raise ValueError('completed raw8/GH10 five-mode reference required')
    cs=load_gaussian_spectrum(campaign/'controls/S0-E50000/prepared-spectrum')
    if cs.hamiltonian_sha256!=ref['core_hamiltonian_sha256']:raise ValueError('core spectrum identity differs')
    with np.load(campaign/'controls/S0-E50000/basis.npz') as data:cb=data['basis']
    with np.load(reference/'block-states.npz') as data:
        bb=data['common_basis'];be=data['new_energies_cm'];bv=data['new_vectors']
    product=ContractedModeProduct(cs.energies_cm,cs.eigenvectors,be,ref['contracted_energy_ceiling_cm'],
        maximum_states=30000,maximum_workspace_bytes=64*1024**3)
    target=next(r['maximum_target_cm'] for r in parent['stages'] if r['stage']=='TI doorway preflight')
    sigma=50/(2*np.sqrt(2*np.log(2)))
    identity={k:ref[k] for k in ('field_sha256','frame_sha256','core_hamiltonian_sha256',
        'expanded_raw_ho_cap','added_quadrature_order','retained_levels','contracted_energy_ceiling_cm')}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    with np.load(reference/'expanded-spectrum.npz') as data:
        spectrum=PreparedGaussianSpectrum(data['energies_cm'],data['eigenvectors'],target+10*sigma,digest,{})
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));rotation,shift,*_=aligned_model_inputs(s,t)
    gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,rotation,
        np.sqrt(t.harmonic_frequencies_cm)*shift,gap,np.zeros(3),np.zeros((3,27)))
    with np.load(campaign/'controls/T1-initial.npz') as data:
        initial=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],{})
    initial=embed_variational_states(initial,t.harmonic_frequencies_cm,[9,18,22])
    observable=ContractedSpectatorObservable(model,initial,cb,[19,21,22],bb,[16,20],bv,
        product,spectrum,46.6/CM_PER_HARTREE,gaussian_sigma_cm=sigma,matrix_zero_tolerance=1e-5,
        maximum_workspace_bytes=8*1024**3,workers=32)
    return observable,ref


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','overlay','joint','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:32])
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    from threadpoolctl import threadpool_limits
    from scipy.special import erfcinv
    sys.path[:0]=[str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
    sys.path.insert(1,str(a.campaign/'benchmarks/sati_4pyrone_composite'))
    from matrix_sentinel.quantum_importance import sample_integer_occupation_residual_importance
    from matrix_trinity.vibronic_td_rates import prepared_spectator_filtered_rate
    from matrix_trinity.quantum_dynamics import PHASE_PER_CM_FS
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from run_joint_native_block import safe
    started=time.perf_counter();report=dict(completed=False,memory_gib=128,threads=32,
        new_eigenpairs=0,new_electronic_points=0,stages=[],samples_per_replica=512,replicas=16,
        seed=325102601,known_support_frozen_before_production=True,proposal_frozen_before_production=True)
    def save(name,data):
        path=a.output/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def stage(name,**data):
        row=dict(stage=name,elapsed_seconds=time.perf_counter()-started,**data)
        report['stages'].append(row);save('progress.json',report);print(json.dumps(safe(row)),flush=True)
    def expired(*_):raise TimeoutError('600 second fixed-spectrum sampling budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(600)
    try:
        with threadpool_limits(32):
            obs,ref=load_observable(a.campaign,a.overlay,a.joint,a.reference)
            old=json.loads((a.reference/'packet-values.json').read_text())
            states=np.asarray(old['occupations'],int);values=np.array([v['expanded'] for v in old['values']])
            audit=np.argsort(values)[-3:]
            error=float(np.max(abs(obs.anharmonic(states[audit])-values[audit]))*GOLDEN_RULE_FACTOR)
            if error>1e-6:raise ArithmeticError('general contracted observable does not reproduce frozen cache')
            cache={tuple(row):float(value) for row,value in zip(states,values)}
            report.update(model_key=obs.persistent_model_key,field_sha256=ref['field_sha256'],
                frame_sha256=ref['frame_sha256'],core_hamiltonian_sha256=ref['core_hamiltonian_sha256'],
                previous_rate_s_1=ref['rates']['expanded']['rate_s_1'],known_states=len(states),
                known_sum_s_1=float(values.sum()*GOLDEN_RULE_FACTOR),maximum_cached_audit_difference_s_1=error)
            stage('frozen support and general observable qualified',known_states=len(states),known_sum_s_1=report['known_sum_s_1'])
            def callback(rows):
                pending=np.array([row for row in rows if tuple(row) not in cache],int)
                if len(pending):
                    for row,value in zip(pending,obs.anharmonic(pending)):cache[tuple(row)]=float(value)
                return np.array([cache[tuple(row)] for row in rows])
            proposal=ref['importance']['diagnostics']
            means=np.maximum(ref['importance']['estimates']['expanded']['weighted_occupation_means'],.02)
            common=dict(proposal_means=means,defensive_means=np.maximum(proposal['defensive_means'],proposal['proposal_means']),
                poisson_fraction=proposal['poisson_fraction'],defensive_fraction=proposal['defensive_fraction'],
                max_total_quanta=45,energy_max_cm=50000.,replicas=16,samples_per_replica=512,batch_size=8,seed=325102601)
            sample=sample_integer_occupation_residual_importance(obs.frequencies_cm,np.zeros((len(obs.frequencies_cm),)*2),
                known_states=states,known_values={'native':values},observables={'native':callback},**common)
            e=sample['estimates']['native'];rate=GOLDEN_RULE_FACTOR*e['mean']
            se=GOLDEN_RULE_FACTOR*max(e['standard_error'],e['iid_standard_error'])
            report.update(importance=sample,rate_s_1=rate,statistical_standard_error_s_1=se,
                relative_statistical_standard_error=se/rate,new_cached_states=len(cache)-len(states))
            save('packet-values.json',dict(occupations=list(cache),values=list(cache.values())))
            save('sampling-complete.json',report)
            stage('independent residual TI complete',rate_s_1=rate,standard_error_s_1=se,relative_error=se/rate)
            selected=np.unique(np.r_[np.argsort(values)[-3:],np.argmax(states.sum(axis=1))])
            check_states=np.unique(np.vstack([np.zeros((1,len(obs.frequencies_cm)),int),states[selected]]),axis=0)
            door=obs.conditional_doorways(check_states);target=door['initial_energy_cm']-door['spectator_energies_cm']
            ti=obs.prepared_spectrum.evaluate(door['source_hartree'],target,sigma_cm=obs.sigma,
                tolerance_per_strength=1e-18,workers=32)
            if not np.all(ti['accepted']):raise ArithmeticError('selected TI spectrum tail not accepted')
            ti_rate=GOLDEN_RULE_FACTOR*float(np.sum(ti['densities_per_cm']))
            allowance=max(.001,1e-7*abs(ti_rate))
            peak=GOLDEN_RULE_FACTOR*float(np.sum(abs(door['source_hartree'])**2))/(obs.sigma*np.sqrt(2*np.pi))
            minimum=np.sqrt(2)*erfcinv(min(.01*allowance/peak,1.))/(obs.sigma*PHASE_PER_CM_FS)
            times=np.arange(4*int(np.ceil(minimum))+1025)*.25
            td=prepared_spectator_filtered_rate(obs.prepared_spectrum,door['source_hartree'],times,
                target_energies_cm=target,source_coordinate_id=obs.active_hamiltonian_sha256,
                gaussian_sigma_cm=obs.sigma,maximum_workspace_bytes=512*1024**2)
            comparisons={key:dict(rate_s_1=td[key],difference_from_ti_s_1=td[key]-ti_rate)
                for key in ('rate_s_1','coarse_grid_rate_s_1','shorter_window_rate_s_1')}
            report['td_check']=dict(scope='selected conditional sum, not a total five-mode TD rate',
                spectator_occupations=check_states,ti_rate_s_1=ti_rate,comparisons=comparisons,
                comparison_allowance_s_1=allowance,diagnostics=td['diagnostics'],
                passed=all(abs(value['difference_from_ti_s_1'])<=allowance for value in comparisons.values()))
            np.savez(a.output/'selected-doorways.npz',occupations=check_states,sources=door['source_hartree'],target_energies_cm=target)
            if not report['td_check']['passed']:raise ArithmeticError('selected TI/TD check failed')
            report['completed']=True;stage('fixed-spectrum sampling and selected TI/TD check complete')
    except Exception as error:report.update(failed=True,reason=str(error));raise
    finally:
        report['elapsed_seconds']=time.perf_counter()-started;save('result.json',report);signal.alarm(0)


if __name__=='__main__':main()
