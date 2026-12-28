#!/usr/bin/env python3
"""Effective independent-1D eigenenergy correction around the qualified native block.

Retains harmonic overlap labels and Duschinsky; no anharmonic spectator
wavefunction correction is claimed. Existing general tools own all numerics.
"""
import argparse,json,os,resource,signal,socket,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','overlay','joint','reference','sampling','ladders','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--preflight',action='store_true')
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
    from matrix_trinity.vibronic_independent_modes import EnergyCorrectedSpectatorObservable,qualify_independent_ladders
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates,gaussian_number_moment
    from matrix_trinity.vibronic_td_rates import prepared_spectator_filtered_rate
    from matrix_trinity.quantum_dynamics import PHASE_PER_CM_FS
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
    from refine_joint_native_sampling import load_observable
    from run_joint_native_block import safe
    started=time.perf_counter();report=dict(completed=False,preflight_only=a.preflight,memory_gib=128,threads=32,
        new_eigenpairs_of_coupled_block=0,new_electronic_points=0,stages=[],
        model='effective independent ZAFF 1D eigenenergies with harmonic overlap labels and Duschinsky',
        anharmonic_spectator_wavefunctions_in_overlaps=False,intermode_spectator_couplings_included=False)
    def save(name,data):
        path=a.output/name;tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def stage(name,**data):
        row=dict(stage=name,elapsed_seconds=time.perf_counter()-started,**data)
        report['stages'].append(row);save('progress.json',report);print(json.dumps(safe(row)),flush=True)
    def expired(*_):raise TimeoutError('1200 second fixed-spectrum diagonal spectator budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(1200)
    try:
        with threadpool_limits(32):
            obs,ref=load_observable(a.campaign,a.overlay,a.joint,a.reference)
            ladder_report=json.loads((a.ladders/'report.json').read_text())
            if not ladder_report['completed']:raise ValueError('completed independent ladders required')
            s0_metadata=next(s for s in ladder_report['states'] if s['state']=='S0')
            if s0_metadata['field_sha256']!=ref['field_sha256']:raise ValueError('independent S0 field differs')
            sampling=json.loads((a.sampling/'result.json').read_text())
            if not sampling['completed'] or sampling['model_key']!=obs.persistent_model_key:
                raise ValueError('completed identical coupled-model sampling required')
            states={};initial_shifts={};frequency_deviations={}
            for cap in (96,128):
                with np.load(a.ladders/f'S0-ho{cap}.npz') as data:
                    mapping={int(m):i for i,m in enumerate(data['modes'])};selected=[];deviation=0.
                    for mode,frequency in zip(obs.spectator_modes,obs.frequencies_cm):
                        i=mapping[int(mode)];deviation=max(deviation,float(abs(data['frequencies_cm'][i]-frequency)))
                        selected.append(FiniteVibrationalStates(data[f'basis_{i}'],data[f'energies_{i}'],data[f'vectors_{i}'],
                            np.array([frequency]),dict(mode_1based=int(mode+1),raw_ho_cap=cap)))
                    if deviation>1e-6:raise ValueError('1D and overlap modal frequency references differ')
                    states[cap]=selected;frequency_deviations[cap]=deviation
                with np.load(a.ladders/f'T1-ho{cap}.npz') as data:
                    shift=sum(float(data[f'energies_{i}'][0]-.5*frequency) for i,frequency in enumerate(data['frequencies_cm']))
                    if set(map(int,data['modes']))!=set(range(27))-{9,18,22}:
                        raise ValueError('initial independent modes do not complement the coupled T1 core')
                    initial_shifts[cap]=shift
            maxima=np.minimum(45,np.floor(np.nextafter(50000.,0.)/obs.frequencies_cm).astype(int))
            qualification=qualify_independent_ladders(states[96],states[128],maxima,
                energy_tolerance_cm=.01,minimum_fidelity=.99999)
            prefixes=qualification['maximum_qualified_occupations']
            if np.any(prefixes<0):raise ValueError('independent ground level does not qualify')
            report.update(ladder_qualification=qualification,initial_spectator_zpe_shifts_cm=initial_shifts,
                source_to_overlap_frequency_maximum_deviation_cm=frequency_deviations,
                diagonal_modes_S0_1based=(obs.spectator_modes+1).tolist(),diagonal_modes_T1_1based=(np.setdiff1d(np.arange(27),[9,18,22])+1).tolist())
            peak=GOLDEN_RULE_FACTOR*abs(obs.coupling_hartree)**2/(obs.sigma*np.sqrt(2*np.pi))
            tails=[]
            for column in np.flatnonzero(prefixes<maxima):
                attempts=[]
                for weight in (.5,1.,1.5,2.):
                    weights=np.zeros(27);weights[obs.spectator_modes[column]]=weight
                    try:
                        moment=gaussian_number_moment(obs.kernel.matrix,obs.kernel.linear,np.log(obs.kernel.ground),
                            obs.initial,final_log_weights=weights)
                    except (ValueError,FloatingPointError) as error:
                        attempts.append(dict(log_weight=weight,unavailable=str(error)));continue
                    bound=peak*moment['moment']*np.exp(-weight*(prefixes[column]+1))
                    attempts.append(dict(log_weight=weight,rate_bound_s_1=bound,moment=moment))
                    if bound<.1:break
                finite=[row for row in attempts if 'rate_bound_s_1' in row]
                if not finite or min(row['rate_bound_s_1'] for row in finite)>=.1:
                    raise ValueError('unqualified independent eigenlevels have no negligible analytic tail bound')
                tails.append(dict(mode_1based=int(obs.spectator_modes[column]+1),maximum_qualified_occupation=int(prefixes[column]),
                    bound_s_1=min(row['rate_bound_s_1'] for row in finite),attempts=attempts))
            report['excluded_unqualified_sector_bounds']=tails
            report['excluded_rate_upper_bound_s_1']=sum(row['bound_s_1'] for row in tails)
            report['tail_bound_scope']='supplied Gaussian generator and finite initial state; floating point enclosure excluded'
            adapters={cap:EnergyCorrectedSpectatorObservable(obs,states[cap],initial_energy_shift_cm=initial_shifts[cap],
                maximum_cached_states=16384) for cap in (96,128)}
            report['diagonal_model_diagnostics']={cap:adapter.diagnostics for cap,adapter in adapters.items()}
            stage('independent ladders and analytic domain tails qualified',tail_bound_s_1=report['excluded_rate_upper_bound_s_1'])
            if a.preflight:
                report['completed']=True;return
            old=json.loads((a.sampling/'packet-values.json').read_text())
            known=np.asarray(old['occupations'],int);known_base=np.asarray(old['values'],float)
            if np.any(known>prefixes):raise ValueError('known support intersects the explicitly excluded sector')
            cache={};last_progress=[0]
            def values(rows):
                pending=list(dict.fromkeys(tuple(map(int,row)) for row in rows if tuple(row) not in cache))
                for first in range(0,len(pending),8):
                    keys=pending[first:first+8];block=np.asarray(keys,int);valid=np.all(block<=prefixes,axis=1)
                    out=np.zeros((len(block),3))
                    if np.any(valid):
                        selected=block[valid];left=adapters[96].anharmonic(selected);right=adapters[128].anharmonic(selected)
                        baseline=adapters[128].reference_anharmonic(selected)
                        out[valid]=np.column_stack([baseline,left,right])
                    for key,value in zip(keys,out):cache[key]=value
                    if len(cache)-last_progress[0]>=256:
                        last_progress[0]=len(cache);stage('diagonal conditional evaluation',unique_packets=len(cache))
                return np.asarray([cache[tuple(row)] for row in rows])
            qualified_values=values(known)
            error=float(np.max(abs(qualified_values[:,0]-known_base))*GOLDEN_RULE_FACTOR)
            if error>1e-6:raise ArithmeticError('diagonal reference does not reproduce frozen native values')
            report.update(known_states=len(known),known_reference_maximum_error_s_1=error,
                known_support_frozen_before_production=True,proposal_frozen_before_production=True)
            save('known-values.json',dict(occupations=known,values=qualified_values))
            stage('diagonal frozen support complete',known_states=len(known))
            proposal=sampling['importance']['diagnostics'];estimate=sampling['importance']['estimates']['native']
            means=np.maximum(estimate['residual_weighted_occupation_means'],.02)
            controls=dict(proposal_means=means,defensive_means=np.maximum(proposal['defensive_means'],proposal['proposal_means']),
                poisson_fraction=proposal['poisson_fraction'],defensive_fraction=proposal['defensive_fraction'],
                max_total_quanta=45,energy_max_cm=50000.,replicas=16,samples_per_replica=512,batch_size=8,seed=325102702)
            comparisons=[]
            for left,right,label in ((0,2,'harmonic versus diagonal spectator energies'),(1,2,'diagonal ladder 96 versus 128')):
                sample=sample_integer_occupation_paired_difference(obs.frequencies_cm,np.zeros((len(obs.frequencies_cm),)*2),
                    reference_observable=lambda rows,i=left:values(rows)[:,i],
                    expanded_observable=lambda rows,i=right:values(rows)[:,i],known_states=known,
                    known_reference_values=qualified_values[:,left],known_expanded_values=qualified_values[:,right],**controls)
                estimates={key:dict(rate_s_1=GOLDEN_RULE_FACTOR*e['mean'],
                    statistical_standard_error_s_1=GOLDEN_RULE_FACTOR*max(e['standard_error'],e['iid_standard_error']))
                    for key,e in sample['estimates'].items() if key in ('reference','expanded')}
                delta=sample['difference'];difference=GOLDEN_RULE_FACTOR*delta['mean']
                se=GOLDEN_RULE_FACTOR*max(delta['standard_error'],delta['iid_standard_error'])
                comparisons.append(dict(label=label,rates=estimates,difference_s_1=difference,
                    difference_standard_error_s_1=se,importance=sample))
                stage('paired diagonal control complete',label=label,rates=estimates,difference_s_1=difference,standard_error_s_1=se)
            report['comparisons']=comparisons
            save('packet-values.json',dict(occupations=list(cache),values=list(cache.values())))
            selected=np.unique(np.r_[np.argsort(qualified_values[:,2])[-3:],np.argmax(known.sum(axis=1))])
            check=np.unique(np.vstack([np.zeros((1,len(prefixes)),int),known[selected]]),axis=0)
            door=obs.conditional_doorways(check)
            targets={'harmonic':door['initial_energy_cm']-door['spectator_energies_cm'],
                'diagonal':door['initial_energy_cm']+initial_shifts[128]-sum(
                    state.energies_cm[check[:,i]] for i,state in enumerate(states[128]))}
            td_checks={}
            for label,target in targets.items():
                ti=obs.prepared_spectrum.evaluate(door['source_hartree'],target,sigma_cm=obs.sigma,
                    tolerance_per_strength=1e-18,workers=32)
                if not np.all(ti['accepted']):raise ArithmeticError('selected diagonal TI window tail not accepted')
                reference=GOLDEN_RULE_FACTOR*float(np.sum(ti['densities_per_cm']));allowance=max(.001,1e-7*abs(reference))
                source_peak=peak*float(np.sum(abs(door['source_hartree']/obs.coupling_hartree)**2))
                minimum=np.sqrt(2)*erfcinv(min(.01*allowance/source_peak,1.))/(obs.sigma*PHASE_PER_CM_FS)
                times=np.arange(4*int(np.ceil(minimum))+1025)*.25
                td=prepared_spectator_filtered_rate(obs.prepared_spectrum,door['source_hartree'],times,
                    target_energies_cm=target,source_coordinate_id=obs.active_hamiltonian_sha256,
                    gaussian_sigma_cm=obs.sigma,maximum_workspace_bytes=512*1024**2)
                differences={key:td[key]-reference for key in ('rate_s_1','coarse_grid_rate_s_1','shorter_window_rate_s_1')}
                td_checks[label]=dict(ti_sum_s_1=reference,td_sum_s_1=td['rate_s_1'],differences_s_1=differences,
                    allowance_s_1=allowance,passed=all(abs(value)<=allowance for value in differences.values()),diagnostics=td['diagnostics'])
            report.update(td_checks=td_checks,selected_td_occupations=check,
                td_scope='unique selected conditional sums; not total five-mode TD estimates',
                conditional_packet_cache=obs.diagnostics)
            if not all(row['passed'] for row in td_checks.values()):raise ArithmeticError('selected diagonal TI/TD control failed')
            report['completed']=True;stage('diagonal spectator energy extension complete')
    except Exception as error:report.update(failed=True,reason=str(error));raise
    finally:
        report['elapsed_seconds']=time.perf_counter()-started;save('result.json',report);signal.alarm(0)


if __name__=='__main__':main()
