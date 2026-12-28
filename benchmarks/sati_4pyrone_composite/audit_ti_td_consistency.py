#!/usr/bin/env python3
"""Audit saved TI/TD identities and deterministic molecular subproblems on Oracle.

No new eigenpairs, potential samples, electronic points or stochastic rates.
The conditional TD control reuses the common prepared correlation engine.
"""
import argparse
import hashlib
import json
import resource
import signal
import socket
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', type=Path, required=True)
    p.add_argument('--overlay', type=Path, required=True)
    p.add_argument('--td-report', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required')
    if a.output.exists():
        raise FileExistsError(a.output)
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    def deadline(*_):
        raise TimeoutError('300 second audit budget exhausted')
    signal.signal(signal.SIGALRM, deadline); signal.alarm(300)
    sys.path[:0] = [str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
    sys.path.insert(1, str(a.campaign/'benchmarks/sati_4pyrone_composite'))
    from scipy.sparse import load_npz
    from scipy.special import gammaln
    from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian, SparseSpectatorObservable
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates, embed_variational_states, gaussian_number_moment
    from matrix_trinity.gaussian_partial_trace import GaussianCoherentBathPackets
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
    from matrix_trinity.vibronic_td_rates import prepared_spectator_correlation, nonradiative_rate_from_correlation
    from matrix_trinity.quantum_dynamics import PHASE_PER_CM_FS
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK, T1_FCHK, RESULTS, aligned_model_inputs
    start = time.perf_counter()
    report = dict(scope='fixed native three-mode TI/TD consistency audit', completed=False,
                  host=socket.gethostname(), memory_gib=128, threads=32,
                  new_eigenpairs=0, new_electronic_points=0, new_stochastic_nodes=0,
                  stages=[], source_sha256={})
    def read(path):
        blob=path.read_bytes();report['source_sha256'][str(path)]=hashlib.sha256(blob).hexdigest()
        return json.loads(blob)
    def save(stage):
        report['elapsed_seconds']=time.perf_counter()-start
        report['stages'].append(dict(stage=stage, elapsed_seconds=report['elapsed_seconds']))
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False, default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
        print(json.dumps(report['stages'][-1]), flush=True)
    try:
        with threadpool_limits(32):
            ti=read(a.campaign/'controls/basis-rate-46000-50000.json')
            td=read(a.td_report)
            d=a.campaign/'controls/S0-E50000'
            info=read(d/'hamiltonian.json')
            with np.load(d/'basis.npz') as data:
                final=SparseVibrationalHamiltonian(data['basis'], data['frequencies_cm'], load_npz(d/'matrix.npz'), info)
            s,t=map(read_gaussian_fchk, (S0_FCHK,T1_FCHK))
            rotation,shift,*_=aligned_model_inputs(s,t)
            gap=read(RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json')['electronic_gap_cm-1']
            model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,
                rotation,np.sqrt(t.harmonic_frequencies_cm)*shift,gap,np.zeros(3),np.zeros((3,27)))
            with np.load(a.campaign/'controls/T1-initial.npz') as data:
                initial=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],
                    data['frequencies_cm'],json.loads(str(data['diagnostics_json'])))
            initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,22]))
            sigma=50/(2*np.sqrt(2*np.log(2)));active=np.array([19,21,22]);coupling=46.6/CM_PER_HARTREE
            spectrum=load_gaussian_spectrum(d/'prepared-spectrum')
            obs=SparseSpectatorObservable(model,initial,final,active,[coupling,0,0],
                gaussian_sigma_cm=sigma,matrix_zero_tolerance=1e-5,maximum_harmonic_pairs=25000000,
                maximum_grid_entries=512000000,maximum_moment_grid_entries=8000000,
                cache_gaussian_components=True,workers=32,prepared_spectrum=spectrum)
            generator=dict(matrix=obs.kernel.matrix,linear=obs.kernel.linear,log_ground=float(np.log(obs.kernel.ground)))
            packets=GaussianCoherentBathPackets(model,initial,final.basis,active,generator=generator,
                maximum_integrals=2000000,maximum_workspace_bytes=32*1024**3)
            identity=td['identity'];ti_diag=ti['diagnostics'][1]
            matches=dict(hamiltonian=(final.fingerprint==spectrum.hamiltonian_sha256==identity['hamiltonian_sha256']),
                field=(info['potential_identifier']==identity['field_sha256']),
                ti_model_key=(obs.persistent_model_key==ti_diag['persistent_model_key']),
                active_modes=(ti_diag['active_final_modes']==active.tolist()),
                active_basis_size=(identity['active_ho_states']==len(final.basis)),
                projected_levels=(identity['projected_levels']==len(spectrum.energies_cm)),
                initial_states=(identity['initial_states']==len(initial.basis)),
                gaussian_sigma=(identity['gaussian_sigma_cm']==sigma),
                initial_origin=(packets.initial_energy_cm==initial.energies_cm[0]-obs.oriented.electronic_gap_cm),
                bath_zpe=(packets.bath_zero_point_cm==obs.spectator_zpe))
            report['identity']=dict(matches=matches,all_match=all(matches.values()),
                hamiltonian_sha256=final.fingerprint,ti_model_key=obs.persistent_model_key,
                sigma_cm=sigma,soc_cm=46.6,electronic_gap_cm=gap,
                initial_energy_minus_electronic_gap_cm=packets.initial_energy_cm,
                bath_zero_point_cm=obs.spectator_zpe,
                bath_modes_1based=(obs.spectator_modes+1).tolist(),
                gaussian_transform_norm=obs.strength_moment['moment'])
            if not all(matches.values()):
                raise ArithmeticError('TI/TD physical identities differ')
            save('physical identity')
            # Independent finite conditional-source control on the molecular matrix.
            means=np.asarray(ti['importance']['diagnostics']['proposal_means'])
            chosen=np.argsort(means)[-3:]
            occupations=[np.zeros(len(means),int)]
            for mode in chosen:
                for occupation in (1,2,3,4):
                    row=np.zeros(len(means),int);row[mode]=occupation;occupations.append(row)
            row=np.rint(means).astype(int);occupations.append(row)
            occupations=np.asarray(occupations)
            doorway=obs.conditional_doorways(occupations, maximum_workspace_bytes=1024**3)
            targets=doorway['initial_energy_cm']-doorway['spectator_energies_cm']
            exact=spectrum.evaluate(doorway['source_hartree'],targets,sigma_cm=sigma,
                tolerance_per_strength=1e-18,workers=32)
            ti_cond=GOLDEN_RULE_FACTOR*exact['densities_per_cm']
            temporal=[]
            for step,end in ((.5,1024.),(.25,1024.),(.5,1536.),(.5,2048.),(.25,2048.),(.5,2560.)):
                times=np.arange(round(end/step)+1)*step
                corr=prepared_spectator_correlation(spectrum,doorway['source_hartree'],times,
                    spectator_energies_cm=doorway['spectator_energies_cm'],
                    initial_energy_cm=doorway['initial_energy_cm'],source_coordinate_id=final.fingerprint,
                    maximum_workspace_bytes=8*1024**3,reduce_spectators=False)
                rate=nonradiative_rate_from_correlation(corr,gaussian_sigma_cm=sigma,fft_workers=4)
                values=np.asarray(rate['rates_by_channel_s_1'])
                temporal.append(dict(step_fs=step,end_fs=end,rate_s_1=rate['rate_s_1'],
                    maximum_conditional_difference_s_1=float(np.max(abs(values-ti_cond))),
                    sum_difference_s_1=float(values.sum()-ti_cond.sum()),rates_by_state_s_1=values.tolist()))
            report['conditional_fock_control']=dict(occupations=occupations.tolist(),
                ti_rates_by_state_s_1=ti_cond.tolist(),ti_sum_s_1=float(ti_cond.sum()),
                accepted=bool(np.all(exact['accepted'])),td=temporal,
                scope='same 14 selected molecular spectator states; no completeness inferred')
            save('conditional TI versus shared TD transform')
            # Extract low Fock coefficients independently from the TD Bargmann packets.
            comparisons=[]
            for bath_index in chosen:
                approximations=[]
                for count in (24,32):
                    theta=2*np.pi*np.arange(count)/count;radius=.7
                    nodes=np.zeros((count,len(means)),complex);nodes[:,bath_index]=radius*np.exp(1j*theta)
                    values=packets.evaluate_nodes(nodes)
                    coefficients=[]
                    for power in range(5):
                        coefficients.append(values@np.exp(-1j*power*theta)/count
                            *np.exp(.5*gammaln(power+1))/radius**power)
                    approximations.append(np.asarray(coefficients))
                expected=[]
                for power in range(5):
                    row=np.zeros(len(means),int);row[bath_index]=power
                    expected.append(obs._contracted_wavepacket(row)[0])
                expected=np.asarray(expected);delta=approximations[-1]-expected
                comparisons.append(dict(mode_1based=int(obs.spectator_modes[bath_index]+1),
                    powers=list(range(5)),maximum_absolute_amplitude_error=float(np.max(abs(delta))),
                    relative_packet_norm_errors=(np.linalg.norm(delta,axis=1)/np.maximum(
                        np.linalg.norm(expected,axis=1),1e-300)).tolist(),
                    contour_refinement_max_error=float(np.max(abs(approximations[1]-approximations[0])))))
            report['ti_td_source_coefficients']=comparisons
            save('independent molecular source coefficients')
            # Finite numerical Fourier integration of the square-root filter.
            tau=np.arange(4097)*.25*PHASE_PER_CM_FS
            weights=np.full(len(tau),tau[1]);weights[[0,-1]]*=.5
            prefactor=np.sqrt(1/(sigma*np.sqrt(2*np.pi)))*sigma/np.sqrt(np.pi)
            detuning=np.array([0.,10.,25.,50.,100.,200.])
            amplitude=2*np.cos(tau[:,None]*detuning) .T@(weights*prefactor*np.exp(-(sigma*tau)**2))
            profile=np.exp(-.5*(detuning/sigma)**2)/(sigma*np.sqrt(2*np.pi))
            report['square_root_filter_normalization']=dict(detuning_cm=detuning.tolist(),
                numerical_density=amplitude**2,analytic_density=profile,
                maximum_absolute_difference=float(np.max(abs(amplitude**2-profile))))
            # Same square-root Gaussian filter as the production coherent TD,
            # applied to fixed Fock packets so no bath integration error remains.
            projected=spectrum.eigenvectors.T@doorway['source_hartree']
            positive_controls=[]
            for step,end in ((.25,1024.),(.5,1024.),(.5,1536.)):
                grid=np.arange(round(end/step)+1)*step*PHASE_PER_CM_FS
                rule=np.full(len(grid),grid[1]);rule[[0,-1]]*=.5
                rule*=prefactor*np.exp(-(sigma*grid)**2)
                rates=[]
                for column,target in enumerate(targets):
                    filtered=np.empty(len(spectrum.energies_cm))
                    for first in range(0,len(filtered),256):
                        stop=min(first+256,len(filtered))
                        detunings=target-spectrum.energies_cm[first:stop]
                        filtered[first:stop]=2*np.cos(detunings[:,None]*grid[None,:])@rule
                    rates.append(float(GOLDEN_RULE_FACTOR*np.sum(abs(projected[:,column]*filtered)**2)))
                rates=np.asarray(rates)
                positive_controls.append(dict(step_fs=step,end_fs=end,rates_by_state_s_1=rates.tolist(),
                    maximum_conditional_difference_s_1=float(np.max(abs(rates-ti_cond))),
                    sum_difference_s_1=float(rates.sum()-ti_cond.sum())))
            report['positive_filter_conditional_control']=positive_controls
            # Positive omitted-domain bounds, with the identical initial state.
            diag=ti['importance']['diagnostics'];tail=[]
            peak=1/(sigma*np.sqrt(2*np.pi));factor=obs.factor
            for weight in (.25,.5,.75):
                w=np.zeros(27);w[obs.spectator_modes]=weight
                try:
                    moment=gaussian_number_moment(obs.kernel.matrix,obs.kernel.linear,np.log(obs.kernel.ground),
                        initial,final_log_weights=w,maximum_grid_entries=8000000)
                    bound=factor*peak*moment['moment']*np.exp(-(diag['physical_max_total_quanta']+1)*weight)
                    tail.append(dict(log_weight=weight,number_moment=moment['moment'],bound_s_1=float(bound)))
                except ValueError as error:
                    tail.append(dict(log_weight=weight,unavailable=str(error)))
            maximum_target=packets.initial_energy_cm-obs.spectator_zpe-float(spectrum.energies_cm[0])
            distance=max(0.,diag['energy_max_cm']-maximum_target)
            energy_log10=(np.log(factor*peak*obs.strength_moment['moment'])-.5*(distance/sigma)**2)/np.log(10.)
            report['domain']=dict(ti_max_quanta=diag['physical_max_total_quanta'],ti_energy_max_cm=diag['energy_max_cm'],
                td_fock_cutoff_used=False,occupation_tail_bounds=tail,
                energy_tail_log10_rate_bound=float(energy_log10),
                omitted_contribution_is_nonnegative=True,bounds_exclude_roundoff=True,
                maximum_bath_resonant_energy_cm=maximum_target)
            save('filter normalization and omitted bath domain')
            # Saved replicates only: no additional stochastic samples.
            td_rows=[];td_nodes=[]
            for index in range(identity['replicas']):
                row=read(a.td_report.with_suffix('')/f'replica-{index:02d}.json')
                rates=np.asarray(row['fine'][:256]);td_rows.append(float(rates.mean()));td_nodes.extend(rates.tolist())
            expanded=ti['importance']['estimates']['expanded']
            scale=ti['rates']['expanded']['rate_s_1']/expanded['mean']
            ti_rows=np.asarray(expanded['replica_estimates'])*scale
            td_rows=np.asarray(td_rows);td_nodes=np.asarray(td_nodes)
            ti_rate=ti['rates']['expanded']['rate_s_1'];ti_se=ti['rates']['expanded']['sampling_standard_error_s_1']
            td_rate=float(td_rows.mean());td_se=float(td_rows.std(ddof=1)/np.sqrt(len(td_rows)))
            report['statistics']=dict(ti_rate_s_1=ti_rate,ti_conservative_se_s_1=ti_se,
                ti_replica_rate_s_1=ti_rows.tolist(),ti_effective_sample_size=expanded['effective_sample_size'],
                ti_maximum_weight_fraction=expanded['maximum_weight_fraction'],
                td_rate_s_1=td_rate,td_replica_se_s_1=td_se,td_replica_rate_s_1=td_rows.tolist(),
                td_node_rate_min_s_1=float(td_nodes.min()),td_node_rate_max_s_1=float(td_nodes.max()),
                td_maximum_node_fraction=float(td_nodes.max()/td_nodes.sum()),
                td_node_sum_squared_ratio=float(td_nodes.sum()**2/(td_nodes@td_nodes)),
                td_node_concentration_is_not_a_rqmc_se=True,
                difference_s_1=ti_rate-td_rate,independent_combined_se_s_1=float(np.hypot(ti_se,td_se)),
                standardized_difference=float((ti_rate-td_rate)/np.hypot(ti_se,td_se)))
            report['completed']=True
            save('saved sampling statistics')
    except Exception as error:
        report['error']=dict(type=type(error).__name__,message=str(error));save('audit stopped');raise
    finally:
        # Store NumPy arrays only at small diagnostic boundaries.
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False,
            default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')


if __name__=='__main__':
    main()
