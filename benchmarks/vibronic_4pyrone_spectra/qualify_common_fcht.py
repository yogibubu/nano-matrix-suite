"""Compare full optical FC/HT common-Hamiltonian and standard correlations."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import common_quadratic_operator_correlation
from matrix_trinity.common_quadratic_modes import common_chart_states_from_harmonic, joint_quadratic_modes
from matrix_trinity.quantum_dynamics import correlation_emission_spectrum, PHASE_PER_CM_FS
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, orient_harmonic_model
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--benchmark-repeats',type=int,default=0,
        help='Bounded warmed contraction benchmark on saved models, in a separate output directory')
    args=parser.parse_args()
    if args.benchmark_repeats not in (0,3,5):parser.error('Use zero, three or five repeats')
    if socket.getfqdn()!='oracle.sns.it':
        raise RuntimeError('verified Oracle required')
    for name in ('absorption-S2','fluorescence-S2'):
        folder=args.root/name;output=folder/('common-fcht-checkpoint-benchmark-v1' if args.benchmark_repeats else 'common-fcht')
        output.mkdir(exist_ok=True)
        if (output/'result.json').exists():
            print((output/'result.json').read_text(),flush=True)
            continue
        old=json.loads((folder/'result.json').read_text())
        with np.load(folder/'model.npz',allow_pickle=False) as z:
            model=HarmonicVibronicModel(z['wi'],z['wf'],z['J'],z['shift'],float(z['gap']),z['mu'],z['gradient'])
        with np.load(folder/'td.npz',allow_pickle=False) as z:
            times=z['times_fs']
        preparation_start=perf_counter()
        oriented,_=orient_harmonic_model(model,old['kind'])
        states=common_chart_states_from_harmonic(oriented,coordinate_identity=hashlib.sha256((folder/'model.npz').read_bytes()).hexdigest())
        frame=joint_quadratic_modes(states,origin=.5*(states[0].reference_esalc+states[1].reference_esalc))
        omega=HESSIAN_EIGENVALUE_TO_CM*np.sqrt(np.diag(frame.states[0].force_constants_hartree))
        gradient=oriented.transition_gradient_dimensionless_au*np.sqrt(oriented.initial_frequencies_cm)[None,:]
        gradient*=np.sqrt(CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
        preparation_seconds=perf_counter()-preparation_start
        start=perf_counter()
        standard=harmonic_vibronic_correlation(model,times,kind=old['kind'],operator='FCHT',workers=4)
        standard_seconds=perf_counter()-start
        start=perf_counter()
        common=common_quadratic_operator_correlation(*frame.states,omega,times,
            electronic_gap_cm=oriented.electronic_gap_cm,transition_dipole_au=oriented.transition_dipole_au,
            transition_gradient_au=gradient@frame.transform,
            transition_reference=np.linalg.solve(frame.transform,-frame.origin),kind=old['kind'])
        common_seconds=perf_counter()-start
        timing_samples={'standard':[],'common':[]}
        if args.benchmark_repeats:
            # Both kernels have just been warmed. Alternate order to limit drift.
            def standard_call():
                return harmonic_vibronic_correlation(model,times,kind=old['kind'],operator='FCHT',workers=4)
            def common_call():
                return common_quadratic_operator_correlation(*frame.states,omega,times,
                    electronic_gap_cm=oriented.electronic_gap_cm,transition_dipole_au=oriented.transition_dipole_au,
                    transition_gradient_au=gradient@frame.transform,
                    transition_reference=np.linalg.solve(frame.transform,-frame.origin),kind=old['kind'])
            for repeat in range(args.benchmark_repeats):
                order=('standard','common') if repeat%2==0 else ('common','standard')
                for key in order:
                    start=perf_counter();value=(standard_call if key=='standard' else common_call)()
                    timing_samples[key].append(perf_counter()-start)
                    if key=='standard':standard=value
                    else:common=value
            standard_seconds=float(np.median(timing_samples['standard']))
            common_seconds=float(np.median(timing_samples['common']))
        total=standard['diagnostics']['zero_time_sum_rule']['total']
        keys=('FC','HT','interference')
        errors={k:float(np.max(abs(standard['components'][k]-common['components'][k]))/total) for k in keys}
        spectra=[]
        for result in (standard,common):
            signal=np.stack([result['components'][k] for k in keys],axis=1).conj()
            signal*=np.exp(-1j*model.origin_cm*PHASE_PER_CM_FS*times)[:,None]
            spectra.append(correlation_emission_spectrum(dict(times_fs=times,values=signal),gaussian_sigma_cm=50.))
        peak=float(np.max(abs(spectra[0]['strength_density_au2_per_cm'].sum(axis=1))))
        spectral_errors={k:float(np.max(abs(spectra[0]['strength_density_au2_per_cm'][:,i]
            -spectra[1]['strength_density_au2_per_cm'][:,i]))/peak) for i,k in enumerate(keys)}
        maximum=max(errors.values())
        if maximum>1e-8 or max(spectral_errors.values())>1e-8:
            raise ArithmeticError('common/standard FC+HT comparison exceeds qualification tolerance')
        np.savez_compressed(output/'comparison.npz',times_fs=times,
            standard_components=np.stack([standard['components'][k] for k in keys]),
            common_components=np.stack([common['components'][k] for k in keys]),
            wavenumbers_cm=spectra[0]['wavenumbers_cm']+model.origin_cm,
            standard_densities=spectra[0]['strength_density_au2_per_cm'],
            common_densities=spectra[1]['strength_density_au2_per_cm'])
        report=dict(profile=name,host=socket.getfqdn(),modes=len(omega),time_points=len(times),
            model_sha256=hashlib.sha256((folder/'model.npz').read_bytes()).hexdigest(),
            common_mode_optimization_converged=frame.converged,
            residual_quadratic_offdiagonal_norms=list(frame.relative_offdiagonal_norms),
            common_seconds=common_seconds,standard_seconds=standard_seconds,
            preparation_seconds=preparation_seconds,timing_samples=timing_samples,
            timing_scope='Correlation contraction only; common-frame preparation, FFT and export excluded',
            BLAS_threads=4,standard_amplitude_workers=4,benchmark_repeats=args.benchmark_repeats,
            component_correlation_errors_over_total_strength=errors,
            component_density_errors_over_total_peak=spectral_errors,
            diagnostics=common['diagnostics'],finite_dressed_vci_qualified=False,
            scope='complete infinite quadratic FC+HT limit; finite VCI basis convergence is separate')
        (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
