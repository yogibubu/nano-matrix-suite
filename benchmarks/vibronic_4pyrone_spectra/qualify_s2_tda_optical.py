"""Build the consistent TDA S2 AH-like optical reference and compare frames.

This reuses the general ESALC, standard harmonic and common-quadratic FC/HT
owners. It qualifies the harmonic reference, not the pending anharmonic
two-surface overlap calculation.
"""
import hashlib
import json
from pathlib import Path
import resource
import socket
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from matrix_smith import build_vibronic_esalc_chart
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, gaussian_esalc_vibronic_model
from matrix_trinity.common_quadratic_modes import common_chart_states_from_harmonic, joint_quadratic_modes
from matrix_trinity import common_quadratic_operator_correlation, harmonic_vibronic_td
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation
from matrix_trinity.vibronic_harmonic import orient_harmonic_model
from matrix_trinity.vibronic_workflow import vibronic_json_value
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM

ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_properties_20261028')


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    execution = json.loads((ROOT/'execution.json').read_text())
    if execution['status'] != 'completed' or not execution['native_log_verified']:
        raise ValueError('Completed native TDA property log required')
    sources = [Path('/home/enzo/matrix/jobs/20261022-063034-gdv32-4pyrone_S0_B3LYP_631plusGd_opt_vpt2/4pyrone_S0_B3LYP_631plusGd.fchk'),
        Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_B3LYP_20261028/4pyrone_S2_TDA_B3LYP_opt_freq.fchk'),
        ROOT/'properties.fchk']
    definition = build_vibronic_esalc_chart(Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028/planar-chart.xyzin'))
    initial, final, absorption_property = [read_gaussian_vibronic_data(p) for p in sources]
    for kind, prop in [('absorption', absorption_property), ('emission', final)]:
        out = ROOT/kind; out.mkdir(exist_ok=True)
        if (out/'result.json').exists():
            print('Preserving completed', out, flush=True); continue
        start = perf_counter()
        model, fields = gaussian_esalc_vibronic_model(initial, final, definition,
            herzberg_teller=True, property_data=prop)
        np.savez_compressed(out/'model.npz', wi=model.initial_frequencies_cm,
            wf=model.final_frequencies_cm, J=model.mode_map, shift=model.final_shift_dimensionless,
            gap=model.electronic_gap_cm, mu=model.transition_dipole_au,
            gradient=model.transition_gradient_dimensionless_au)
        # A short, fixed, shared time bank compares all FC/HT components before
        # generating the broadened reference; no accepting-state enumeration.
        times = np.r_[0., np.geomspace(.01, 1024., 128)]
        oriented, _ = orient_harmonic_model(model, kind)
        identity = hashlib.sha256((out/'model.npz').read_bytes()).hexdigest()
        states = common_chart_states_from_harmonic(oriented, coordinate_identity=identity)
        frame = joint_quadratic_modes(states,
            origin=.5*(states[0].reference_esalc+states[1].reference_esalc))
        omega = HESSIAN_EIGENVALUE_TO_CM*np.sqrt(np.diag(frame.states[0].force_constants_hartree))
        gradient = (oriented.transition_gradient_dimensionless_au*np.sqrt(oriented.initial_frequencies_cm)[None, :]
            *np.sqrt(CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM)
        standard = harmonic_vibronic_correlation(model, times, kind=kind, operator='FCHT', workers=4)
        common = common_quadratic_operator_correlation(*frame.states, omega, times,
            electronic_gap_cm=oriented.electronic_gap_cm,
            transition_dipole_au=oriented.transition_dipole_au,
            transition_gradient_au=gradient@frame.transform,
            transition_reference=np.linalg.solve(frame.transform, -frame.origin), kind=kind)
        keys = ('FC', 'HT', 'interference')
        strength = standard['diagnostics']['zero_time_sum_rule']['total']
        errors = {k: float(np.max(abs(standard['components'][k]-common['components'][k]))/strength) for k in keys}
        if max(errors.values()) > 1e-8:
            raise ArithmeticError('Common/standard FC+HT qualification failed')
        np.savez_compressed(out/'common-comparison.npz', times_fs=times,
            standard_components=np.stack([standard['components'][k] for k in keys]),
            common_components=np.stack([common['components'][k] for k in keys]))
        td = harmonic_vibronic_td(model, kind=kind, operator='FCHT',
            time_step_fs=.25, time_points=4097, gaussian_sigma_cm=50., workers=4)
        np.savez_compressed(out/'td.npz', wavenumbers_cm=td['wavenumbers_cm'],
            density_au2_per_cm=td['density_au2_per_cm'], times_fs=td['times_fs'],
            correlation=td['correlation'],
            **{'density_'+k: v for k, v in td['component_densities_au2_per_cm'].items()})
        result = dict(host=socket.getfqdn(), kind=kind, modes=len(omega),
            electronic_model='B3LYP/6-31+G(d) S0 and TDA-B3LYP/6-31+G(d) S2',
            nuclear_model='local AH-like ESALC quadratic fields with residual-gradient relaxation',
            sources=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],
            property_geometry='S0 minimum' if kind=='absorption' else 'S2 TDA minimum',
            common_fcht_component_errors_over_total_strength=errors,
            common_frame_converged=frame.converged,
            relative_offdiagonal_norms=list(frame.relative_offdiagonal_norms),
            origin_cm=model.origin_cm, total_seconds=perf_counter()-start,
            td_diagnostics=td['diagnostics'], provenance=model.provenance,
            new_nuclear_PES_samples=0, finite_VCI_or_anharmonic_spectrum_qualified=False,
            observable='dipole-strength density; no photon-frequency prefactor or absolute rate')
        (out/'result.json').write_text(json.dumps(vibronic_json_value(result), indent=2)+'\n')
        print(json.dumps(vibronic_json_value(result), indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
