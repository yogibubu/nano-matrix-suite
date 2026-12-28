"""Prepare a finite relaxed-path acquisition plan from qualified GDV fields."""
import json
from pathlib import Path
import numpy as np
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, align_gaussian_vibronic_data
from matrix_qm import cartesian_normal_modes_from_hessian, HESSIAN_EIGENVALUE_TO_CM
from matrix_gf.harmonic import CM_PER_HARTREE


def main():
    root = Path.cwd()
    s0 = read_gaussian_vibronic_data(root/'S0.fchk')
    lb = align_gaussian_vibronic_data(read_gaussian_vibronic_data(root/'Lb_planar.fchk'), s0)
    def modes(field):
        return cartesian_normal_modes_from_hessian(field['hessian_hartree_per_bohr2'],
            field['masses_amu'], field['coordinates_bohr'])
    initial, planar = modes(s0), modes(lb)
    assert np.count_nonzero(planar.frequencies_cm < 0) == 1
    direction = planar.mass_weighted_modes.reshape(42, -1)[np.argmin(planar.frequencies_cm)]
    projected = initial.mass_weighted_modes.reshape(42, -1) @ direction
    omega = initial.frequencies_cm
    variance = np.sum(projected**2*(HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE)
                      /(2*omega)/np.tanh(1.4387768775*omega/(2*300)))
    sigma = float(np.sqrt(variance)*.529177210903)
    plan = dict(protocol_id='dvr-sparse-analytic-fit.v1',
        status='AUTHORIZED_SHARED_S0_VERTICAL_PATH',
        authorization='User approved 39 state-energy points, then specified one S0-relaxed path for both vertical models',
        coordinate='imaginary planar Lb mode transported to S0; transverse vibrations relaxed on S0 only with LINK and GDV',
        geometry_reference='S0', relaxation_state='S0',
        shared_geometry_for_all_states=True,
        relaxed_geometries_budget=13,
        excited_state_optimizations=0,
        excited_state_evaluation='Both Lb and La evaluated vertically at each S0-relaxed geometry',
        states=['S0', 'Lb', 'La'], functional='H20; TDA-H20 for excited states',
        basis='jun-cc-pVTZ', temperature_K=300,
        sigma_S0_angstrom_sqrt_amu=sigma,
        Q_values_angstrom_sqrt_amu=(sigma*np.arange(-6, 7)).tolist(),
        qualified_profile_points_budget=39,
        maximum_electronic_gradient_evaluations_per_profile_point=100,
        maximum_electronic_gradient_evaluations_total=1300,
        maximum_vertical_TDA_jobs=13,
        optimization_max_iterations=100,
        transverse_gradient_tolerance_native=1e-5,
        fit_family='even_chebyshev', fit_degrees=[6, 8],
        held_out_Q_sigma=[-2, 2], fit_max_error_cm=2,
        SCF_convergence=10, TDA_convergence=8, TDA_states=8,
        grid='UltraFine', automatic_QM_refinement=False,
        harmonic_comparison='completed VG harmonic control; no imaginary-frequency absolute values',
        host='oracle.sns.it', concurrent_jobs=3, threads_per_job=8, memory_GB_per_job=64,
        source_hashes={'S0': s0['sha256'], 'Lb_planar': lb['sha256']})
    (root/'relaxed_DVR_acquisition_plan.json').write_text(json.dumps(plan, indent=2)+'\n')
    print('sigma:', sigma, 'Qmax:', 6*sigma)


if __name__ == '__main__':
    main()
