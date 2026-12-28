"""Reproducible GDV harmonic controls; no electronic calculations are launched.

The common rectilinear mass-weighted frame is an explicit harmonic control.
It is not the final relaxed-path DVR or a nonadiabatic spectrum.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_qm import cartesian_normal_modes_from_hessian
from matrix_trinity.vibronic_gaussian import read_gaussian_vibronic_data, align_gaussian_vibronic_data
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState, harmonic_vibronic_from_esalc
from matrix_trinity.vibronic_td import harmonic_vibronic_td
from matrix_gf.harmonic import CM_PER_HARTREE


def build_models(directory):
    fields = {name: read_gaussian_vibronic_data(directory/f'{name}.fchk')
              for name in ('S0', 'La', 'Lb', 'Lb_planar')}
    initial = fields['S0']
    fields = {name: align_gaussian_vibronic_data(data, initial) for name, data in fields.items()}
    mass = np.repeat(initial['masses_amu'], 3)
    root_mass = np.sqrt(mass)
    modes = {name: cartesian_normal_modes_from_hessian(data['hessian_hartree_per_bohr2'],
        data['masses_amu'], data['coordinates_bohr']) for name, data in fields.items()}
    full_basis = modes['S0'].mass_weighted_modes.reshape(42, -1).T
    planar = modes['Lb_planar']
    negative = np.flatnonzero(planar.frequencies_cm < 0)
    if len(negative) != 1:
        raise ValueError('The accepted planar Lb reference must have exactly one imaginary mode')
    direction = planar.mass_weighted_modes.reshape(42, -1)[negative[0]]
    projected = full_basis.T @ direction
    overlap = float(np.linalg.norm(projected))
    projected /= overlap
    _, _, right = np.linalg.svd(projected[None, :], full_matrices=True)
    spectator_basis = full_basis @ right[1:].T
    # Same promoted physical direction, never a frequency-index deletion.
    harmonic_q_basis = full_basis @ projected[:, None]
    bases = {'full42': full_basis, 'spectators41': spectator_basis,
             'factorized42': np.column_stack((harmonic_q_basis, spectator_basis))}
    models = {}
    summary = dict(schema='matrix.indole.harmonic_controls.v1',
        sources={name: data['sha256'] for name, data in fields.items()},
        imaginary_Lb_frequency_cm=float(planar.frequencies_cm[negative[0]]),
        promoted_direction_projection_norm=overlap,
        scope='harmonic controls in a common rectilinear mass-weighted frame; no DVR or nonadiabatic coupling',
        models={})
    saved = dict(promoted_direction_mass_weighted=direction,
                 promoted_direction_at_S0=harmonic_q_basis[:, 0],
                 spectator_basis=spectator_basis, masses_amu=initial['masses_amu'])
    for frame, basis in bases.items():
        n = basis.shape[1]
        identity = hashlib.sha256(basis.astype('<f8').tobytes()).hexdigest()
        def state(name, force_source=None):
            data = fields[name]
            source = fields[force_source or name]
            f = basis.T @ (source['hessian_hartree_per_bohr2']/root_mass[:, None]/root_mass[None, :]) @ basis
            f = (f + f.T)/2
            if frame == 'factorized42':
                f[0, 1:] = 0
                f[1:, 0] = 0
            position = basis.T @ (root_mass * (data['coordinates_bohr'] - initial['coordinates_bohr']).ravel())
            gradient = basis.T @ (data['gradient_hartree_per_bohr']/root_mass)
            return ESALCHarmonicState(f, np.eye(n), position, identity, gradient, name)
        ground = state('S0')
        for target in ('La', 'Lb'):
            for approximation in ('VG', 'VH', 'AH'):
                if approximation != 'VG' and (target == 'La' or frame != 'spectators41'):
                    continue
                name = 'Lb_planar' if approximation == 'AH' else target
                final = state(name, 'S0' if approximation == 'VG' else None)
                optical = fields[target]['electronic']
                # gVH/local performs the exact quadratic relaxation of BOTH
                # residual gradients. VG copies F0 explicitly, without zeroing g0.
                model = harmonic_vibronic_from_esalc(ground, final,
                    electronic_gap_cm=(fields[name]['energy_hartree']-initial['energy_hartree'])*CM_PER_HARTREE,
                    transition_dipole_au=optical['transition_dipole_au'], pes_model='gVH')
                model.provenance.update(coordinate_owner='common rectilinear mass-weighted harmonic control',
                    approximation=approximation, frame=frame,
                    retained_initial_residual_gradient=True,
                    promoted_coordinate='imaginary planar Lb direction',
                    removed_Q_spectator_quadratic_couplings=frame=='factorized42')
                key = f'{target}_{approximation}_{frame}'
                models[key] = model
                summary['models'][key] = dict(origin_cm=model.origin_cm,
                    initial_frequencies_cm=model.initial_frequencies_cm.tolist(),
                    final_frequencies_cm=model.final_frequencies_cm.tolist(),
                    initial_projected_gradient_norm=float(np.linalg.norm(ground.gradient_hartree)),
                    final_projected_gradient_norm=float(np.linalg.norm(final.gradient_hartree)),
                    provenance=model.provenance)
    np.savez_compressed(directory/'harmonic_control_fields.npz', **saved)
    return models, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    models, summary = build_models(args.directory)
    for name, model in models.items():
        result = harmonic_vibronic_td(model, temperature_K=300., operator='FC',
            time_step_fs=.25, time_points=4097, gaussian_sigma_cm=50., workers=4)
        diagnostic = result['diagnostics']
        if not diagnostic['time_window_converged']:
            raise RuntimeError(f'{name}: correlation time window not converged')
        strength = diagnostic['zero_time_sum_rule']['total']
        relative_area_error = abs(diagnostic['integrated_strength_au2']-strength)/strength
        if relative_area_error > 1e-6:
            raise RuntimeError(f'{name}: integrated dipole strength is not conserved')
        np.savetxt(args.directory/f'{name}.csv',
            np.column_stack((result['wavenumbers_cm'], result['density_au2_per_cm'])),
            delimiter=',', header='wavenumber_cm,dipole_strength_au2_per_cm', comments='')
        summary['models'][name]['spectrum_diagnostics'] = diagnostic
        summary['models'][name]['relative_integrated_strength_error'] = relative_area_error
        (args.directory/'harmonic_controls.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(name, 'PASS', flush=True)


if __name__ == '__main__':
    main()
