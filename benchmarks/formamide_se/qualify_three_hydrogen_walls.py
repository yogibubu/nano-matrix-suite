"""Measure wall sensitivity on cached surfaces at unchanged mesh spacing.

Removing the outermost interior node on each side moves the Dirichlet wall
inwards by exactly one mesh spacing. This is a diagnostic, not an estimate of
the error relative to an infinite domain. No PES or QM evaluation is made.
"""
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
import traceback

import numpy as np
from fit_three_hydrogen_surface import BASE, save
from matrix_rovib.lam_rotation import (
    LAM_KINETIC_CONVENTION, read_lam_rotation_surface, solve_lam_rotation,
)

OUT = BASE / os.environ.get('FAM_WALL_OUT', 'validation_walls_v3')
CM_MHZ = 29979.2458


def state(stage, **values):
    save(OUT / 'status.json', dict(stage=stage, **values,
         updated_utc=datetime.now(timezone.utc).isoformat()))


def main():
    if os.uname().nodename != 'Mac.homenet.telecomitalia.it' and 'oracle' not in os.uname().nodename:
        raise RuntimeError('Remote numerical work only')
    if LAM_KINETIC_CONVENTION != 'matrix.lock.primitive_kinetic_flux.v3':
        raise RuntimeError('Corrected kinetic runtime required')
    path = BASE / os.environ.get('FAM_WALL_SOURCE', 'DVR_3D_fixed_walls/grid33_surface.npz')
    original = read_lam_rotation_surface(path)
    retained = int(os.environ.get('FAM_WALL_STATES', '1'))
    if retained < 1:
        raise ValueError('Positive state count required')
    array_fields = ('potential_MHz', 'F_MHz', 'rho', 'R_MHz', 'dipole_au',
                    'geometric_potential_MHz')
    # Refuse an incompletely sliced surface if the source gains extra terms.
    for name in ('quartic_distortion_MHz', 'sextic_distortion_MHz',
                 'lam_quartic_kinetic_MHz', 'p2_rotational_metric_MHz',
                 'p_rotational_cubic_MHz', 'p_rotational_anticommutator_MHz',
                 'pi2_rotation_MHz'):
        if getattr(original, name) is not None:
            raise RuntimeError(f'Unsupported additional surface tensor: {name}')
    if original.spin_tensor_surfaces_MHz:
        raise RuntimeError('Unsupported nonempty spin tensor surfaces')
    rows = []
    for axis in (None, 0, 1, 2):
        slices = [slice(None)] * 3
        if axis is not None:
            slices[axis] = slice(1, -1)
        idx = tuple(slices)
        axes = tuple(q[s] for q, s in zip(original.coordinates, slices))
        arrays = {name: None if getattr(original, name) is None else
                  np.asarray(getattr(original, name))[idx] for name in array_fields}
        surface = replace(original, coordinates=axes, **arrays)
        state('diagonalizing', inward_shift_axis=axis)
        result = solve_lam_rotation(surface, j_values=(0,) if retained == 1 else (0, 1),
            lam_state_count=retained, level_count=3,
            diagonalizer_backend='arpack', primitive_basis='dvr', workers=1)
        probability = abs(result.basis.vectors[:, 0]) ** 2
        probability /= probability.sum()
        walls = [float(max(abs(q)) + q[1] - q[0]) for q in axes]
        q = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
        row = dict(inward_shift_axis=axis, grid_shape=list(surface.grid_shape),
            coordinate_walls=walls, coordinate_labels=list(original.labels),
            ground_energy_cm=float(result.basis.energies_MHz[0] / CM_MHZ),
            coordinate_rms=np.sqrt(probability @ (q*q)).tolist())
        if retained > 1:
            from matrix_rovib.lam_rotation import write_lam_rotation_result
            label = 'reference' if axis is None else f'axis{axis}'
            levels_path = write_lam_rotation_result(OUT / f'{label}_levels.json', result)
            levels = json.loads(levels_path.read_text())
            lo, mid, hi = np.sort([r['energy_MHz'] for r in levels['blocks']['1']])[:3] - levels['ground_energy_MHz']
            abc = np.array([mid + hi - lo, lo + hi - mid, lo + mid - hi]) / 2
            row['effective_ABC_MHz'] = abc.tolist()
            row['ABC_shift_from_reference_MHz'] = (abc - np.array(rows[0]['effective_ABC_MHz'])).tolist() if rows else [0., 0., 0.]
        rows.append(row)
        row['ground_energy_shift_cm'] = row['ground_energy_cm'] - rows[0]['ground_energy_cm']
        save(OUT / 'results.json', dict(variants=rows,
            kinetic_convention=LAM_KINETIC_CONVENTION,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            unchanged_mesh_spacing=True, new_QM_jobs=0,
            retained_states=retained,
            final_DeltaVib_ready=False,
            interpretation='Inward wall sensitivity; does not bound infinite-domain error'))
    state('complete', final_DeltaVib_ready=False)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state('failed', error=str(error), traceback=traceback.format_exc())
        raise
