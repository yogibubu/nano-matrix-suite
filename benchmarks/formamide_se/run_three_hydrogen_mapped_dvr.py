"""Native three-H DVR on a smooth computational domain; no QM callbacks."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import inspect
import json
import os
import traceback

import numpy as np
from scipy.spatial import ConvexHull
from fit_three_hydrogen_surface import ROOT, BASE, save, design
from refine_three_hydrogen_surface import energy
from matrix_dvr.coordinate_domains import TriangularGaussianDomain, surface_from_cartesian_jet_grid
from matrix_dvr.coordinate_grids import confined_dvr_grid
from matrix_smith import read_gic_definition_from_xyzin, build_eckart_constrained_gic_chart, build_gic_b_matrix
from matrix_rovib.lam_rotation import solve_lam_rotation, write_lam_rotation_surface, write_lam_rotation_result
import matrix_rovib.lam_rotation as kinetic

CM_MHZ = 29979.2458
ROT = 505379.0090099937
REQUEST = Path(os.environ['FAM_MAPPED_REQUEST'])
request = json.loads(REQUEST.read_text())
OUT = BASE / request['output_directory']


def state(stage, **values):
    row = dict(stage=stage, host=os.uname().nodename,
               updated_utc=datetime.now(timezone.utc).isoformat(), **values)
    save(OUT / 'status.json', row)
    print(json.dumps(row), flush=True)


def main():
    if 'oracle' not in os.uname().nodename and os.uname().nodename != 'Mac.homenet.telecomitalia.it':
        raise RuntimeError('Remote numerical work only')
    if request['schema'] != 'matrix.dvr.mapped_field_request.v1':
        raise ValueError('Unsupported mapped-field request')
    if not OUT.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Output must belong to this DVR campaign')
    if kinetic.LAM_KINETIC_CONVENTION != 'matrix.lock.primitive_kinetic_flux.v3':
        raise RuntimeError('Canonical positive Dirichlet operator v3 required')
    digest = hashlib.sha256(inspect.getsource(kinetic._apply_confined_metric_kinetic).encode()).hexdigest()
    if digest != '2aa9e7a378167747cd2efdd49e9ae74c362ababdd0f886e237d362ee64033ddf':
        raise RuntimeError('Canonical kinetic owner digest mismatch')
    shape = tuple(request['grid_shape'])
    if len(shape) != 3 or any(isinstance(n, bool) or int(n) != n or n < 5 for n in shape):
        raise ValueError('Three integer grid dimensions >=5 required')
    shape = tuple(map(int, shape))
    domain = TriangularGaussianDomain.from_dict(request['domain'])
    axes = tuple(confined_dvr_grid(-1., 1., n) for n in shape)
    t = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)
    q, jacobian = domain.evaluate(t)
    det = np.linalg.det(jacobian)
    if not np.all(det > 0):
        raise RuntimeError('Domain orientation is singular')
    modelpath = BASE / 'analytic_fit_lowenergy/selected_potential.json'
    model = json.loads(modelpath.read_text())
    if not model['qualified_for_DVR']:
        raise RuntimeError('The electronic source model did not pass qualification')
    v = energy(model, q)
    if not np.all(np.isfinite(v)) or v.min() < -1e-3:
        raise RuntimeError('Spurious potential minimum on mapped domain')
    provenance = dict(domain=domain.to_dict(), grid_shape=shape,
        request_sha256=hashlib.sha256(REQUEST.read_bytes()).hexdigest(),
        potential_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),
        domain_owner_sha256=hashlib.sha256(Path(inspect.getsourcefile(TriangularGaussianDomain)).read_bytes()).hexdigest(),
        kinetic_function_sha256=digest, kinetic_convention=kinetic.LAM_KINETIC_CONVENTION,
        potential_minimum_cm=float(v.min()), minimum_jacobian_determinant=float(det.min()),
        source_points=95, new_QM_jobs=0, final_DeltaVib_ready=False)
    save(OUT / 'request_provenance.json', provenance)
    cfg = np.load(BASE / 'chart_3D.npz')
    ref, masses, S = cfg['reference_A'], cfg['masses_amu'], cfg['sonic_displacement_per_q']
    definition = read_gic_definition_from_xyzin(ROOT / 'DVR_NH2/smith.xyzin')
    chart = build_eckart_constrained_gic_chart(definition, ref, masses,
                                             max_iterations=80, tolerance=1e-12)
    cache = OUT / 'native_geometry.npz'
    if cache.exists():
        old = np.load(cache)
        if old['q'].shape != q.shape or not np.allclose(old['q'], q, rtol=0, atol=1e-13):
            raise RuntimeError('Native cache belongs to another computational domain')
        xyz, tangent = old['geometry_A'], old['tangents_A_per_q']
    else:
        geometries, derivatives = [], []
        for index, point in enumerate(q):
            try:
                x = chart.geometry_at_displacement_angstrom(S @ point)
            except ValueError as error:
                raise ValueError(f'Native chart failed at grid index {index}, q={point.tolist()}') from error
            B = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=x).rows)
            D = np.linalg.solve(np.vstack([B, chart.rigid_constraint_rows]),
                                np.vstack([S, np.zeros((6, 3))]))
            geometries.append(x)
            derivatives.append(D.reshape(6, 3, 3))
            if index % 500 == 0:
                state('building_mapped_native_metric', completed=index, total=len(q))
        xyz = np.array(geometries).reshape(shape + (6, 3))
        tangent = np.array(derivatives).reshape(shape + (6, 3, 3))
        temporary = OUT / 'native_geometry.tmp.npz'
        np.savez_compressed(temporary, q=q, geometry_A=xyz, tangents_A_per_q=tangent)
        temporary.replace(cache)
    dm = json.loads((BASE / 'analytic_fit_lowenergy/dipole_model.json').read_text())
    mu = np.column_stack([design(q, part['powers'], np.array(dm['scale']), (0, 0, 0))
                          @ part['coefficients'] for part in dm['component_models']])
    mu = (mu @ np.array(dm['frame_columns_in_chart']).T).reshape(shape + (3,))
    surface = surface_from_cartesian_jet_grid(axes, v.reshape(shape)*CM_MHZ, masses,
        xyz, tangent, coordinate_jacobian=jacobian.reshape(shape+(3, 3)),
        periodic=(False, False, False), labels=('t_NH2_oop', 't_CN_torsion', 't_HCO_oop'),
        dipole_au=mu, metadata=dict(provenance, protocol_id='dvr-sparse-analytic-fit.v1',
            molecular_chart_owner='ORACLE/SMITH ESALC-I', frozen_in_plane_modes=9))
    source = write_lam_rotation_surface(OUT / 'surface.npz', surface)
    sampled = np.load(BASE / 'native_modal_source_3D.npz')['q']
    hull = ConvexHull(np.concatenate([sampled, -sampled])).equations
    outside = np.any(q @ hull[:, :3].T + hull[:, 3] > 1e-10, axis=1)
    x0 = ref - np.average(ref, axis=0, weights=masses)
    I0 = sum(m * ((x @ x)*np.eye(3)-np.outer(x, x)) for m, x in zip(masses, x0))
    Be = ROT / np.linalg.eigvalsh(I0)
    rows = []
    for retained in request.get('retained_states', [80, 120]):
        state('diagonalizing', retained_states=retained, grid_shape=shape)
        result = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=retained,
            level_count=8, diagonalizer_backend='arpack', primitive_basis='dvr', workers=1)
        path = write_lam_rotation_result(OUT / f'states{retained}_levels.json', result, surface_path=source)
        levels = json.loads(path.read_text())
        lo, mid, hi = np.sort([r['energy_MHz'] for r in levels['blocks']['1']])[:3] - levels['ground_energy_MHz']
        abc = np.array([mid+hi-lo, lo+hi-mid, lo+mid-hi]) / 2
        vectors = result.basis.vectors
        probability = abs(vectors[:, 0])**2
        probability /= probability.sum()
        moments = vectors.conj().T @ (mu.reshape(-1, 3)*vectors[:, 0, None])
        gaps = (np.array(levels['lam_basis_energies_MHz']) - levels['lam_basis_energies_MHz'][0])/CM_MHZ
        row = dict(grid_shape=shape, retained_states=retained, domain=domain.to_dict(),
            effective_ABC_MHz=abc.tolist(), reduced_DVR_minus_planar_Be_MHz=(abc-Be).tolist(),
            ground_energy_cm=levels['ground_energy_MHz']/CM_MHZ, J0_gaps_cm=gaps[:12].tolist(),
            outer_15percent_computational_face_probability=[float(probability[abs(t[:, i]) > .85].sum()) for i in range(3)],
            ground_probability_outside_sampled_hull=float(probability[outside].sum()),
            IR_gaps_cm=gaps[1:].tolist(), IR_strengths_au2=np.sum(abs(moments[1:])**2, axis=1).tolist(),
            new_QM_jobs=0, final_DeltaVib_ready=False)
        rows.append(row)
        save(OUT / 'results.json', rows)
        np.savez_compressed(OUT / 'ground_probability.npz', probability=probability, t=t, q=q,
                            jacobian_determinant=det)
    state('diagnostic_complete', final_DeltaVib_ready=False, new_QM_jobs=0)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        state('failed', error=str(error), traceback=traceback.format_exc())
        raise
