"""Constrained J=0 inversion-cut DVR from a qualified periodic function.

Keeps the original electronic envelope. Domain sensitivity is reported
separately from numerical convergence; no optical spectrum is inferred.
"""
import argparse
import json
from pathlib import Path
import socket
from time import perf_counter
import numpy as np
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
from matrix_chem.primitive_coordinates import Primitive, eval_primitive, primitive_b_matrix
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_dvr.affine_periodic import AffinePeriodicHermiteSurface
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.full_metric import cartesian_internal_rotation_metric

ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extend-model',action='store_true',
        help='Audit nuclear convergence on the shape-qualified periodic continuation; not additional electronic validation')
    args = parser.parse_args()
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    out = ROOT/'inversion-cut'
    report = json.loads((out/'periodic-inversion-fit-v3/analytic_surface_result.json').read_text())
    if report['status'] != 'fit_validated':
        raise ValueError('Validated resident analytic fit required')
    if args.extend_model and not report['selected'].get('qualified_shape',False):
        raise ValueError('A passing full-period shape gate is required before model continuation')
    model = AffinePeriodicHermiteSurface.from_dict(json.loads(Path(report['artifact']).read_text()))
    provenance = json.loads((out/'coordinate-provenance-v2.json').read_text())
    primitive = Primitive('dihedral', tuple(i-1 for i in provenance['atoms_1based']))
    request = json.loads((ROOT/'request.json').read_text())
    masses = read_gaussian_fchk(Path(request['source'])).masses_amu
    path = np.load(ROOT/'path.npz')
    base = path['planar_projection_angstrom']
    delta = path['displacement_angstrom']
    reference_angle = provenance['reference_displacement_radian']
    planar_angle = provenance['planar_angle_radian']
    def angle(t):
        return float(np.angle(np.exp(1j*(eval_primitive(primitive, base+t*delta)-planar_angle))))
    def potential(points):
        q = np.array([angle(t)-reference_angle for t in points[:, 0]])[:, None]
        return model.evaluate(q,allow_extrapolation=args.extend_model)
    def slope(t):
        q = np.array([[angle(t)-reference_angle]])
        return float(model.evaluate(q, [1])[0]*(primitive_b_matrix([primitive],base+t*delta)[0]@delta.ravel()))
    mesh = np.linspace(-1.5, 1.5, 601)
    slopes = np.array([slope(t) for t in mesh])
    roots = []
    for lo, hi, a, b in zip(mesh[:-1], mesh[1:], slopes[:-1], slopes[1:]):
        if a*b < 0 or abs(a)<1e-9:
            root = float(lo if abs(a)<1e-9 else brentq(slope, lo, hi))
            if not roots or abs(root-roots[-1]) > 1e-6:
                roots.append(root)
    extrema = [dict(t=t, energy_cm=float(potential(np.array([[t]]))[0]),
        kind='minimum' if slope(t+1e-5)>slope(t-1e-5) else 'maximum') for t in roots]
    if [row['kind'] for row in extrema] != ['minimum', 'maximum', 'minimum']:
        raise ValueError('Unexpected extrema in the measured electronic envelope')
    runs = []
    controls = [(1.35,40,128),(1.5,24,96),(1.5,40,128),(1.5,56,192)]
    if args.extend_model:
        controls += [(2.,56,192),(2.5,64,256),(3.,80,320),(3.,96,384),(3.5,112,448)]
    for wall, count, quadrature in controls:
        start = perf_counter()
        cache = {}
        def fields(points):
            key = (points.shape,points.tobytes())
            if key not in cache:
                values = [cartesian_internal_rotation_metric(base+t*delta,masses,
                    delta[...,None],np.zeros(delta.shape+(1,1))) for t in points[:,0]]
                cache[key] = (np.array([v['kinetic_cm'][0,0] for v in values])[:,None,None],
                              np.array([v['log_volume_gradient'] for v in values]))
            return cache[key]
        operator = CurvilinearSineDVR([[-wall,wall]],[count],[quadrature],
            lambda q:fields(q)[0],lambda q:fields(q)[1],potential)
        solution = operator.solve(levels=6,tolerance=1e-11)
        waves = operator.quadrature_wavefunctions(solution['eigenvectors'])
        edge = abs(operator.points[:,0]) > .9*wall
        tail = np.sum(abs(waves[edge])**2,axis=0)
        row = dict(wall_t=wall,basis_count=count,quadrature=quadrature,
            energies_cm=solution['energies_cm'].tolist(),
            excitation_energies_cm=(solution['energies_cm']-solution['energies_cm'][0]).tolist(),
            maximum_residual_cm=float(max(solution['residuals_cm'])),
            probability_outer_ten_percent=tail.tolist(),seconds=perf_counter()-start)
        runs.append(row)
        np.savez_compressed(out/f'cut-dvr-wall{wall}-n{count}.npz',**{k:v for k,v in solution.items() if k!='diagnostics'})
    result = dict(schema='matrix.pyrone.s2.constrained_inversion_dvr.v1',host=socket.getfqdn(),
        fit_artifact_sha256=report['artifact_sha256'],extrema=extrema,runs=runs,
        basis_energy_increment_cm=(np.array(runs[3]['energies_cm'])-np.array(runs[2]['energies_cm'])).tolist(),
        wall_energy_increment_cm=(np.array(runs[2]['energies_cm'])-np.array(runs[0]['energies_cm'])).tolist(),
        new_electronic_points=0,full_internal_rotation_metric=True,physical_volume_connection=True,
        scope='one constrained Cartesian chord parameterized by a periodic physical angle; other internal coordinates clamped; not a full molecular VCI or optical spectrum',
        electronic_extrapolation=False,analytic_model_continuation_beyond_source=args.extend_model,
        domain_convergence_certified=False)
    if args.extend_model:
        increment=np.array(runs[-1]['energies_cm'])-np.array(runs[-2]['energies_cm'])
        result.update(model_continuation_wall_increment_cm=increment.tolist(),
            first_two_model_levels_domain_stable_0p1cm=bool(max(abs(increment[:2]))<.1),
            electronic_validation_of_continuation=False)
    name='dvr-model-continuation.json' if args.extend_model else 'dvr-qualification.json'
    (out/name).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
