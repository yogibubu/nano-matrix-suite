"""Fit the finite S2 inversion cut in a physical periodic ring-flap angle.

Uses actual E/G/H and the registered periodic analytic-fit owner; no QM calls.
This scalar cut does not determine unmeasured transverse anharmonic terms.
"""
import json
from pathlib import Path
import socket
from types import SimpleNamespace
import numpy as np
from matrix_chem.primitive_coordinates import Primitive, eval_primitive, primitive_b_matrix
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
from matrix_zaff.flap_ring import balanced_flap_stencils
from matrix_dvr.analytic_surface import run_analytic_surface_request

ROOT = Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')
BOHR = .529177210903
CM = 219474.6313705


def main():
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    data = np.load(ROOT/'finite-observations.npz')
    path = np.load(ROOT/'path.npz')
    delta = path['displacement_angstrom'].ravel()
    stencils = balanced_flap_stencils((1, 2, 3, 4, 5, 6))
    candidates = [Primitive('dihedral', atoms) for atoms in stencils]
    reference = data['coordinates_bohr'][0]*BOHR
    primitive = max(candidates, key=lambda p:abs(primitive_b_matrix([p], reference)[0]@delta))
    planar_angle = eval_primitive(primitive, path['planar_projection_angstrom'])
    angles = []
    derivatives = []
    observations = []
    for t, energy, gradient, hessian in zip(data['t'],
            data['energy_hartree'], data['gradient_hartree_per_bohr'], data['hessian_hartree_per_bohr2']):
        # Frozen inputs, rather than rounded FCHK coordinates, define the path.
        xyz = path['planar_projection_angstrom']+float(t)*path['displacement_angstrom']
        angle = np.angle(np.exp(1j*(eval_primitive(primitive, xyz)-planar_angle)))
        first = float(primitive_b_matrix([primitive], xyz)[0]@delta)
        # The analytic ZAFF Hessian owner consumes one-based SMITH atom labels;
        # the CHEM value/B-row owner above consumes zero-based atom indices.
        smith_primitive = SimpleNamespace(function='D', atoms=tuple(i+1 for i in primitive.atoms))
        second = sum(value*delta[i]*delta[j]
                     for i, j, value in analytic_basic_primitive_second_derivative(smith_primitive, xyz).entries)
        if abs(first) < 1e-6:
            raise ValueError('Ring angle is not regular along the finite path')
        et = float(gradient@(delta/BOHR)*CM)
        ett = float((delta/BOHR)@hessian@(delta/BOHR)*CM)
        angles.append(float(angle))
        derivatives.append([first, float(second)])
        observations.append([(energy-data['energy_hartree'][0])*CM,
                             et/first, ett/first**2-et*second/first**3])
    q = np.array(angles)-angles[0]
    y = np.array(observations).T
    scale = abs(angles[0])
    request = dict(schema='matrix.dvr.analytic_surface_request.v1',
        family='affine_periodic_hermite', coordinate_unit='radian', energy_unit='cm^-1',
        coordinates_radian=q[:, None].tolist(), observations_E_G_H=y.tolist(),
        reference_energy_cm=float(y[0, 0]), reference_gradient_cm_per_rad=[float(y[1, 0])],
        reference_hessian_cm_per_rad2=[[float(y[2, 0])]],
        feature_scales_radian=[scale], reflection_offset_radian=[-2*angles[0]],
        sample_budget=5, adaptive_qm=False, validation_indices=[3],
        max_validation_error_cm=2., derivative_length_radian=scale,
        periodic_shape_gate=dict(minimum_count=2, minimum_energy_floor_cm=-2., nodes=4096),
        output_directory='periodic-inversion-fit-v3',
        candidates=[dict(name=f'degree{degree}', powers=[[k] for k in range(degree+1)])
                    for degree in (4, 6, 8, 10)])
    out = ROOT/'inversion-cut'
    out.mkdir(exist_ok=True)
    request_path = out/'analytic-request-v3.json'
    if request_path.exists() and json.loads(request_path.read_text()) != request:
        raise ValueError('Frozen analytic request changed')
    request_path.write_text(json.dumps(request, indent=2)+'\n')
    evidence = dict(primitive_kind=primitive.kind, atoms_1based=[i+1 for i in primitive.atoms],
        planar_angle_radian=float(planar_angle), reference_displacement_radian=angles[0],
        angles_radian=angles, derivatives_angle_along_t=derivatives,
        source_t=data['t'].tolist(), coordinate='actual periodic ring-flap angle on the frozen Cartesian chord',
        nonzero_reference_gradient_preserved=True, new_electronic_points=0,
        coordinate_geometry='frozen input geometry; FCHK E/G/H rigidly restored to input frame',
        analytic_Hessian_owner_atom_labels='one-based SMITH labels; explicit adapter from CHEM zero-based atoms',
        unmeasured_transverse_terms_determined=False)
    (out/'coordinate-provenance-v2.json').write_text(json.dumps(evidence, indent=2)+'\n')
    result = run_analytic_surface_request(request_path)
    print(Path(result).read_text(), flush=True)


if __name__ == '__main__':
    main()
