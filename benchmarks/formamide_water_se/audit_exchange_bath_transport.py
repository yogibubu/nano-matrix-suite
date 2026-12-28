"""Audit the actual water-permutation boundary on every transverse coordinate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('chart', 'path', 'field', 'source', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--permutation', required=True)
    p.add_argument('--water-atoms', required=True, help='JSON zero-based O,H,H indices')
    p.add_argument('--preserve-terminal-profile', action='store_true')
    p.add_argument('--bath-normal-modes', action='store_true')
    a = p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    from matrix_dvr.periodic_normal_frame import exchange_normal_frames, normal_projector_basis
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric, KINETIC_CM_AMU_ANGSTROM2
    from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
    from matrix_rovib.vibin import modes_from_hessian
    from scipy.linalg import eigh
    from matrix_dvr.moving_reference_field import normal_frame_first_jet
    cfg = json.loads(a.chart.read_text()); archived = np.load(a.path); field = np.load(a.field); np.load(a.source)
    tree = InternalTreeChart(tuple(cfg['tree']['order']), tuple(map(tuple, cfg['tree']['references'])))
    path = TerminalAnglePath.from_samples(tree, np.array(cfg['reference_values']), np.array(cfg['active_indices']), archived['phi_rad'], archived['coordinates_A'],
        preserve_terminal_profile=a.preserve_terminal_profile)
    theta = np.linspace(0, np.pi, 129)
    embedded = path.evaluate(np.column_stack([np.zeros((len(theta), 3)), theta]),second=True)
    x, derivative = embedded['geometry_A'], embedded['tangents']; mass = field['masses_amu']
    permutation = np.array(json.loads(a.permutation), int); oxygen, h1, h2 = json.loads(a.water_atoms)
    preferred = np.zeros_like(x[0])
    preferred[h1] = (x[0, h1]-x[0, oxygen])/np.linalg.norm(x[0, h1]-x[0, oxygen])
    preferred[h2] = -(x[0, h2]-x[0, oxygen])/np.linalg.norm(x[0, h2]-x[0, oxygen])
    # The original complete Cartesian field is authoritative. Reconstructing
    # it from an already transported native Hessian would import that earlier
    # chart's residual-gradient and rigid-frame approximations a second time.
    original = field['coordinates_angstrom']
    old = original-np.average(original, axis=0, weights=mass)
    current = x[0]-np.average(x[0], axis=0, weights=mass)
    u, _, vt = np.linalg.svd((old*mass[:, None]).T@current)
    rotation = u@np.diag([1., 1., np.linalg.det(u@vt)])@vt
    alignment_error = float(abs(old@rotation-current).max())
    if alignment_error > 1e-6:
        raise ValueError('The complete parent field and path have different reference geometries')
    bohr_A = .529177210903
    raw = field['F2'].reshape(len(mass), 3, len(mass), 3)*219474.6313705/bohr_A**2
    hc = np.einsum('iajb,ac,bd->icjd', raw, rotation, rotation).reshape(3*len(mass), 3*len(mass))
    initial_frame = None; basis_info = dict(bath_basis='projected atomic stretch orientation')
    if a.bath_normal_modes:
        normal = normal_projector_basis(x[0], derivative[0], mass)
        root = np.sqrt(np.repeat(mass, 3)); weighted_hessian = hc/root[:, None]/root[None, :]
        eigenvalue, modes = eigh(normal.T@weighted_hessian@normal)
        if min(eigenvalue) <= 0:
            raise ValueError('Stable complete transverse parent normal modes required')
        overlap = abs(modes.T@(normal.T@(root*preferred.ravel())))**2
        selected = int(np.argmax(overlap)); indices = [selected]+[i for i in range(len(modes)) if i!=selected]
        initial_frame = normal@modes[:, indices]
        basis_info = dict(bath_basis='parent_normal_modes',
            twist_axis_transverse_frequency_cm=float(np.sqrt(KINETIC_CM_AMU_ANGSTROM2*eigenvalue[selected])),
            twist_axis_water_antisymmetric_stretch_overlap=float(overlap[selected]/sum(overlap)))
    frame = exchange_normal_frames(theta, x, derivative, mass, permutation,
        preferred_twist_axis=None if a.bath_normal_modes else preferred,
        initial_mass_weighted_frame=initial_frame)
    nb = len(frame['bath_exchange']); full_twist = np.eye(nb+7); full_twist[4:4+nb, 4:4+nb] = frame['bath_exchange']
    metrics = []; tangents = []
    for index in (0, -1):
        bath = frame['mass_weighted_frames'][index]/np.sqrt(np.repeat(mass, 3))[:, None]
        first = np.concatenate([derivative[index], bath.reshape(len(mass), 3, nb)], axis=-1)
        tangents.append(first)
        metrics.append(cartesian_internal_rotation_metric(x[index], mass, first)['kinetic_cm'])
    metric_closure = float(abs(metrics[1]-full_twist@metrics[0]@full_twist).max())
    metric_first=[]
    for index in (0,-1):
        q=frame['mass_weighted_frames'][index]
        q1=normal_frame_first_jet(x[index],mass,derivative[index],embedded['second_derivatives'][index],q)
        second=np.zeros((len(mass),3,4+nb,4+nb));second[:,:,:4,:4]=embedded['second_derivatives'][index]
        mixed=(q1/np.sqrt(np.repeat(mass,3))[:,None,None]).reshape(len(mass),3,nb,4)
        second[:,:,:4,4:]=mixed.swapaxes(-1,-2);second[:,:,4:,:4]=mixed
        metric_first.append(cartesian_internal_rotation_metric(x[index],mass,tangents[0 if index==0 else 1],second)['kinetic_first_cm'])
    coordinate_twist=full_twist[:4+nb,:4+nb]
    expected_first=np.einsum('ai,ijk,bj,kc->abc',full_twist,metric_first[0],full_twist,coordinate_twist,optimize=True)
    metric_derivative_closure=float(abs(metric_first[1]-expected_first).max())
    if metric_derivative_closure>1e-6:
        raise ValueError('Transported frame does not close the full first kinetic jet')
    # Full coordinate tangents in a body-fixed chart include rigid components.
    # At a reference with finite residual gradient the raw Cartesian Hessian
    # does not annihilate those rotations. Use the same Eckart vibrational
    # projection as the source Cartesian normal-mode reference.
    eckart = mass_eckart_cartesian_jet(x[0], x[0], mass, tangents[0])
    first = eckart['tangents'].reshape(-1, 4+nb)
    force = first.T @ hc @ first
    reference_w, _ = modes_from_hessian(mass, field['F2'][np.tril_indices(3*len(mass))], original)
    chart_w = np.sqrt(eigh(force, np.linalg.inv(metrics[0][:4+nb, :4+nb]), eigvals_only=True))
    frequency_error = float(abs(chart_w-reference_w).max())
    if frequency_error > 1e-4:
        raise ValueError('Moving reference failed full Cartesian harmonic closure: '+str(frequency_error))
    sb = frame['bath_exchange']; hb = force[4:, 4:]
    odd_force = .5*(hb-sb@hb@sb)
    result = dict(new_QM=0, transverse_count=nb, preserve_terminal_profile=a.preserve_terminal_profile,
        **basis_info,
        endpoint_normal_transport_determinant=frame['endpoint_determinant'],
        bath_exchange_diagonal=np.diag(sb).tolist(),
        identity_bath_exchange_allowed=bool(np.allclose(sb, np.eye(nb))),
        permutation_frame_closure_error=frame['exchange_closure_error'],
        frame_orthogonality_error=frame['orthogonality_error'],
        minimum_transport_step_overlap=frame['minimum_transport_step_overlap'],
        complete_kinetic_permutation_closure_cm=metric_closure,
        complete_kinetic_first_jet_closure_cm=metric_derivative_closure,
        closing_schedule=frame['closing_schedule'],
        maximum_exchange_odd_bath_force_cm=float(abs(odd_force).max()),
        relative_exchange_odd_bath_force=float(np.linalg.norm(odd_force)/np.linalg.norm(hb)),
        force_reference='Complete Cartesian Hessian on reference Eckart-projected tangents; no raw body-frame rotational contamination',
        full_Cartesian_reference_alignment_error_A=alignment_error,
        full_Cartesian_harmonic_closure_cm=frequency_error,
        full_Cartesian_frequencies_cm=reference_w.tolist(),
        physical_sector_rule='The rotor Fourier parity must be multiplied by the transverse oscillator exchange parity',
        source_sha256={key: hashlib.sha256(getattr(a, key).read_bytes()).hexdigest()
                       for key in ('chart', 'path', 'field', 'source')},
        scope='Moving-frame boundary audit; no source mode deletion and no new electronic acquisition',
        final_DeltaVib_ready=False, SE_ready=False)
    if metric_closure > 1e-7:
        raise ValueError('Full kinetic metric does not transform with the derived bath exchange')
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/'result.json').exists():
        raise FileExistsError('Completed exchange audit is preserved')
    np.savez_compressed(a.output/'moving_frame.npz', theta_rad=theta, geometry_A=x,
        closing_schedule=np.array(frame['closing_schedule']),
        active_tangents=derivative, parent_force_cm=force, parent_kinetic_cm=metrics[0],
        **{k: v for k, v in frame.items() if isinstance(v, np.ndarray)})
    (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
