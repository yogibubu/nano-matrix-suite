"""Reference-jet matched periodic geometry and positive connection completion.

The archived Cartesian path supplies higher angular orders of inverse inertia
and of its mechanical connection. Each is stripped of its own local jet before
addition to the complete parent reference. The rotational Schur completion is
then rebuilt from the same full connection and frozen full vibrational metric.
No experimental quantity is fitted. Transverse geometric response beyond the
parent reference is still an approximation; this is not a qualified SE model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('chart', 'path', 'field', 'rotational-jets', 'reference', 'pilot', 'inertia-audit', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--nodes', type=int, default=256)
    a = p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
    report = json.loads((a.pilot/'result.json').read_text())
    cfg = json.loads(a.chart.read_text()); source = np.load(a.reference); field = np.load(a.field)
    jets = np.load(a.rotational_jets); archived = np.load(a.path)
    tree = InternalTreeChart(tuple(cfg['tree']['order']), tuple(map(tuple, cfg['tree']['references'])))
    path = TerminalAnglePath.from_samples(tree, np.array(cfg['reference_values']), np.array(cfg['active_indices']), archived['phi_rad'], archived['coordinates_A'])
    n = len(source['full_force_cm']); jac = np.eye(n)
    jac[3, 3] = report['reference_audit']['reference_water_native_angle_speed']
    inverse = np.linalg.inv(jac)
    mass = jac.T @ source['full_covariant_mass_metric'] @ jac
    g = KINETIC_CM_AMU_ANGSTROM2*np.linalg.inv(mass); invg = np.linalg.inv(g)
    b0 = jets['equilibrium_tensor_cm']
    b1 = np.einsum('abi,ij->abj', jets['rotation_first_cm'], jac)
    b2 = np.einsum('abij,is,jt->abst', jets['rotation_second_cm'], jac, jac)
    cross = np.einsum('si,iaj,jt->sat', inverse, jets['coriolis_first_cm'], jac)
    omega_first = -np.einsum('uv,vat->uat', invg, cross)
    # B_connection = Omega.T G Omega / 2; its complete local curvature.
    product = np.einsum('uai,uv,vbj->abij', omega_first, g, omega_first, optimize=True)
    connection_second = .5*(product+product.swapaxes(-1, -2))
    inertial_second = b2-connection_second
    theta = np.arange(a.nodes)*2*np.pi/a.nodes
    embedded = path.evaluate(np.column_stack([np.zeros((a.nodes, 3)), theta]), second=True)
    axes = jets['reference_axes']; masses = field['masses_amu']
    x = embedded['geometry_A'] @ axes
    d = np.einsum('pias,ab->pibs', embedded['tangents'], axes)
    dd = np.einsum('piast,ab->pibst', embedded['second_derivatives'], axes)
    x -= np.einsum('i,pia->pa', masses, x)[:, None]/sum(masses)
    d -= np.einsum('i,pias->pas', masses, d)[:, None]/sum(masses)
    dd -= np.einsum('i,piast->past', masses, dd)[:, None]/sum(masses)
    inertia = np.einsum('i,pia,pia->p', masses, x, x)[:, None, None]*np.eye(3)-np.einsum('i,pia,pib->pab', masses, x, x)
    inv = np.linalg.inv(inertia)
    c = np.einsum('i,pisa->pas', masses, np.cross(x[:, :, None, :], d.swapaxes(-1, -2)))
    actual_omega = np.einsum('pab,pbs->psa', inv, c)
    i1 = 2*np.einsum('i,ia,ia->', masses, x[0], d[0, :, :, 3])*np.eye(3)
    i1 -= np.einsum('i,ia,ib->ab', masses, d[0, :, :, 3], x[0])+np.einsum('i,ia,ib->ab', masses, x[0], d[0, :, :, 3])
    c1 = np.einsum('i,isa->as', masses, np.cross(d[0, :, None, :, 3], d[0].swapaxes(-1, -2))
                   +np.cross(x[0, :, None, :], dd[0, :, :, :, 3].swapaxes(-1, -2)))
    actual_omega_first = (inv[0] @ c1-inv[0] @ i1 @ inv[0] @ c[0]).T
    delta_omega = actual_omega-actual_omega[0]-np.sin(2*theta)[:, None, None]*actual_omega_first/2
    omega = np.sin(2*theta)[:, None, None]*omega_first[:, :, 3]/2
    omega[:, :4] += delta_omega
    # Reuse the independently audited exact path inertial residual. Interpolate
    # its Fourier function rather than a second numerical derivative estimate.
    audit = np.load(a.inertia_audit)
    residual = audit['higher_order_tensor_MHz'][:-1]/29979.2458
    if residual.shape[0] != a.nodes:
        raise ValueError('A matching uniform audited inertia grid is required')
    fast = np.delete(np.arange(n), 3); of = omega_first[:, :, fast]
    inertial_constant = (b0[None]+np.sin(2*theta)[:, None, None]*b1[:, :, 3]/2
        +(1-np.cos(2*theta))[:, None, None]*inertial_second[:, :, 3, 3]/4+residual)
    inertial_linear = (np.broadcast_to(b1[:, :, fast], (a.nodes, 3, 3, len(fast))).copy()
        +np.sin(2*theta)[:, None, None, None]*inertial_second[:, :, fast, 3]/2)
    coriolis = -np.einsum('uv,pva->pua', g, omega)
    connection_constant = .5*np.einsum('pua,uv,pvb->pab', omega, g, omega, optimize=True)
    connection_linear = .5*(np.einsum('uai,uv,pvb->pabi', of, g, omega, optimize=True)
                            +np.einsum('pua,uv,vbi->pabi', omega, g, of, optimize=True))
    rotation_constant = inertial_constant+connection_constant
    rotation_linear = inertial_linear+connection_linear
    fft = lambda array: np.fft.fft(array, axis=0)/a.nodes
    coeff_f = fft(coriolis); coeff_b = fft(rotation_constant); coeff_l = fft(rotation_linear)
    frequency = np.fft.fftfreq(a.nodes, 1/a.nodes)
    def jet(array, order):
        return np.einsum('k,k...->...', (1j*frequency)**order, array).real
    full_closure = dict(coriolis_origin=float(abs(jet(coeff_f, 0)).max()),
        coriolis_first=float(abs(jet(coeff_f, 1)-cross[:, :, 3]).max()),
        rotation_origin=float(abs(jet(coeff_b, 0)-b0).max()),
        rotation_first=float(abs(jet(coeff_b, 1)-b1[:, :, 3]).max()),
        rotation_second=float(abs(jet(coeff_b, 2)-b2[:, :, 3, 3]).max()),
        rotation_fast_first=float(abs(jet(coeff_l, 0)-b1[:, :, fast]).max()),
        rotation_fast_mixed=float(abs(jet(coeff_l, 1)-b2[:, :, fast, 3]).max()))
    if max(full_closure.values()) > 1e-7:
        raise ValueError('Geometric completion failed its matched parent reference jets: '+str(full_closure))
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/'result.json').exists():
        raise FileExistsError('Completed geometric rotational profile is preserved')
    np.savez_compressed(a.output/'profiles.npz', frequencies=frequency, coriolis_constant=coeff_f,
        rotation_constant=coeff_b, rotation_linear=coeff_l,
        rotation_fast_second=b2[:, :, fast[:, None], fast[None, :]],
        source_coriolis_first_theta=cross[:, :, 3], source_rotation_origin=b0,
        source_rotation_first_theta=b1[:, :, 3], source_rotation_second_theta=b2[:, :, 3, 3],
        source_rotation_fast_first=b1[:, :, fast], source_rotation_fast_mixed=b2[:, :, fast, 3])
    result = dict(new_QM=0, reference_jet_closure=full_closure,
        source_sha256={key: hashlib.sha256(getattr(a, key).read_bytes()).hexdigest()
            for key in ('chart', 'path', 'field', 'rotational_jets', 'reference', 'inertia_audit')},
        scope='Higher-order Cartesian path inertia and mechanical connection; complete positive rotational Schur completion with the same frozen full nuclear metric',
        caveat='No global transverse force or geometry response beyond the parent reference has been acquired',
        final_DeltaVib_ready=False, SE_ready=False)
    (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
