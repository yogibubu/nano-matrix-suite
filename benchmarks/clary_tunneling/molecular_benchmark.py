"""Native charts, saddle normal forms and IRC for the reconstructed CH3/CH4 PES."""
from math import factorial
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((ROOT/'packages').glob('*/src'))]
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_gf.tunneling_path import internal_path_geometry
from matrix_kinetics.advanced_tunneling import build_sct_path, kinetic_scale_cm
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input
from matrix_trinity.transition_state import (
    TransitionStateField, solve_transition_state_normal_form, transition_state_channel_matrix,
)
from published_surface import MU, DELTA_MAX, saddle, symbolic_derivatives, metric


def multiply(a, b):
    c = {}
    for (i, j), x in a.items():
        for (k, l), y in b.items():
            if i+j+k+l <= 4:
                key = (i+k, j+l); c[key] = c.get(key, 0.)+x*y
    return c


def transform_jet(tensors, dr, dd):
    result = {}
    powers_r = [{(0, 0): 1.}]; powers_d = [{(0, 0): 1.}]
    for _ in range(4):
        powers_r.append(multiply(powers_r[-1], dr))
        powers_d.append(multiply(powers_d[-1], dd))
    for degree, tensor in enumerate(tensors, 1):
        for j in range(degree+1):
            i = degree-j
            coefficient = tensor[(0,)*i+(1,)*j]/factorial(i)/factorial(j)
            for key, value in multiply(powers_r[i], powers_d[j]).items():
                result[key] = result.get(key, 0.)+coefficient*value
    output = []
    for degree in range(1, 5):
        tensor = np.empty((2,)*degree)
        for key in np.ndindex(tensor.shape):
            j = sum(key); i = degree-j
            tensor[key] = result.get((i, j), 0.)*factorial(i)*factorial(j)
        output.append(tensor)
    return output


def chart_field(variant, chart, threshold_cm=0.):
    point = saddle(variant)
    V, gradient, H, C, Q = symbolic_derivatives(variant)(point)
    if np.linalg.norm(gradient)>1e-10:
        raise RuntimeError('unconverged saddle')
    # The exact stationary gradient is zero in the Taylor Hamiltonian.
    gradient = np.zeros(2); rho = point[0]
    if chart == 'polar':
        tensors = [gradient, H, C, Q]; G, G1, G2 = metric(point)
        scalar = 3*kinetic_scale_cm()/(8*MU*rho*rho)
        a = 0.
    elif chart == 'cartesian':
        dr = {(1, 0): 1., (0, 2): 1/(2*rho), (1, 2): -1/(2*rho**2),
              (2, 2): 1/(2*rho**3), (0, 4): -1/(8*rho**3)}
        dd = {(0, 1): 1/rho, (1, 1): -1/rho**2, (2, 1): 1/rho**3,
              (0, 3): -1/(3*rho**3), (3, 1): -1/rho**4, (1, 3): 1/rho**4}
        tensors = transform_jet([gradient, H, C, Q], dr, dd)
        G = np.eye(2)/MU; G1 = np.zeros((2,)*3); G2 = np.zeros((2,)*4)
        # BCRLM +3/8 in polar = planar -1/8 plus invariant +1/2.
        scalar = kinetic_scale_cm()/(2*MU*rho*rho)
        a = 0.
    elif chart == 'valley_adapted':
        # Removes the rho*delta**2 potential cubic, without changing the PES.
        a = -C[0, 1, 1]/(2*H[0, 0])
        tensors = transform_jet([gradient, H, C, Q], {(1, 0): 1., (0, 2): a}, {(0, 1): 1.})
        G, G1, G2 = metric(point)
        G1[0, 1, 1] = G1[1, 0, 1] = -2*a/(MU*rho**2)
        G2[1, 1, 1, 1] = -4*a/(MU*rho**3)
        G2[0, 0, 1, 1] = 8*a*a/(MU*rho**2)
        for i, j in ((0, 1), (1, 0)):
            G2[i, j, 0, 1] = G2[i, j, 1, 0] = 4*a/(MU*rho**3)
        scalar = 3*kinetic_scale_cm()/(8*MU*rho*rho)
    else:
        raise ValueError(chart)
    field = SonicVPT2Input(*tensors[1:], G, G1, G2, scalar, 'complete')
    modal = TransitionStateField.from_trinity(field, barrier_energy_cm=V*CM_PER_HARTREE-threshold_cm,
                                             basis_id=f'{variant}:{chart}')
    return modal, a


def reduced_field(field):
    r = field.reaction_mode
    tensors = [np.array(a, copy=True) for a in (field.cubic_cm, field.quartic_cm,
                                                field.metric_first_cm, field.metric_second_cm)]
    for tensor in tensors:
        for key in np.ndindex(tensor.shape):
            if any(i != r for i in key):
                tensor[key] = 0.
    return TransitionStateField(field.signed_frequencies_cm, *tensors,
        constant_shift_cm=field.constant_shift_cm, barrier_energy_cm=field.barrier_energy_cm,
        basis_id=field.basis_id+':reaction_only_interactions')


def saddle_audit(variant, threshold_cm):
    rows = {}; references = []
    for chart in ('cartesian', 'polar', 'valley_adapted'):
        field, a = chart_field(variant, chart, threshold_cm)
        full = solve_transition_state_normal_form(field)
        reduced = solve_transition_state_normal_form(reduced_field(field))
        matrices = np.array([transition_state_channel_matrix(full, I, [[0], [1], [2]]).real
                             for I in (-.5, 0., .5)])
        references.append(matrices)
        rows[chart] = dict(adaptation_coefficient=a,
            signed_frequencies_cm=field.signed_frequencies_cm.tolist(),
            potential_cubic_norm_cm=float(np.linalg.norm(field.cubic_cm)),
            kinetic_cubic_norm_cm=float(np.linalg.norm(field.metric_first_cm)),
            full_channel_matrices_cm=matrices.tolist(),
            reduced_channel_matrices_cm=[transition_state_channel_matrix(reduced, I, [[0], [1], [2]]).real.tolist()
                                         for I in (-.5, 0., .5)])
    rows['full_coordinate_difference_cm'] = float(max(np.max(abs(x-references[0])) for x in references))
    return rows


def transformed_node(q, derivatives, a, mode_definition):
    V, F, H, *_ = derivatives(q)
    rho, angle = q; z = angle-DELTA_MAX/2
    J = np.array([[1., 2*a*z], [0., 1.]])
    changed_h = J.T@H@J
    changed_h[1, 1] += 2*a*F[0]
    B = 1/(MU*rho*rho); Bs = -2/(MU*rho**3); Bz = 2*a*z*Bs
    G = np.array([[1/MU+4*a*a*z*z*B, -2*a*z*B], [-2*a*z*B, B]])
    dG = np.zeros((2,)*3)
    dG[0, 0] = [4*a*a*z*z*Bs, 8*a*a*z*B+4*a*a*z*z*Bz]
    dG[0, 1] = dG[1, 0] = [-2*a*z*Bs, -2*a*B-2*a*z*Bz]
    dG[1, 1] = [Bs, Bz]
    return internal_path_geometry(J.T@F, changed_h, G, dG,
                                  transverse_mode_definition=mode_definition)


def molecular_path(variant='curvilinear_zpe', chart='valley_adapted',
                   mode_definition='curvilinear_surface', points=401, threshold_cm=0., raw=False):
    derivatives = symbolic_derivatives(variant); point = saddle(variant)
    field, a = chart_field(variant, chart, threshold_cm)
    if chart not in {'polar', 'valley_adapted'}:
        raise ValueError('use covariant modes for the Cartesian-equivalent path')
    # Start along the positive-angle unstable direction, normalized in G^-1.
    eps = 1e-4
    first = point+np.array([0., eps/(np.sqrt(MU)*point[0])])
    def rhs(s, q):
        gradient = derivatives(q)[1]; G = metric(q)[0]
        return -G@gradient/np.sqrt(gradient@G@gradient)
    def stop(s, q):
        return q[0]-13.
    stop.terminal = True; stop.direction = 1
    irc = solve_ivp(rhs, (eps, 40.), first, method='DOP853', rtol=2e-10, atol=2e-12,
                    dense_output=True, events=stop, max_step=.05)
    if not irc.success or not len(irc.t_events[0]):
        raise RuntimeError('IRC did not reach the declared radial endpoint')
    s = np.linspace(0., irc.t_events[0][0], points//2+1)
    q = irc.sol(np.maximum(s, eps)).T; q[0] = point
    q = np.vstack((q[:0:-1]*[1., -1.]+[0., DELTA_MAX], q))
    arc = np.r_[-s[:0:-1], s]
    geometries = []
    for index, p in enumerate(q):
        if index == len(s)-1:
            _, _, H, C, _ = derivatives(point)
            tensors = [np.zeros(2), H, C, derivatives(point)[4]]
            if a:
                tensors = transform_jet(tensors, {(1, 0): 1., (0, 2): a}, {(0, 1): 1.})
            G, G1, _ = metric(point)
            G1[0, 1, 1] = G1[1, 0, 1] = -2*a/(MU*point[0]**2)
            geometry = internal_path_geometry(np.zeros(2), tensors[1], G, G1,
                cubic_hartree=tensors[2], transverse_mode_definition=mode_definition)
        else:
            geometry = transformed_node(p, derivatives, a, mode_definition)
        geometries.append(geometry)
    electronic = np.array([derivatives(p)[0]*CM_PER_HARTREE
        +3*kinetic_scale_cm()/(8*MU*p[0]**2)-threshold_cm for p in q])
    if raw:
        return arc, q, geometries, electronic
    path = build_sct_path(arc, electronic, geometries, basis_id=f'{variant}:{chart}')
    return path, q, geometries, electronic
