"""Separate higher-order path inertia from a local periodic tensor extension.

An observable-only sensitivity check. The exact path inverse inertia minus
its own minimum pi-periodic value/gradient/curvature continuation vanishes
through second order at the parent. Adding its expectation does not alter a
local VPT2 counterterm. No geometric response or global Coriolis field is
thereby acquired or qualified, and no SE fit is performed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('chart', 'path', 'field', 'rotational-jets', 'pilot', 'rotation', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.terminal_angle_path import TerminalAnglePath
    from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2
    cfg = json.loads(a.chart.read_text())
    tree = InternalTreeChart(tuple(cfg['tree']['order']), tuple(map(tuple, cfg['tree']['references'])))
    src = np.load(a.path); field = np.load(a.field); jets = np.load(a.rotational_jets)
    path = TerminalAnglePath.from_samples(tree, np.array(cfg['reference_values']), np.array(cfg['active_indices']),
                                         src['phi_rad'], src['coordinates_A'])
    masses = field['masses_amu']; axes = jets['reference_axes']
    theta = np.linspace(0, 2*np.pi, 257)
    geometry = path.evaluate(np.column_stack([np.zeros((len(theta), 3)), theta]))['geometry_A'] @ axes
    geometry -= np.einsum('i,pia->pa', masses, geometry)[:, None]/sum(masses)
    inertia = np.einsum('i,pia,pia->p', masses, geometry, geometry)[:, None, None]*np.eye(3)
    inertia -= np.einsum('i,pia,pib->pab', masses, geometry, geometry)
    tensors = KINETIC_CM_AMU_ANGSTROM2*np.linalg.inv(inertia)/2
    origin = path.evaluate(np.zeros((1, 4)), second=True)
    x = geometry[0]
    d = origin['tangents'][0, :, :, 3] @ axes
    dd = origin['second_derivatives'][0, :, :, 3, 3] @ axes
    d -= np.average(d, axis=0, weights=masses); dd -= np.average(dd, axis=0, weights=masses)
    i1 = 2*np.einsum('i,ia,ia->', masses, x, d)*np.eye(3)
    i1 -= np.einsum('i,ia,ib->ab', masses, d, x)+np.einsum('i,ia,ib->ab', masses, x, d)
    i2 = 2*(np.einsum('i,ia,ia->', masses, d, d)+np.einsum('i,ia,ia->', masses, x, dd))*np.eye(3)
    i2 -= 2*np.einsum('i,ia,ib->ab', masses, d, d)
    i2 -= np.einsum('i,ia,ib->ab', masses, dd, x)+np.einsum('i,ia,ib->ab', masses, x, dd)
    inv = np.linalg.inv(inertia[0]); factor = KINETIC_CM_AMU_ANGSTROM2/2
    first = -factor*inv @ i1 @ inv
    second = factor*(2*inv @ i1 @ inv @ i1 @ inv-inv @ i2 @ inv)
    minimum = tensors[0]+np.sin(2*theta)[:, None, None]*first/2+(1-np.cos(2*theta))[:, None, None]*second/4
    residual = (tensors-minimum)*29979.2458
    exchange_error = float(abs(tensors[:128]-tensors[128:256]).max())
    rotation = json.loads(a.rotation.read_text()); rows = []
    for record in rotation['sectors']:
        parity = record['sector']; states = np.load(a.pilot/f'sector_{parity}_states.npz')
        if not np.array_equal(theta, states['theta_rad']):
            raise ValueError('Saved physical angular density grid differs')
        rho = states['physical_angular_probability_density']
        normalization = float(np.trapezoid(rho, theta))
        if abs(normalization-1) > 1e-7:
            raise ValueError('Physical angular density is not normalized')
        expectation = np.trapezoid(rho[:, None, None]*residual, theta, axis=0)
        candidate = np.array(record['hybrid_tensor_MHz'])+expectation
        principal = np.linalg.eigvalsh(candidate)[::-1]
        rows.append(dict(sector=parity, higher_path_inertia_tensor_MHz=expectation.tolist(),
            source_hybrid_BplusC_MHz=record['hybrid_BplusC_MHz'],
            sensitivity_ABC_MHz=principal.tolist(), sensitivity_BplusC_MHz=float(sum(principal[1:])),
            interpretation='Observable-only continuation sensitivity; not a qualified replacement for the full global rotational metric'))
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output/'result.json').exists():
        raise FileExistsError('Completed path observable audit is preserved')
    result = dict(new_QM=0, half_period_inverse_inertia_error_cm=exchange_error,
        maximum_higher_order_path_tensor_MHz=float(abs(residual).max()), sectors=rows,
        source_centroid_BplusC_MHz=rotation['hybrid_BplusC_centroid_MHz'],
        sensitivity_centroid_BplusC_MHz=float(np.mean([r['sensitivity_BplusC_MHz'] for r in rows])),
        parent_reference_counterterm_change='Zero through second order by construction',
        source_sha256={key: hashlib.sha256(getattr(a, key).read_bytes()).hexdigest()
                       for key in ('chart', 'path', 'field', 'rotational_jets', 'rotation')},
        final_DeltaVib_ready=False, SE_ready=False)
    np.savez_compressed(a.output/'path_inertia.npz', theta_rad=theta, exact_tensor_MHz=tensors*29979.2458,
                        minimum_reference_jet_tensor_MHz=minimum*29979.2458, higher_order_tensor_MHz=residual)
    (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
