"""Complete-field rotational metric jets in a linear static-mean chart.

This prepares local polynomial observables for coupled nuclear controls. It
does not fit geometry or assign water-exchange/tunnelling symmetry sectors.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('chart', 'source', 'field', 'coupled-reference', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it', 'oracle.sns.it'):
        raise RuntimeError('Verified compute host required')
    from matrix_dvr.internal_tree import InternalTreeChart
    from matrix_dvr.full_metric import cartesian_internal_rotation_metric
    from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
    from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
    cfg = json.loads(a.chart.read_text())
    tree = InternalTreeChart(tuple(cfg['tree']['order']), tuple(map(tuple, cfg['tree']['references'])))
    source = np.load(a.source); field = np.load(a.field); ref = np.load(a.coupled_reference)
    order = source['coordinate_order']; transform = ref['mean_transform']; mass = field['masses_amu']
    x = tree.geometry(np.array(cfg['reference_values'])); n = len(order)
    jet = tree.cartesian_jet(x)
    d = jet['tangent'][:, order] @ transform
    dd = np.einsum('aij,is,jt->ast', jet['second'][:, order[:, None], order[None, :]], transform, transform)
    e = mass_eckart_cartesian_jet(x, x, mass, d.reshape(len(mass), 3, n), dd.reshape(len(mass), 3, n, n))
    centered = x-np.average(x, axis=0, weights=mass)
    inertia = np.eye(3)*np.einsum('i,ia,ia->', mass, centered, centered)-np.einsum('i,ia,ib->ab', mass, centered, centered)
    _, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    xx = e['coordinates_angstrom'] @ axes
    first = np.einsum('ias,ab->ibs', e['tangents'], axes)
    second = np.einsum('iast,ab->ibst', e['second_derivatives'], axes)
    metric = cartesian_internal_rotation_metric(xx, mass, first, second)
    rotation = eckart_rotational_metric_second(xx, mass, first, second)
    error = float(abs(metric['covariant_metric'][:n, :n]-ref['full_covariant_mass_metric']).max())
    if error > 1e-8:
        raise ValueError('Rotational and nuclear metric references differ')
    a.output.mkdir(parents=True, exist_ok=True)
    target = a.output/'rotational_jets.npz'
    if target.exists():
        raise FileExistsError('Completed local rotational jets are preserved')
    np.savez_compressed(target,
        equilibrium_tensor_cm=metric['kinetic_cm'][n:, n:]/2,
        rotation_first_cm=metric['kinetic_first_cm'][n:, n:, :]/2,
        rotation_second_cm=rotation['rotational_second_cm']/2,
        coriolis_first_cm=metric['kinetic_first_cm'][:n, n:, :],
        reference_axes=axes)
    result = dict(new_QM=0, complete_modes=n, mass_metric_error=error,
        equilibrium_constants_MHz=(np.diag(metric['kinetic_cm'][n:, n:])*29979.2458/2).tolist(),
        source_sha256={key: hashlib.sha256(getattr(a, key).read_bytes()).hexdigest()
                       for key in ('chart', 'source', 'field', 'coupled_reference')},
        scope='Second-order local rotational metric and linear Coriolis vertex in a frozen nuclear metric control')
    (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
