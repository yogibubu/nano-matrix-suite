"""Recover missing Cartesian packets at the six already acquired NH3 centers.

The compact projected-Hessian archive still fixes every geometry. Only missing
Cartesian packets are replayed, with the original fixed analytic-gradient
stencil. This is not a new IRC, QM, or DVR acquisition plan.
"""
import argparse
import ctypes
from pathlib import Path
import socket

import numpy as np

from refit_stationary_zaff_hierarchy import configure, save, digest
from validate_stationary_zaff_hierarchy import source_pes


def recover(job, data):
    archive = data/'docs/reports/local_native_transfer_20261027/H_NH3/native_kernel_observations.npz'
    saved = dict(np.load(archive))
    positions, geometries = saved['positions'], saved['geometries']
    if not np.array_equal(positions, np.array([-.5, -.15, -.05, 0., .15, .5])):
        raise ValueError('the original fixed six-center archive is required')
    energy, sha = source_pes(job, data, 'H_NH3')
    function = energy.library.pes_
    folder = data/'docs/reports/nh3_native_scalar_qualification_20261026'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for arc, xyz in zip(positions, geometries):
        target = folder/f'cartesian_anchor_{arc:+.2f}.npz'
        if target.exists():
            rows.append(dict(arc=arc, resumed_existing=True, sha256=digest(target)))
            continue
        calls = 0
        def jet(x):
            nonlocal calls
            p, g, d = np.empty(1, order='F'), np.empty((1, 5, 3), order='F'), np.empty((1, 1, 5, 3), order='F')
            function(np.asfortranarray(x), ctypes.byref(ctypes.c_int(1)), p, g, d)
            calls += 1
            return float(p[0]/27.211386), g[0].ravel()/51.422067/.529177210903
        e, g = jet(xyz)
        step = 1e-4
        H = np.zeros((15, 15))
        for i, delta in enumerate(np.eye(15)*step):
            H[:, i] = (jet(xyz+delta.reshape(5, 3))[1]-jet(xyz-delta.reshape(5, 3))[1])/(2*step)
        asymmetry = float(np.max(abs(H-H.T)))
        np.savez_compressed(target, arc=arc, xyz=xyz, energy=e, gradient=g, hessian=(H+H.T)/2)
        rows.append(dict(arc=arc, resumed_existing=False, sha256=digest(target),
                         analytical_PES_gradient_calls=calls, hessian_antisymmetry=asymmetry))
        save(folder/'recovered_cartesian_checkpoints.json', dict(source_PES_sha256=sha,
            original_projected_archive_sha256=digest(archive), rows=rows,
            source_centers_unchanged=True, QM_jobs=0, new_IRC_centers=0, new_DVR_centers=0,
            gradient_stencil_angstrom=step, reason='original complete packets unavailable; compact projected archive preserved'))
        print('RECOVERED_CARTESIAN_PACKET', arc, calls, flush=True)


if __name__ == '__main__':
    if socket.getfqdn() != 'oracle.sns.it':
        raise RuntimeError('verified Oracle required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--shared-code', type=Path, required=True)
    args = parser.parse_args()
    configure(args.job, args.data, args.shared_code)
    recover(args.job, args.data)
