"""Induced two-coordinate kinetic metric from the relaxed TS-mode bath."""

from __future__ import annotations

import json
from typing import Callable

import numpy as np
from scipy.interpolate import RectBivariateSpline

from symmetric_qim_dvr import HERE, RESULTS


Q_NODES = np.array((0., .2, .4, .6, .8, 1., 1.2))
T_NODES = np.array((-1.2, -.8, -.4, 0., .4, .8, 1.2))


def relaxed_bath_metric() -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return g_ab for the optimized 19-mode manifold, with exact C2 parity."""
    symmetry = json.loads((RESULTS / "symmetric_internal_mode_analysis.json").read_text())
    modes = symmetry["ts_bath_even_displacement"]["modes_by_displacement"]
    parity = np.ones(20)
    for row in modes:
        parity[row["ts_mode"] - 2] = row["symmetry_parity"]
    if parity[3] != 1:
        raise ValueError("the explicit transverse coordinate must be C2-even")
    bath = np.empty((len(Q_NODES), len(T_NODES), 20))
    for i, q in enumerate(Q_NODES):
        for j, t in enumerate(T_NODES):
            if t == 0:
                record = HERE / f"Q{q:.5f}" / "optimized.json"
            else:
                record = HERE / f"S_q{q:.5f}_t{t:+.5f}" / "optimized.json"
            bath[i, j] = json.loads(record.read_text())["bath_coordinates"]
        if np.max(np.abs(bath[i, :, 3] - bath[i, 3, 3] - T_NODES)) > 1e-7:
            raise ValueError("active transverse coordinate is inconsistent")
    # Exactly C2-equivalent negative-Q geometries. Odd bath coordinates vanish
    # on the symmetry plane, within numerical relaxation tolerance.
    bath[0, :, parity < 0] = 0.
    extended_q = np.r_[-Q_NODES[:0:-1], Q_NODES]
    extended_bath = np.concatenate((bath[:0:-1] * parity, bath), axis=0)
    splines = [RectBivariateSpline(extended_q, T_NODES,
                                    extended_bath[:, :, k], kx=3, ky=3,
                                    s=0.) for k in range(20)]

    def metric(q_points: np.ndarray, t_points: np.ndarray) -> np.ndarray:
        qq, tt = np.meshgrid(q_points, t_points, indexing="ij")
        flat_q, flat_t = qq.ravel(), tt.ravel()
        dq = np.stack([spline.ev(flat_q, flat_t, dx=1) for spline in splines], axis=1)
        dt = np.stack([spline.ev(flat_q, flat_t, dy=1) for spline in splines], axis=1)
        # The independent Qim coordinate contributes one to g_qq. All twenty
        # optimized real TS coordinates, including Q5=s0(Qim)+t, contribute.
        gqq = 1. + np.einsum("ij,ij->i", dq, dq)
        gtt = np.einsum("ij,ij->i", dt, dt)
        gqt = np.einsum("ij,ij->i", dq, dt)
        result = np.empty((flat_q.size, 2, 2))
        result[:, 0, 0] = gqq
        result[:, 1, 1] = gtt
        result[:, 0, 1] = result[:, 1, 0] = gqt
        return result.reshape(len(q_points), len(t_points), 2, 2)

    return metric
