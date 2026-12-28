"""Full-metric ESALC rotation--vibration and distortion contractions."""

import numpy as np
import pytest

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicAcquiredField, SonicVPT2Input
from matrix_trinity.sonic_rovibrational import (
    _ROTATIONAL_METRIC_CM, acquire_sonic_rovibrational_constants,
    rovibrational_constants_from_modal_derivatives,
)


def test_delta_b_and_quartic_distortion_match_closed_metric_contractions() -> None:
    w = np.array((1000.0, 1500.0))
    f3 = np.zeros((2, 2, 2))
    gv1 = np.zeros_like(f3)
    g0 = np.diag((*w, 12.0, 8.0, 4.0))
    g1 = np.zeros((5, 5, 2))
    g2 = np.zeros_like(g1)
    g1[2, 2, :] = (2.0, -1.0)
    g2[2, 2, :] = (4.0, 6.0)
    g1[0, 2, 1] = g1[2, 0, 1] = 3.0
    g1[1, 2, 0] = g1[2, 1, 0] = -3.0
    f3[1, 0, 0] = 30.0
    gv1[0, 0, 1] = 5.0
    result = rovibrational_constants_from_modal_derivatives(
        w, f3, gv1, g0, g1, g2,
    )
    rho = 35.0
    metric = (4.0 + 6.0) / 8
    potential = -(rho * -1.0 / 1500.0) / 8
    # The equal-and-opposite vibrot derivatives cancel in Eq. 50.
    assert result.delta_b_cm[0] == pytest.approx(metric + potential)
    assert result.ground_b_cm == pytest.approx(result.equilibrium_b_cm
                                                + result.delta_b_cm)
    assert result.alpha_cm.sum(axis=0) == pytest.approx(-2 * result.delta_b_cm)
    assert result.tau_cm[0, 0, 0, 0] == pytest.approx(
        -0.5 * (2.0**2 / 1000.0 + 1.0 / 1500.0),
    )
    assert result.tau_cm[0, 0, 0, 1] == pytest.approx(0.0)
    assert result.tau_prime_cm[0, 0] == pytest.approx(3 * result.tau_cm[0, 0, 0, 0])
    assert result.tau_prime_cm[0, 1] == pytest.approx(result.tau_cm[0, 0, 1, 1])


def test_acquisition_reuses_field_and_geometry_only_metric_points() -> None:
    w = np.array((900.0, 1300.0, 1700.0))
    n = len(w)
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((w / HESSIAN_EIGENVALUE_TO_CM)**2),
        cubic_sonic=np.zeros((n,) * 3), quartic_sonic=np.zeros((n,) * 4),
        metric_sonic=np.eye(n), metric_first_sonic=np.zeros((n,) * 3),
        metric_second_sonic=np.zeros((n,) * 4), pseudopotential_cm=0.0,
    )
    acquired = SonicAcquiredField(
        field, {"sonic_displacements_per_dimensionless_mode": np.eye(n).tolist()},
    )
    g0 = np.diag((*w, 14.0, 9.0, 5.0))
    g1 = np.zeros((n + 3, n + 3, n))
    g2 = np.zeros_like(g1)
    g1[n, n, 0] = 1.2
    g2[n, n, 0] = 2.5
    scale = np.r_[np.full(n, np.sqrt(HESSIAN_EIGENVALUE_TO_CM**2
                                  / CM_PER_HARTREE)),
                  np.full(3, np.sqrt(_ROTATIONAL_METRIC_CM))]
    calls = []

    def metric(at_s):
        calls.append(np.asarray(at_s).copy())
        q = np.asarray(at_s)
        modal = g0 + np.einsum("ijk,k->ij", g1, q)
        modal += np.einsum("ijk,k,k->ij", g2, q, q) / 2
        return modal / scale[:, None] / scale[None, :]

    result = acquire_sonic_rovibrational_constants(
        acquired, geometry_at_s=lambda s: np.zeros((3, 3)),
        masses_amu=np.ones(3), metric_at_s=metric,
    )
    assert len(calls) == 1 + 2 * n
    assert result.equilibrium_b_cm == pytest.approx((7.0, 4.5, 2.5))
    assert result.delta_b_cm[0] == pytest.approx(2.5 / 8, abs=1e-8)
    assert result.tau_cm[0, 0, 0, 0] == pytest.approx(
        -1.2**2 / (2 * w[0]), abs=1e-9,
    )


def test_linear_molecule_retains_both_transverse_rotational_axes() -> None:
    w = np.array((2300.0,))
    g0 = np.diag((2300.0, 5.0, 5.0))
    g1 = np.zeros((3, 3, 1))
    g2 = np.zeros_like(g1)
    g1[1, 1, 0] = g1[2, 2, 0] = 0.5
    g2[1, 1, 0] = g2[2, 2, 0] = 0.8
    result = rovibrational_constants_from_modal_derivatives(
        w, np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), g0, g1, g2,
    )
    assert result.equilibrium_b_cm == pytest.approx((2.5, 2.5))
    assert result.delta_b_cm == pytest.approx((0.1, 0.1))
    assert result.tau_cm.shape == (2, 2, 2, 2)


def test_quartic_passive_partition_is_additive_and_frame_covariant():
    from matrix_trinity.sonic_rovibrational import quartic_rotational_tensor_from_modal_metric
    rng=np.random.default_rng(71);w=np.array([100.,300.]);g=np.zeros((5,5,2));x=rng.normal(size=(3,3,2));g[2:,2:]=x+x.swapaxes(0,1)
    total=quartic_rotational_tensor_from_modal_metric(w,g)
    parts=sum(quartic_rotational_tensor_from_modal_metric(w,g,retained_modes=[i]) for i in range(2))
    np.testing.assert_allclose(total,parts,atol=1e-15)
    R=np.linalg.qr(rng.normal(size=(3,3)))[0];rot=g.copy();rot[2:,2:]=np.einsum('ia,ijk,jb->abk',R,g[2:,2:],R)
    expected=np.einsum('ia,jb,kc,ld,ijkl->abcd',R,R,R,R,total)
    np.testing.assert_allclose(quartic_rotational_tensor_from_modal_metric(w,rot),expected,atol=1e-14)
