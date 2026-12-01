"""Fixed-topology exclusions, including variational charge response."""

from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_zaff.charge_response import (
    ChargeResponseSite, GaussianChargeResponseOperator,
    PersistentLocalPairSplitChargeResponse, PersistentSplitChargeResponse,
    SplitChargeChannel, with_reference_channel_biases,
)
from matrix_zaff.electrostatic_exclusions import (
    ExcludedGaussianElectrostaticOperator, GaussianExcludedPairs, exclusions_12_13,
)
from matrix_zaff.nonbonded import PersistentGaussianElectrostaticOperator


def test_topology_keeps_14_and_interfragment_pairs():
    assert exclusions_12_13(5, [(0, 1), (1, 2), (2, 3), (1, 0)]) == (
        (0, 1), (0, 2), (1, 2), (1, 3), (2, 3))
    assert exclusions_12_13(3, [(0, 1), (0, 2)]) == ((0, 1), (0, 2), (1, 2))
    with pytest.raises(ValueError):
        exclusions_12_13(3, [(0, 3)])
    assert len(exclusions_12_13(1000, [(i, i+1) for i in range(999)])) == 1997


@pytest.mark.parametrize("distance", [0., 1e-5, .06, 2., 100.])
def test_sparse_full_gaussian_kernel_derivatives(distance):
    xyz = np.array([[0., 0., 0.], [distance, 0., 0.]])
    q, widths = np.array([-.4, .3]), np.array([.6, .8])
    pairs = ((0, 1),)
    direction = np.array([[.12, -.08, .03], [-.03, .1, -.04]])
    kernel = GaussianExcludedPairs(xyz, widths, pairs)
    h = 1e-5
    plus = GaussianExcludedPairs(xyz + h*direction, widths, pairs)
    minus = GaussianExcludedPairs(xyz - h*direction, widths, pairs)
    energy, gradient = kernel.energy_gradient(q)
    assert energy == pytest.approx(.5 * q @ kernel.matrix_vector(q), abs=1e-15)
    np.testing.assert_allclose(
        np.sum(gradient*direction),
        (plus.energy_gradient(q)[0] - minus.energy_gradient(q)[0])/(2*h), atol=1e-11)
    np.testing.assert_allclose(
        kernel.hessian_vector(q, direction),
        (plus.energy_gradient(q)[1] - minus.energy_gradient(q)[1])/(2*h), atol=1e-10)
    np.testing.assert_allclose(
        kernel.matrix_vector(q, direction),
        (plus.matrix_vector(q) - minus.matrix_vector(q))/(2*h), atol=1e-10)


@pytest.mark.parametrize("backend", ["direct", "fmm"])
def test_baseline_and_response_use_identical_mask(backend):
    if backend == "fmm":
        pytest.importorskip("fmm3dpy")
    xyz = np.array([[0., 0., 0.], [1.6, .2, 0.], [2., 1.7, .3], [4., 1.1, -.1], [20., 3., 2.]])
    q = np.array([-.4, .2, .1, .15, -.05])
    baseline = PersistentGaussianElectrostaticOperator(q, (8, 1, 6, 1, 1), backend=backend)
    pairs = exclusions_12_13(5, [(0, 1), (1, 2), (2, 3)])
    masked = ExcludedGaussianElectrostaticOperator(baseline, pairs)
    kept = tuple(p for p in combinations(range(5), 2) if p not in pairs)
    expected = GaussianExcludedPairs(xyz, baseline.widths_bohr, kept)
    energy, gradient = expected.energy_gradient(q)
    value = masked.evaluate(xyz)
    assert value.energy_hartree == pytest.approx(energy, abs=2e-10)
    assert masked.energy(xyz) == pytest.approx(energy, abs=2e-10)
    np.testing.assert_allclose(value.gradient_hartree_per_bohr, gradient.ravel(), atol=2e-10)
    direction = np.random.default_rng(3).normal(size=xyz.shape)*.1
    np.testing.assert_allclose(masked.hessian_vector_product(xyz, direction),
                               expected.hessian_vector(q, direction).ravel(), atol=2e-9)
    sites = tuple(ChargeResponseSite(q[i], baseline.widths_bohr[i], ((i, 1.),)) for i in range(5))
    operator = GaussianChargeResponseOperator.compile(xyz, sites, backend=backend, excluded_pairs=pairs)
    np.testing.assert_allclose(operator.matrix_vector(q),
                               expected.matrix_vector(q) + operator.diagonal*q, atol=2e-10)
    np.testing.assert_allclose(operator.directional_matrix_vector(q, direction),
                               expected.matrix_vector(q, direction), atol=2e-9)
    assert operator.channel_curvature(0, 1, 1.) == pytest.approx(sum(operator.diagonal[:2]))


@pytest.mark.parametrize("backend", ["direct", "fmm"])
@pytest.mark.parametrize("kind", ["local", "explicit_flow", "explicit_site"])
def test_relaxed_response_energy_gradient_hvp_with_exclusions(kind, backend, monkeypatch):
    if backend == "fmm":
        pytest.importorskip("fmm3dpy")
    xyz = np.array([[0., 0., 0.], [1.6, .2, 0.], [2., 1.7, .3], [4., 1.1, -.1], [6., 3., 2.]])
    q = np.array([-.4, .2, .1, .15, -.05])
    sites = tuple(ChargeResponseSite(q[i], .7, ((i, 1.),)) for i in range(5))
    pairs = exclusions_12_13(5, [(0, 1), (1, 2), (2, 3)])
    if kind == "local":
        runtime = PersistentLocalPairSplitChargeResponse(
            sites, np.full(5, .8), np.full(5, 1.5), xyz.copy(),
            backend=backend, tolerance=1e-13, excluded_pairs=pairs)
    else:
        monkeypatch.setenv("MATRIX_QEQ_SOLVER", kind.split("_")[1])
        channels = with_reference_channel_biases(
            xyz, sites, tuple(SplitChargeChannel(a, b, .8, 8.) for a, b in combinations(range(5), 2)),
            excluded_pairs=pairs)
        runtime = PersistentSplitChargeResponse(sites, channels, backend=backend, tolerance=1e-13,
                                                 excluded_pairs=pairs)
    np.testing.assert_allclose(runtime.solve(xyz).site_charges, q, atol=2e-12)
    rng = np.random.default_rng(9)
    point = xyz + rng.normal(size=xyz.shape)*.15
    direction = rng.normal(size=xyz.shape)*.1
    value = runtime.solve(point)
    assert np.max(np.abs(value.site_charges-q)) > 1e-5  # Exercise genuine relaxation.
    assert sum(value.site_charges) == pytest.approx(sum(q), abs=2e-12)
    h = 2e-5
    numerical = np.zeros_like(point)
    for index in np.ndindex(point.shape):
        delta = np.zeros_like(point)
        delta[index] = h
        numerical[index] = (runtime.solve(point+delta, compute_gradient=False).energy_correction_hartree
                            - runtime.solve(point-delta, compute_gradient=False).energy_correction_hartree)/(2*h)
    np.testing.assert_allclose(value.gradient_correction_hartree_per_bohr, numerical.ravel(), atol=2e-9)
    np.testing.assert_allclose(
        runtime.hessian_vector_product(point, direction),
        (runtime.solve(point+h*direction).gradient_correction_hartree_per_bohr
         - runtime.solve(point-h*direction).gradient_correction_hartree_per_bohr)/(2*h), atol=2e-8)


def test_water_seed_mask_preserves_other_terms_and_cartesian_derivatives():
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
    from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM as B

    path = Path(__file__).resolve().parents[1] / "benchmarks/zaff/adaptive_water_20260911/input.json"
    payload = json.loads(path.read_text())
    full = ZaffSeedDynamicsRuntime(payload["zaff"])
    masked = ZaffSeedDynamicsRuntime(payload["zaff"], exclude_electrostatics_12_13=True)
    point = np.array(payload["starts"][2]["xyz_angstrom"])
    value = masked.evaluate(point)
    xyz = point / B
    old = full.evaluate(point)
    old_electro = full.electrostatics.evaluate(xyz)
    old_response = full.charge_response.solve(xyz)
    new_response = masked.charge_response.solve(xyz)
    assert value.energy_hartree == pytest.approx(
        old.energy_hartree - old_electro.energy_hartree
        - old_response.energy_correction_hartree + new_response.energy_correction_hartree,
        abs=2e-14)
    np.testing.assert_allclose(
        value.gradient_hartree_per_bohr,
        old.gradient_hartree_per_bohr - old_electro.gradient_hartree_per_bohr
        - old_response.gradient_correction_hartree_per_bohr
        + new_response.gradient_correction_hartree_per_bohr, atol=2e-14)
    direction = np.random.default_rng(14).normal(size=point.shape)*.1
    h = 2e-5
    plus, minus = masked.evaluate(point+h*B*direction), masked.evaluate(point-h*B*direction)
    np.testing.assert_allclose(
        value.gradient_hartree_per_bohr @ direction.ravel(),
        (plus.energy_hartree-minus.energy_hartree)/(2*h), atol=1e-9)
    np.testing.assert_allclose(
        masked.hessian_vector_product(point, direction),
        (plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*h), atol=1e-8)
    assert masked.electrostatic_excluded_pairs == ((0, 1), (0, 2), (1, 2))


def test_complete_water_exclusions_leave_no_inter_site_electrostatics():
    xyz = np.array([[0., 0., 0.], [1.7, .2, 0.], [-.3, 1.7, 0.]])
    q = np.array([-.6, .3, .3])
    baseline = PersistentGaussianElectrostaticOperator(q, (8, 1, 1), backend="direct")
    pairs = exclusions_12_13(3, [(0, 1), (0, 2)])
    masked = ExcludedGaussianElectrostaticOperator(baseline, pairs)
    assert abs(masked.energy(xyz)) < 1e-14
    np.testing.assert_allclose(masked.evaluate(xyz).gradient_hartree_per_bohr, 0., atol=1e-14)
    sites = tuple(ChargeResponseSite(q[i], baseline.widths_bohr[i], ((i, 1.),)) for i in range(3))
    runtime = PersistentLocalPairSplitChargeResponse(
        sites, np.full(3, .8), np.full(3, 1.5), xyz.copy(),
        backend="direct", tolerance=1e-13, excluded_pairs=pairs)
    moved = xyz * 1.1
    # Self hardness remains. Reference biases are rebuilt with the masked J.
    # Geometry-dependent SQE switches can still induce response away from x_ref.
    result = runtime.solve(moved)
    assert np.all(np.isfinite(result.site_charges))
    np.testing.assert_allclose(runtime.solve(xyz).site_charges, q, atol=2e-12)
