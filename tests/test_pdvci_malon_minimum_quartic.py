"""Symmetry and scan accounting for the one-well malonaldehyde diagnostic."""

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/pdvci/molecular/malonaldehyde"))

from minimum_quartic_dvr import PublishedPES, sampled_potential  # noqa: E402
from fit_esalci_polynomial import powers_for_degree  # noqa: E402
from hybrid_lam_sam import HybridChart  # noqa: E402
from paired_hybrid_field import joined_field  # noqa: E402
from hybrid_nonadiabatic_channels import (  # noqa: E402
    adjacent_overlap, harmonic_functions,
)
from symmetric_qim_dvr import HARTREE_TO_CM  # noqa: E402


def test_one_well_scan_is_exact_and_reflected_without_a_second_fit():
    field = (np.array([[2.0, 0.1], [0.1, 3.0]]) / HARTREE_TO_CM,
             np.zeros((2, 2, 2)), np.zeros((2, 2, 2, 2)))
    records = [
        {"q": float(q), "energy_hartree": float(e / HARTREE_TO_CM),
         "bath_coordinates": [0, 0, 0, float(u)]}
        for q, e, u in ((0, 4, 0), (0.5, 0, 0.3), (1.0, 5, 0.8))
    ]
    for record in records:
        q = record["q"]
        u = record["bath_coordinates"][3]
        positive = sampled_potential(field, q, u, 0.5, 0.3, records)
        negative = sampled_potential(field, -q, u, 0.5, 0.3, records)
        np.testing.assert_allclose(positive, record["energy_hartree"] * HARTREE_TO_CM,
                                   atol=1e-12)
        np.testing.assert_allclose(positive, negative, atol=1e-12)


def test_published_pes_requests_energy_separately_from_derivatives(monkeypatch):
    import ctypes

    calls = []

    class FakeFunction:
        argtypes = None

        def __call__(self, xyz, option, energy, gradient, packed):
            calls.append(option)
            if option == 0:
                ctypes.cast(energy, ctypes.POINTER(ctypes.c_double))[0] = 1.25
            elif option == 1:
                gradient[:] = np.arange(27)
            elif option == 2:
                packed[:] = np.arange(378)

    class FakeLibrary:
        pes_eval_c = FakeFunction()

    monkeypatch.setattr(ctypes, "CDLL", lambda _: FakeLibrary())
    energy, gradient, hessian = PublishedPES(Path("fake.dylib")).evaluate(
        np.zeros((9, 3)), hessian=True, with_gradient=True)
    assert calls == [0, 1, 2]
    assert energy == 1.25
    assert gradient.shape == (27,)
    assert hessian.shape == (27, 27)


def test_valley_fit_can_refine_mixed_quartics_without_pure_quartics():
    powers = powers_for_degree(6, active_transverse=(1, 2, 3))
    quartics = powers[np.sum(powers, axis=1) == 4]
    for indices in ((0, 0, 0, 1), (0, 1, 1, 1),
                    (0, 1, 1, 2), (0, 1, 2, 3)):
        expected = np.bincount(indices, minlength=15)
        assert np.any(np.all(quartics == expected, axis=1))
    assert np.all(quartics[:, 0] > 0)
    assert np.all(np.sum(quartics[:, 1:], axis=1) > 0)
    inactive = np.bincount((0, 1, 2, 4), minlength=15)
    assert not np.any(np.all(quartics == inactive, axis=1))


def test_primitive_transfer_coordinate_is_odd_and_has_analytic_b_row():
    geometry = np.zeros((9, 3))
    geometry[6] = [0.2, 0.1, 0.0]
    geometry[7] = [1.1, -0.2, 0.0]
    geometry[8] = [-0.8, 0.4, 0.0]
    exchanged = geometry.copy()
    exchanged[[7, 8]] = exchanged[[8, 7]]
    assert HybridChart.transfer_value(exchanged) == -HybridChart.transfer_value(geometry)
    analytic = HybridChart.transfer_b(geometry)
    for column in (18, 19, 21, 22, 24, 25):
        displaced = geometry.copy().reshape(-1)
        displaced[column] += 1e-6
        numeric = (HybridChart.transfer_value(displaced.reshape(9, 3))
                   - HybridChart.transfer_value(geometry)) / 1e-6
        np.testing.assert_allclose(analytic[column], numeric, atol=1e-6)


def test_connected_wells_preserve_parity_and_smooth_derivatives():
    origin = np.zeros(15)
    origin[0] = 0.7
    origin[1] = 0.2
    parity = np.ones(15)
    parity[:2] = -1
    f2 = np.eye(15)
    f2[0, 1] = f2[1, 0] = 0.3
    local = (f2, np.zeros((15, 15, 15)), np.zeros((15,) * 4))
    powers = np.zeros((0, 15), dtype=int)
    coefficients = np.zeros(0)
    scales = np.ones(15)

    def field(y):
        return joined_field(y, origin, parity, local, np.zeros(15),
                            powers, coefficients, scales)

    for transfer in (-0.7, -0.05, -0.02, 0, 0.02, 0.05, 0.7):
        y = np.zeros(15)
        y[0], y[1], y[2] = transfer, 0.03, 0.04
        energy, gradient, hessian = field(y)
        reflected = field(parity * y)
        np.testing.assert_allclose(energy, reflected[0], atol=1e-12)
        np.testing.assert_allclose(gradient, parity * reflected[1], atol=1e-12)
        np.testing.assert_allclose(hessian,
                                   parity[:, None] * reflected[2] * parity[None, :],
                                   atol=1e-11)
        if abs(abs(transfer) - 0.05) < 1e-12:
            continue
        step = 1e-7
        forward = y.copy(); forward[0] += step
        backward = y.copy(); backward[0] -= step
        numeric = (field(forward)[1] - field(backward)[1]) / (2 * step)
        np.testing.assert_allclose(hessian[:, 0], numeric, atol=1e-4)


def test_harmonic_channel_overlap_has_exact_normalization_and_displacement():
    metric = np.eye(14)
    force = np.eye(14) * 100.0
    first = harmonic_functions(np.zeros(14), metric, force)
    np.testing.assert_allclose(adjacent_overlap(first, first), np.eye(15), atol=1e-12)
    displaced = np.zeros(14)
    displaced[0] = 0.2
    second = harmonic_functions(displaced, metric, force)
    alpha = first[1][0, 0]
    np.testing.assert_allclose(adjacent_overlap(first, second)[0, 0],
                               np.exp(-alpha * displaced[0]**2 / 4), atol=1e-12)
