import json

import numpy as np
import pytest

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_trinity.anharmonic_sers import SURFACE_SCHEMA, _property_surface, trinity_raman_transitions
from matrix_trinity.raman_derivatives import raman_third_central_slices
from matrix_trinity.sers import run_sers_protocol


def test_external_polarizabilities_recover_complex_oscillator_moments(tmp_path):
    p1, p2, p3 = 1.2 + .7j, .4 - .15j, -.05 + .1j
    step = .125
    samples = []
    for offset in range(-2, 3):
        q = step * offset
        a = p1*q + p2*q*q/2 + p3*q**3/6
        matrix = np.zeros((3, 3, 2))
        matrix[0, 0] = a.real, a.imag
        samples.append({"offset": [offset], "tensor_au": matrix.tolist()})
    surface = tmp_path / "response.json"
    surface.write_text(json.dumps({
        "schema": SURFACE_SCHEMA,
        "laser_nm": 532, "damping_hartree": .004, "frequencies_cm": [1000],
        "cubic_cm": [[[0.]]], "quartic_cm": [[[[0.]]]],
        "polarizability": {"step_dimensionless": step, "samples": samples},
    }))
    modes, energies, tensors, damping, _, _ = trinity_raman_transitions(surface, 532)
    assert modes == [1, 2] and damping == .004
    np.testing.assert_allclose(energies, [1000, 2000])
    expected = BOHR_TO_ANGSTROM**3 * np.array([p1 + p3/4, p2/2]) / np.sqrt(2)
    np.testing.assert_allclose(tensors[:, 0, 0], expected, atol=1e-14)
    pair = [[1., 0.], [0., 0.], [0., 0.]]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({
        "schema": "matrix.trinity.sers_request.v1",
        "laser_nm": 532, "temperature_k": 0, "trinity_surface": surface.name,
        "grid_cm": {"start": 900, "stop": 2100, "step": 5, "fwhm": 10},
        "fields": {"excitation": pair, "reciprocal": [pair, pair]},
    }))
    result = run_sers_protocol(request)
    np.testing.assert_allclose(result["intensity_complex"], abs(expected)**2 * (1 - 532*energies/1e7)**4)


def test_raman_value_stencil_reports_cancellation_without_changing_derivatives():
    # A purely linear polarizability has a vanishing third difference.
    samples = []
    step = .125
    for offset in range(-2, 3):
        value = np.zeros((3, 3, 2))
        value[0, 0] = 8.0 + offset * step, .25 * offset * step
        samples.append({"offset": [offset], "tensor_au": value.tolist()})
    with pytest.warns(RuntimeWarning, match=r"mode directions: 1.*fraction 0"):
        result = _property_surface({"step_dimensionless": step, "samples": samples}, np.array([0]))
    np.testing.assert_array_equal(result.third, 0.0)
    assert result.first[0, 0] == 1.0


def test_raman_jacobian_stencil_scores_the_complex_weighted_samples():
    center = np.array([[10.0 + 1j]])
    step = .125
    signal = np.array([[2e-6j]])
    plus = center + signal
    minus = center - signal / 2
    slices, monitor = raman_third_central_slices(
        center, plus[..., None], minus[..., None], step,
    )
    numerator = plus + minus - 2 * center
    scale = abs(plus[0, 0]) + abs(minus[0, 0]) + 2 * abs(center[0, 0])
    np.testing.assert_array_equal(slices[..., 0], numerator / step**2)
    assert monitor.signal_fractions[(1, 1, 1)] == pytest.approx(abs(numerator[0, 0]) / scale)
    with pytest.warns(RuntimeWarning, match=r"mode directions: 1"):
        monitor.warn()
