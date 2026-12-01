"""Independent symmetry checks on VCD and far-off-resonance ROA observables."""

import numpy as np
import pytest

from matrix_trinity.chiroptical import (
    gaussian_anharmonic_roa_surfaces_from_fchk,
    gaussian_harmonic_chiroptical_from_fchk, gaussian_roa_response_tensors,
    roa_scp_backscattering, vcd_rotatory_strength,
)
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import (
    SonicPropertyDerivatives, SonicROAPropertySurfaces, SonicVPT2Input,
    solve_sonic_gvpt2, sonic_gvpt2_spectrum,
)
from matrix_trinity.gvpt2_spectroscopy import acquire_modal_momentum_derivatives_from_values


def test_vcd_rotatory_strength_phase_and_enantiomer():
    electric = np.array([[1.2, -0.3, 0.6], [0.2, 0.7, -0.4]])
    magnetic = 1j * np.array([[0.4, 0.5, -0.2], [0.3, -0.8, 0.1]])
    reference = vcd_rotatory_strength(electric, magnetic)
    np.testing.assert_allclose(
        vcd_rotatory_strength(electric * np.exp(0.3j), magnetic * np.exp(0.3j)),
        reference,
    )
    np.testing.assert_allclose(vcd_rotatory_strength(-electric, magnetic), -reference)


def test_roa_backscatter_rotation_and_enantiomer():
    rng = np.random.default_rng(7717)
    alpha = rng.normal(size=(2, 3, 3))
    alpha = (alpha + alpha.swapaxes(-1, -2)) / 2
    g_prime = rng.normal(size=(2, 3, 3))
    a = rng.normal(size=(2, 3, 3, 3))
    a = (a + a.swapaxes(-1, -2)) / 2
    kwargs = {"incident_frequency_au": 0.085}
    result = roa_scp_backscattering(alpha, g_prime, a, **kwargs)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    rotated = roa_scp_backscattering(
        np.einsum("ia,...ab,jb->...ij", rotation, alpha, rotation),
        np.einsum("ia,...ab,jb->...ij", rotation, g_prime, rotation),
        np.einsum("ia,jb,kc,...abc->...ijk", rotation, rotation, rotation, a),
        **kwargs,
    )
    for name in ("anisotropic_alpha_g", "anisotropic_alpha_a", "raman_activity", "cid"):
        np.testing.assert_allclose(getattr(rotated, name), getattr(result, name), atol=1e-12)
    mirror = roa_scp_backscattering(alpha, -g_prime, -a, **kwargs)
    np.testing.assert_allclose(mirror.raman_activity, result.raman_activity)
    np.testing.assert_allclose(mirror.cid, -result.cid)


def test_roa_requires_consistent_complete_response_tensors():
    with pytest.raises(ValueError, match="ROA tensors"):
        roa_scp_backscattering(np.eye(3), np.eye(3), np.zeros((3, 3, 2)),
                               incident_frequency_au=0.08)
    with pytest.raises(ValueError, match="positive"):
        roa_scp_backscattering(np.eye(3), np.eye(3), np.zeros((3, 3, 3)),
                               incident_frequency_au=0)


def test_roa_dynamic_surfaces_are_carried_through_vpt2_states():
    omega = 1000.0
    field = SonicVPT2Input(
        harmonic_sonic=np.array([[(omega / HESSIAN_EIGENVALUE_TO_CM) ** 2]]),
        cubic_sonic=np.zeros((1, 1, 1)),
        quartic_sonic=np.zeros((1, 1, 1, 1)),
        metric_sonic=np.eye(1), metric_first_sonic=np.zeros((1, 1, 1)),
        metric_second_sonic=np.zeros((1, 1, 1, 1)), pseudopotential_cm=0.0,
    )
    result = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy="none")

    def surface(matrix):
        first = np.asarray(matrix).reshape(-1, 1)
        return SonicPropertyDerivatives(
            first, np.zeros((len(first), 1, 1)), np.zeros((len(first), 1, 1, 1)),
        )

    alpha = np.diag((1.0, 2.0, 3.0))
    g_prime = np.diag((0.1, -0.2, 0.3))
    a = np.zeros((3, 3, 3))
    a[1, 2, 0] = a[1, 0, 2] = 0.5
    response = SonicROAPropertySurfaces(surface(alpha), surface(g_prime),
                                       surface(a), 0.085)
    spectrum = sonic_gvpt2_spectrum(result, roa_response=response, field=field)
    fundamental = result.states.index((1,))
    expected = roa_scp_backscattering(alpha / np.sqrt(2), g_prime / np.sqrt(2),
                                      a / np.sqrt(2), incident_frequency_au=0.085)
    np.testing.assert_allclose(spectrum.roa_scp_backscatter.cid[fundamental], expected.cid)
    mirrored = sonic_gvpt2_spectrum(
        result,
        roa_response=SonicROAPropertySurfaces(surface(alpha), surface(-g_prime),
                                              surface(-a), 0.085),
        field=field,
    )
    np.testing.assert_allclose(mirrored.roa_scp_backscatter.cid[fundamental],
                               -expected.cid)


def test_gaussian_harmonic_vcd_roa_tensor_conventions(monkeypatch, tmp_path):
    """Independent H2O2 mode-1 control from a full-precision Gaussian FCHK."""
    import matrix_gaussian.fchk as fchk

    electric = np.array([0.0, 0.0, 0.45592485923432274])
    axial = np.array([0.0, 0.0, 0.17432372654460154])
    alpha = np.array([
        [2.059541604950811, -0.134841134021709, 0.0],
        [-0.134841134021709, 0.128204597972704, 0.0],
        [0.0, 0.0, -2.276257584072734],
    ])
    optical = np.array([
        [1.5938722363345639, -0.22056450266896485, 0.0],
        [-1.9815183557941944, -0.07029992805256081, 0.0],
        [0.0, 0.0, -1.5215707104782523],
    ])
    dq = np.array([
        [0.0, 0.0, 0.0, 0.0, 1.591316642672646, -2.8315981007251954],
        [0.0, 0.0, 0.0, 0.0, -1.3425840163684717, 1.8678708769550414],
        [-0.5460974319187943, -0.693324815829379, 1.239422240490051,
         -2.609589326608888, 0.0, 0.0],
    ])
    omega = 0.0856454
    g, a = gaussian_roa_response_tensors(optical, dq, incident_frequency_au=omega)
    np.testing.assert_allclose(g, omega * optical)
    np.testing.assert_allclose(a[0], a[0].T)

    def cartesian(values):
        return np.stack((values, np.zeros_like(values), np.zeros_like(values))).ravel()

    blocks = {
        "Number of atoms": 1,
        "Vib-E2": np.array([349.412541, 1.0]),
        "Vib-Modes": np.array([1.0, 0.0, 0.0]),
        "Frequencies for FD properties": np.array([omega]),
        "Dipole Derivatives": cartesian(electric),
        "AAT": cartesian(axial),
        "Derivative Alpha(-w,w)": cartesian(alpha),
        "Derivative FD Optical Rotation Tensor": cartesian(optical),
        "Derivative D-Q polarizability": cartesian(dq),
    }
    monkeypatch.setattr(fchk, "_read_fchk_blocks", lambda _: blocks)
    result = gaussian_harmonic_chiroptical_from_fchk(tmp_path / "synthetic.fchk")
    np.testing.assert_allclose(result.vcd_1e_minus_44_esu2_cm2, [205.5509], atol=1e-3)
    np.testing.assert_allclose(result.raman_ang4_per_amu, [7.8030], atol=1e-3)
    np.testing.assert_allclose(result.beta_g_1e4_ang4_per_amu, [5.1710], atol=1e-3)
    np.testing.assert_allclose(result.beta_a_1e4_ang4_per_amu, [2.1944], atol=1e-3)
    np.testing.assert_allclose(result.roa_scp180_1e4_ang4_per_amu, [566.637], atol=1e-3)
    np.testing.assert_allclose(result.cid_scp180_1e4, [18.154], atol=1e-3)


def test_momentum_property_stencil_keeps_momentum_index_distinct():
    """The mixed derivative belongs to b_0 even when it differentiates q_1."""
    def coefficient(s):
        q0, q1 = s
        return np.array([[2.0 + 3.0*q1 + 5.0*q0*q1, -7.0 + 11.0*q0*q0]])

    full = acquire_modal_momentum_derivatives_from_values(
        coefficient, np.eye(2), component_count=1, step_dimensionless=0.1,
    )
    np.testing.assert_allclose(full.first, [[2.0, -7.0]])
    np.testing.assert_allclose(full.second[0, 0], [0.0, 3.0], atol=1e-12)
    np.testing.assert_allclose(full.third[0, 0, 0, 1], 5.0, atol=1e-12)
    np.testing.assert_allclose(full.third[0, 1, 0, 0], 22.0, atol=1e-12)
    np.testing.assert_allclose(full.third[0, 0, 1, 0], 5.0, atol=1e-12)
    assert full.third[0, 0, 1, 0] != full.third[0, 1, 0, 0]

    reduced = acquire_modal_momentum_derivatives_from_values(
        coefficient, np.eye(2), component_count=1, step_dimensionless=0.1,
        single_mode_only=True,
    )
    assert reduced.third[0, 0, 0, 1] == 0.0
    np.testing.assert_allclose(reduced.third[0, 1, 0, 0], 22.0, atol=1e-12)


def test_gaussian_anharmonic_roa_single_mode_stencil_phase(monkeypatch, tmp_path):
    """Recover a two-mode symmetric response Hessian despite a reversed mode."""
    import matrix_gaussian.fchk as fchk
    from matrix_gf.harmonic import CM_PER_HARTREE

    frequencies = np.array([1000.0, 1200.0])
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    phases = np.array([-1.0, 1.0])
    modes = np.eye(6)[:2].ravel()
    electric = np.zeros((6, 3))
    electric[:2, 0] = 1.0
    numerical_electric = np.zeros((4, 3))
    numerical_electric[:2, 0] = phases
    first = np.array([0.7, -0.2])
    second = np.array([[1.2, 0.4], [0.4, 0.8]])
    third = np.zeros((2, 2, 2))
    third[0, 0, 0] = 0.3
    third[1, 1, 1] = -0.2
    for indices in ((0, 0, 1), (0, 1, 0), (1, 0, 0)):
        third[indices] = 0.5
    for indices in ((0, 1, 1), (1, 0, 1), (1, 1, 0)):
        third[indices] = 0.6

    def records(component_count):
        central = np.zeros((6, component_count))
        numerical = np.zeros((4, 6, component_count))
        for j in range(2):
            central[j, 0] = first[j] * gamma[j]
            for k in range(2):
                numerical[k, j, 0] = phases[k] * second[j, k] * gamma[j] * gamma[k]
                numerical[2 + k, j, 0] = (
                    third[j, k, k] * gamma[j] * gamma[k] ** 2
                )
        return central.ravel(), numerical.ravel()

    alpha, alpha_d2 = records(9)
    optical, optical_d2 = records(9)
    dq, dq_d2 = records(18)
    blocks = {
        "Number of atoms": 2,
        "Vib-Modes": modes,
        "Vib-E2": np.r_[frequencies, [1.0, 1.0]],
        "Dipole Derivatives": electric.ravel(),
        "Dipole Moment num derivs": numerical_electric.ravel(),
        "Frequencies for D2FD properties": np.array([0.085]),
        "Derivative Alpha(-w,w)": alpha,
        "D2 Alpha(-w,w)": alpha_d2,
        "Derivative FD Optical Rotation Tensor": optical,
        "D2 FD Optical Rotation Tensor": optical_d2,
        "Derivative D-Q polarizability": dq,
        "D2 D-Q polarizability": dq_d2,
    }
    monkeypatch.setattr(fchk, "_read_fchk_blocks", lambda _: blocks)
    result = gaussian_anharmonic_roa_surfaces_from_fchk(tmp_path / "synthetic.fchk")
    np.testing.assert_allclose(result.alpha.first[0], first)
    np.testing.assert_allclose(result.alpha.second[0], second)
    np.testing.assert_allclose(result.alpha.third[0], third)
    np.testing.assert_allclose(result.g_prime.first[0], 0.085 * first)
