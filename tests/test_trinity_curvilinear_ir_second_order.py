"""Independent oscillator-matrix checks for curvilinear IR contractions."""

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import (
    SonicMomentumPropertyDerivatives, SonicPropertyDerivatives, SonicROAPropertySurfaces,
    SonicVPT2Input, solve_sonic_gvpt2,
    solve_sonic_vpt2, sonic_diagonal_property_expectation, sonic_gvpt2_spectrum,
    sonic_gvpt2_spectra, sonic_gvpt2_spectrum_parallel, sonic_vpt2_x_matrix,
    resolve_sonic_property_workers,
)
from matrix_trinity.gvpt2_spectroscopy import (
    IR_TRANSITION_FACTOR, _curvilinear_basis_moments_by_order,
    _direct_polyad_exclusions, _explicit_coordinate_first_order_moment,
    _explicit_coordinate_expectation_first_order, _explicit_momentum_first_order_moment,
    _next_nonzero_coordinate_expectation_qff,
    _rectilinear_dvpt2_fundamental_mechanical, project_sonic_property_derivatives,
)
from matrix_trinity.curvilinear_vpt2 import _apply, _cubic_couplings
from matrix_trinity.torsional_dvr import compare_periodic_property_perturbation_dvr
from tests.trinity_diagonal_property_reference import (
    _reference_next_nonzero_coordinate_expectation_qff,
)


def test_polyad_exclusion_uses_direct_matrix_edges_only():
    states = ((0,), (1,), (2,))
    result = SimpleNamespace(
        states=states,
        blocks=({
            "indices": (0, 1, 2),
            "hamiltonian_cm": np.array([
                [100.0, 2.0, 0.0],
                [2.0, 101.0, 3.0],
                [0.0, 3.0, 102.0],
            ]),
        },),
    )
    exclusions = _direct_polyad_exclusions(result)
    assert exclusions[(0,)] == frozenset(((0,), (1,)))
    assert exclusions[(1,)] == frozenset(states)
    assert exclusions[(2,)] == frozenset(((1,), (2,)))


def test_point_group_projection_enforces_property_covariance_through_d3():
    rng = np.random.default_rng(718)
    property_action = np.diag((-1.0, -1.0, 1.0))
    rotation = np.array(((np.cos(0.2), -np.sin(0.2)),
                         (np.sin(0.2), np.cos(0.2))))
    mode_action = rotation @ np.diag((1.0, -1.0)) @ rotation.T
    raw = SonicPropertyDerivatives(
        rng.normal(size=(3, 2)), rng.normal(size=(3, 2, 2)),
        rng.normal(size=(3, 2, 2, 2)),
    )
    projected = project_sonic_property_derivatives(raw, mode_action, property_action)
    repeated = project_sonic_property_derivatives(projected, mode_action, property_action)
    for rank, name in enumerate(("first", "second", "third"), 1):
        tensor = getattr(projected, name)
        transformed = np.einsum("ab,b...->a...", property_action, tensor)
        for axis in range(rank):
            transformed = np.moveaxis(np.tensordot(
                transformed, mode_action, axes=([axis + 1], [0])), -1, axis + 1)
        np.testing.assert_allclose(transformed, tensor, atol=1e-14)
        np.testing.assert_allclose(getattr(repeated, name), tensor, atol=1e-14)


def test_point_group_projection_rejects_noninvolutive_action():
    with pytest.raises(ValueError, match="mode symmetry action"):
        project_sonic_property_derivatives(
            _dipole(), np.array([[0.5]]), np.diag((-1.0, -1.0, 1.0)))


def _one_mode_field(*, omega=1000.0, f3=120.0, f4=35.0, g1=18.0, g2=12.0):
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    return SonicVPT2Input(
        harmonic_sonic=np.array([[(omega / HESSIAN_EIGENVALUE_TO_CM) ** 2]]),
        cubic_sonic=np.array([[[f3 * gamma**3 / CM_PER_HARTREE]]]),
        quartic_sonic=np.array([[[[f4 * gamma**4 / CM_PER_HARTREE]]]]),
        metric_sonic=np.eye(1),
        metric_first_sonic=np.array([[[g1 / (metric_scale * gamma)]]]),
        metric_second_sonic=np.array([[[[g2 / metric_scale]]]]),
        pseudopotential_cm=0.0,
    )


def _dipole(first=0.8, second=0.4, third=0.12):
    return SonicPropertyDerivatives(
        first=np.array([[first], [0.0], [0.0]]),
        second=np.array([[[second]], [[0.0]], [[0.0]]]),
        third=np.array([[[[third]]], [[[0.0]]], [[[0.0]]]]),
    )


def test_multi_initial_spectra_reuse_matches_serial_and_parallel_paths():
    field = _one_mode_field()
    dipole = _dipole()
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    initials = ((0,), (1,))
    cache = {}
    sonic_gvpt2_spectrum(result, dipole=dipole, field=field, _reduced_cache=cache)
    serial = sonic_gvpt2_spectra(
        result, initial_states=initials, dipole=dipole, field=field,
        workers=1, _reduced_cache=cache,
    )
    parallel = sonic_gvpt2_spectra(
        result, initial_states=initials, dipole=dipole, field=field,
        workers=2, _reduced_cache=cache,
    )
    for expected, observed in zip(serial, parallel, strict=True):
        assert expected.initial_state == observed.initial_state
        np.testing.assert_allclose(
            observed.transition_energies_cm, expected.transition_energies_cm,
        )
        np.testing.assert_allclose(observed.dipole_moments_au, expected.dipole_moments_au)
        np.testing.assert_allclose(
            observed.ir_intensities_km_mol, expected.ir_intensities_km_mol,
        )

    ground_parallel = sonic_gvpt2_spectrum_parallel(
        result, dipole=dipole, field=field, workers=2, _reduced_cache=cache,
    )
    np.testing.assert_array_equal(
        ground_parallel.transition_energies_cm, serial[0].transition_energies_cm,
    )
    np.testing.assert_array_equal(
        ground_parallel.dipole_moments_au, serial[0].dipole_moments_au,
    )
    np.testing.assert_array_equal(
        ground_parallel.ir_intensities_km_mol, serial[0].ir_intensities_km_mol,
    )


def test_property_worker_policy_is_automatic_bounded_and_overridable(monkeypatch):
    monkeypatch.setattr(
        "matrix_trinity.gvpt2_spectroscopy.os.cpu_count", lambda: 12,
    )
    assert resolve_sonic_property_workers(3, 10, available_memory_gb=32.0) == 1
    assert resolve_sonic_property_workers(48, 100, available_memory_gb=32.0) == 6
    assert resolve_sonic_property_workers(
        48, 100, requested=4, available_memory_gb=1.0,
    ) == 1
    assert resolve_sonic_property_workers(
        3, 10, requested=2, available_memory_gb=32.0,
    ) == 2


def test_final_state_parallel_merge_preserves_all_property_channels():
    field = _one_mode_field()
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")

    def surface(components):
        scale = np.arange(1, components + 1, dtype=float)[:, None]
        return SonicPropertyDerivatives(
            0.01 * scale,
            (0.002 * scale)[:, :, None],
            (0.0003 * scale)[:, :, None, None],
        )

    dipole = surface(3)
    polarizability = surface(6)
    magnetic = SonicMomentumPropertyDerivatives(
        surface(3).first, surface(3).second, surface(3).third,
    )
    roa = SonicROAPropertySurfaces(surface(9), surface(9), surface(27), 0.08)
    options = dict(
        dipole=dipole, polarizability=polarizability,
        magnetic_dipole=magnetic, roa_response=roa, field=field,
    )
    serial = sonic_gvpt2_spectrum(result, **options)
    parallel = sonic_gvpt2_spectrum_parallel(result, workers=2, **options)
    for name in (
        "transition_energies_cm", "dipole_moments_au", "ir_intensities_km_mol",
        "polarizability_tensors_au", "raman_strength_ang6",
        "dipole_moment_orders_au", "ir_intensity_orders_km_mol",
        "magnetic_moments_au", "vcd_rotatory_strength_au",
        "magnetic_moment_orders_au", "vcd_rotatory_strength_orders_au",
    ):
        np.testing.assert_array_equal(getattr(parallel, name), getattr(serial, name))
    for name in vars(serial.roa_scp_backscatter):
        np.testing.assert_array_equal(
            getattr(parallel.roa_scp_backscatter, name),
            getattr(serial.roa_scp_backscatter, name),
        )


def test_collected_curvilinear_two_quantum_and_hot_formulas_match_full_contraction():
    rng = np.random.default_rng(731)
    omega = np.array((920.0, 1470.0, 2050.0))
    f3 = rng.normal(size=(3, 3, 3)) * 40
    f3 = sum(np.transpose(f3, axes) for axes in __import__("itertools").permutations(range(3))) / 6
    g1 = rng.normal(size=(3, 3, 3)) * 8
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    first = rng.normal(size=(2, 3))
    second = rng.normal(size=(2, 3, 3))
    second = (second + second.swapaxes(1, 2)) / 2

    def q1(left, right):
        return sum(first[:, mode] * _apply(right, (("q", mode),)).get(left, 0)
                   for mode in range(3))

    def q2(left, right):
        return sum(second[:, i, j] * _apply(right, (("q", i), ("q", j))).get(left, 0) / 2
                   for i in range(3) for j in range(3))

    def energy(state):
        return float(np.dot(omega, state))

    for initial, final in (((0, 0, 0), (2, 0, 0)),
                           ((0, 0, 0), (1, 1, 0)),
                           ((1, 0, 0), (3, 0, 0)),
                           ((1, 0, 2), (3, 0, 2)),
                           ((1, 0, 2), (2, 1, 2))):
        direct = q2(final, initial).astype(complex)
        for state, coupling in _cubic_couplings(final, f3, g1, 0).items():
            if state != final:
                direct += np.conjugate(coupling) * q1(state, initial) / (
                    energy(final) - energy(state))
        for state, coupling in _cubic_couplings(initial, f3, g1, 0).items():
            if state != initial:
                direct += q1(final, state) * coupling / (energy(initial) - energy(state))
        collected = _explicit_coordinate_first_order_moment(
            omega, f3, g1, first, second, initial, final,
            frozenset((final,)), 1e-6,
        )
        np.testing.assert_allclose(collected, direct, atol=2e-15)
        if final == (1, 1, 0):
            partner = (0, 0, 1)
            omitted = (_cubic_couplings(final, f3, g1, 0)[partner]
                       * q1(partner, initial) / (energy(final) - energy(partner)))
            deperturbed = _explicit_coordinate_first_order_moment(
                omega, f3, g1, first, second, initial, final,
                frozenset((final, partner)), 1e-6,
            )
            np.testing.assert_allclose(deperturbed, direct - omitted, atol=2e-15)


def test_collected_magnetic_two_quantum_and_hot_formulas_match_full_contraction():
    rng = np.random.default_rng(733)
    omega = np.array((920.0, 1470.0, 2050.0))
    f3 = rng.normal(size=(3, 3, 3)) * 40
    f3 = sum(np.transpose(f3, axes) for axes in __import__("itertools").permutations(range(3))) / 6
    g1 = rng.normal(size=(3, 3, 3)) * 8
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    first = rng.normal(size=(2, 3))
    second = rng.normal(size=(2, 3, 3))

    def p1(left, right):
        return sum(first[:, mode] * _apply(right, (("p", mode),)).get(left, 0)
                   for mode in range(3))

    def p2(left, right):
        return sum(second[:, i, j] * (
            _apply(right, (("p", i), ("q", j))).get(left, 0)
            + _apply(right, (("q", j), ("p", i))).get(left, 0)) / 2
            for i in range(3) for j in range(3))

    def energy(state):
        return float(np.dot(omega, state))

    for initial, final in (((0, 0, 0), (2, 0, 0)),
                           ((0, 0, 0), (1, 1, 0)),
                           ((1, 0, 0), (3, 0, 0)),
                           ((1, 0, 2), (3, 0, 2)),
                           ((1, 0, 2), (2, 1, 2))):
        direct = p2(final, initial).astype(complex)
        for state, coupling in _cubic_couplings(final, f3, g1, 0).items():
            if state != final:
                direct += np.conjugate(coupling) * p1(state, initial) / (
                    energy(final) - energy(state))
        for state, coupling in _cubic_couplings(initial, f3, g1, 0).items():
            if state != initial:
                direct += p1(final, state) * coupling / (energy(initial) - energy(state))
        collected = _explicit_momentum_first_order_moment(
            omega, f3, g1, first, second, initial, final,
            frozenset((final,)), 1e-6,
        )
        np.testing.assert_allclose(collected, direct, atol=2e-15)


def test_collected_property_expectation_matches_full_oscillator_contraction():
    rng = np.random.default_rng(739)
    omega = np.array((920.0, 1470.0, 2050.0))
    f3 = rng.normal(size=(3, 3, 3)) * 40
    f3 = sum(np.transpose(f3, axes) for axes in __import__("itertools").permutations(range(3))) / 6
    g1 = rng.normal(size=(3, 3, 3)) * 8
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    first = rng.normal(size=(2, 3))
    second = rng.normal(size=(2, 3, 3))
    second = (second + second.swapaxes(1, 2)) / 2
    equilibrium = rng.normal(size=2)

    for state in ((0, 0, 0), (1, 0, 2), (2, 1, 1)):
        reference = equilibrium.astype(complex).copy()
        reference += sum(second[:, i, j] * _apply(
            state, (("q", i), ("q", j))).get(state, 0) / 2
            for i in range(3) for j in range(3))
        for virtual, coupling in _cubic_couplings(state, f3, g1, 0).items():
            if virtual == state:
                continue
            element = sum(first[:, i] * _apply(
                state, (("q", i),)).get(virtual, 0) for i in range(3))
            gap = float(np.dot(omega, np.asarray(state) - np.asarray(virtual)))
            reference += 2 * element * coupling / gap
        collected = _explicit_coordinate_expectation_first_order(
            omega, f3, g1, equilibrium, first, second, state,
        )
        np.testing.assert_allclose(collected, reference.real, atol=2e-14)


def test_next_nonzero_property_expectation_matches_quartic_hamiltonian():
    levels = 28
    omega = np.array([1030.0])
    f3 = np.array([[[95.0]]])
    f4 = np.array([[[[44.0]]]])
    g1 = np.array([[[7.0]]])
    g2 = np.array([[[[5.0]]]])
    p1 = np.array([[0.73]])
    p2 = np.array([[[0.31]]])
    p3 = np.array([[[[0.17]]]])
    p4 = np.array([[[[[0.09]]]]])
    leading, following = _next_nonzero_coordinate_expectation_qff(
        omega, f3, f4, g1, g2, p1, p2, p3, p4, (0,),
    )

    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    q = (lowering + lowering.T) / np.sqrt(2)
    momentum = 1j * (lowering.T - lowering) / np.sqrt(2)
    h0 = np.diag(omega[0] * (np.arange(levels) + 0.5))
    h1 = f3.item() * np.linalg.matrix_power(q, 3) / 6 + g1.item() * momentum @ q @ momentum / 2
    h2 = f4.item() * np.linalg.matrix_power(q, 4) / 24 + g2.item() * momentum @ q @ q @ momentum / 4
    geometric_first = (
        g1.item() * g2.item() / (16 * omega.item())
        - g1.item() ** 3 / (32 * omega.item() ** 2)
    )
    h3 = geometric_first * q
    operators = (p1.item() * q, p2.item() * q @ q / 2,
                 p3.item() * np.linalg.matrix_power(q, 3) / 6,
                 p4.item() * np.linalg.matrix_power(q, 4) / 24)

    def exact(scale):
        values, vectors = np.linalg.eigh(
            h0 + scale * h1 + scale**2 * h2 + scale**3 * h3,
        )
        root = int(np.argmax(abs(vectors[0]) ** 2))
        vector = vectors[:, root]
        prop = sum(scale**rank * matrix for rank, matrix in enumerate(operators, 1))
        return float(np.vdot(vector, prop @ vector).real)

    scales = np.array([0.025, 0.035, 0.045, 0.055, 0.065])
    even = np.array([(exact(value) + exact(-value)) / 2 for value in scales])
    design = np.stack((scales**2, scales**4, scales**6), axis=1)
    fitted = np.linalg.lstsq(design, even, rcond=None)[0]
    np.testing.assert_allclose(fitted[0], leading[0], rtol=2e-8, atol=2e-10)
    np.testing.assert_allclose(fitted[1], following[0], rtol=2e-5, atol=2e-8)


def test_final_algebraic_diagonal_reduction_matches_state_sum_verifier():
    omega = np.array([947.0])
    f3 = np.array([[[83.0]]])
    f4 = np.array([[[[37.0]]]])
    f5 = np.array([[[[[19.0]]]]])
    g1 = np.array([[[11.0]]])
    g2 = np.array([[[[6.0]]]])
    g3 = np.array([[[[[2.5]]]]])
    p1 = np.array([[0.73], [-0.21]])
    p2 = np.array([[[0.31]], [[0.18]]])
    p3 = np.array([[[[0.17]]], [[[-0.09]]]])
    p4 = np.array([[[[[0.09]]]], [[[[0.04]]]]])
    geometric_first = (
        -g3.item() / 8
        + g1.item() * g2.item() / (16 * omega.item())
        - g1.item() ** 3 / (32 * omega.item() ** 2)
    )
    for quantum in range(5):
        state = (quantum,)
        h3 = {}
        for target, amplitude in _apply(state, (("q", 0),) * 5).items():
            h3[target] = h3.get(target, 0j) + f5.item() * amplitude / 120
        for target, amplitude in _apply(
            state, (("p", 0), ("q", 0), ("q", 0), ("q", 0), ("p", 0)),
        ).items():
            h3[target] = h3.get(target, 0j) + g3.item() * amplitude / 12
        for target, amplitude in _apply(state, (("q", 0),)).items():
            h3[target] = h3.get(target, 0j) + geometric_first * amplitude
        reference = _reference_next_nonzero_coordinate_expectation_qff(
            omega, f3, f4, g1, g2, p1, p2, p3, p4, state,
            quintic_from_state=h3,
        )
        reduced = _next_nonzero_coordinate_expectation_qff(
            omega, f3, f4, g1, g2, p1, p2, p3, p4, state,
            fifth=f5, g3=g3,
        )
        np.testing.assert_allclose(reduced[0], reference[0], atol=2e-13)
        np.testing.assert_allclose(reduced[1], reference[1], atol=2e-13)


def test_vibro_rotational_surface_uses_complete_algebraic_reduction():
    field = _one_mode_field()
    property_derivatives = SonicPropertyDerivatives(
        np.array([[0.41]]), np.array([[[0.22]]]),
        np.array([[[[0.13]]]]), np.array([[[[[0.07]]]]]),
    )
    rotational_eq = np.array([[[1.2, 0.1], [0.1, 0.8]]])
    rotational_derivatives = SonicPropertyDerivatives(
        np.array([[[0.31, 0.04], [0.04, -0.17]]])[..., None],
        np.array([[[0.12, 0.03], [0.03, 0.09]]])[..., None, None],
        np.array([[[0.08, -0.02], [-0.02, 0.05]]])[..., None, None, None],
        np.array([[[0.04, 0.01], [0.01, -0.03]]])[..., None, None, None, None],
    )
    angular = np.array([[0.7, -0.2], [-0.2, 0.5]])
    combined = sonic_diagonal_property_expectation(
        field, property_derivatives, np.array([2.3]), (2,),
        rotational_second_moment=angular,
        rotational_surface=(rotational_eq, rotational_derivatives),
    )
    flattened = sonic_diagonal_property_expectation(
        field,
        SonicPropertyDerivatives(
            rotational_derivatives.first.reshape(4, 1),
            rotational_derivatives.second.reshape(4, 1, 1),
            rotational_derivatives.third.reshape(4, 1, 1, 1),
            rotational_derivatives.fourth.reshape(4, 1, 1, 1, 1),
        ),
        rotational_eq.reshape(4), (2,),
    )
    expected = np.einsum("cab,ab->c", flattened.complete_qff.reshape(1, 2, 2), angular)
    np.testing.assert_allclose(combined.rovibrational_qff_correction, expected, atol=1e-14)
    base = sonic_diagonal_property_expectation(
        field, property_derivatives, np.array([2.3]), (2,),
    )
    np.testing.assert_allclose(combined.complete_qff, base.complete_qff + expected, atol=1e-14)


def test_periodic_property_comparison_reports_successive_models_and_dvr():
    count = 72
    angle = 2 * np.pi * np.arange(count) / count
    potential = 520.0 * (1 - np.cos(3 * angle))
    inertia = 12.0 + 0.4 * np.cos(3 * angle)
    properties = np.column_stack((1.2 + 0.2 * np.cos(3 * angle),
                                  -0.7 + 0.1 * np.cos(6 * angle)))
    result = compare_periodic_property_perturbation_dvr(
        potential, inertia, properties, interpolation_points=144,
        rotor_symmetry_number=3, cosine_harmonics=4,
    )
    assert result["harmonic_frequency_cm"] > 0
    for key in ("standard", "complete_qff", "complete_local_h5",
                "complete_local_g3", "complete_local_h5_g3",
                "complete_morse_h5", "dvr"):
        values = np.asarray(result[key])
        assert values.shape == (2,)
        assert np.all(np.isfinite(values))
    assert result["morse_quartic_relative_rms"] >= 0
    cosine = result["cosine_representation"]
    assert cosine["coordinate"] == "real Fourier in theta=3*(phi-phi0)"
    assert cosine["sine_terms"] is True
    assert cosine["harmonics"] == 4
    assert cosine["relative_rms_potential"] < 1e-12
    assert cosine["relative_rms_inverse_inertia"] < 1e-3
    assert np.max(cosine["relative_rms_property"]) < 1e-12


def test_periodic_property_comparison_retains_chiral_odd_surface_terms():
    count = 72
    angle = 2 * np.pi * np.arange(count) / count
    potential = 400.0 * (1 - np.cos(3 * angle))
    inertia = 14.0 + 0.3 * np.cos(3 * angle) + 0.1 * np.sin(3 * angle)
    properties = (2.0 + 0.4 * np.cos(3 * angle)
                  - 0.7 * np.sin(3 * angle))[:, None]
    result = compare_periodic_property_perturbation_dvr(
        potential, inertia, properties, interpolation_points=144,
        rotor_symmetry_number=3, cosine_harmonics=3,
    )
    representation = result["cosine_representation"]
    assert representation["sine_terms"] is True
    assert representation["relative_rms_inverse_inertia"] < 1e-3
    assert np.max(representation["relative_rms_property"]) < 1e-12


def _dense_reference(*, omega, f3, f4, g1, g2, mu1, mu2, mu3, levels=9):
    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    q = (lowering + lowering.T) / np.sqrt(2)
    p = 1j * (lowering.T - lowering) / np.sqrt(2)
    w = f3 * (q @ q @ q) / 6 + g1 * (p @ q @ p) / 2
    v = f4 * (q @ q @ q @ q) / 24 + g2 * (p @ q @ q @ p) / 4
    d1, d2, d3 = mu1 * q, mu2 * (q @ q) / 2, mu3 * (q @ q @ q) / 6
    energy = omega * (np.arange(levels) + 0.5)

    def corrections(index):
        basis = np.eye(levels)[:, index]
        gap = energy[index] - energy
        gap[index] = np.inf
        inverse = 1 / gap
        first = inverse * (w @ basis)
        second = inverse * (w @ first + v @ basis)
        return basis, first, second

    ground, ag, bg = corrections(0)
    moments = np.zeros((3, levels), dtype=complex)
    for index in range(levels):
        final, af, bf = corrections(index)
        m0 = final @ d1 @ ground
        moments[0, index] = m0
        moments[1, index] = final @ d2 @ ground + af @ d1 @ ground + final @ d1 @ ag
        moments[2, index] = (
            final @ d3 @ ground + af @ d2 @ ground + final @ d2 @ ag
            + bf @ d1 @ ground + final @ d1 @ bg + af @ d1 @ ag
            - 0.5 * (af @ af + ag @ ag) * m0
        )
    return moments


def _dense_pair_reference(*, initial, final, omega, f3, f4, g1, g2,
                          mu1, mu2, mu3, levels=12):
    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    q = (lowering + lowering.T) / np.sqrt(2)
    p = 1j * (lowering.T - lowering) / np.sqrt(2)
    w = f3 * (q @ q @ q) / 6 + g1 * (p @ q @ p) / 2
    v = f4 * (q @ q @ q @ q) / 24 + g2 * (p @ q @ q @ p) / 4
    d1, d2, d3 = mu1 * q, mu2 * (q @ q) / 2, mu3 * (q @ q @ q) / 6
    energies = omega * np.arange(levels)

    def corrections(index):
        ket = np.eye(levels)[:, index]
        denominator = energies[index] - energies
        denominator[index] = np.inf
        inverse = 1 / denominator
        first = inverse * (w @ ket)
        second = inverse * (w @ first + v @ ket)
        return ket, first, second

    ket_i, first_i, second_i = corrections(initial)
    ket_f, first_f, second_f = corrections(final)
    m0 = ket_f @ d1 @ ket_i
    m1 = ket_f @ d2 @ ket_i + first_f @ d1 @ ket_i + ket_f @ d1 @ first_i
    m2 = (ket_f @ d3 @ ket_i + first_f @ d2 @ ket_i + ket_f @ d2 @ first_i
          + second_f @ d1 @ ket_i + ket_f @ d1 @ second_i
          + first_f @ d1 @ first_i
          - 0.5 * (first_f @ first_f + first_i @ first_i) * m0)
    return np.array((m0, m1, m2))


def test_vcd_momentum_operator_matches_independent_oscillator_matrix():
    omega, f3, f4, g1, g2 = 1000.0, 120.0, 35.0, 18.0, 12.0
    b0, b1, b2 = 0.3, 0.1, 0.04
    field = _one_mode_field(omega=omega, f3=f3, f4=f4, g1=g1, g2=g2)
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    magnetic = SonicMomentumPropertyDerivatives(
        np.array([[b0], [0.0], [0.0]]),
        np.array([[[b1]], [[0.0]], [[0.0]]]),
        np.array([[[[b2]]], [[[0.0]]], [[[0.0]]]]),
    )
    observed = _curvilinear_basis_moments_by_order(
        result, magnetic, 3, field, momentum=True,
    )
    contracted = _curvilinear_basis_moments_by_order(
        result, magnetic, 3, field, momentum=True, explicit_formulas=False,
    )
    for reduced, full in zip(observed, contracted, strict=True):
        np.testing.assert_allclose(reduced, full, atol=2e-11)
    levels = 12
    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    q = (lowering + lowering.T) / np.sqrt(2)
    p = 1j * (lowering.T - lowering) / np.sqrt(2)
    w = f3 * (q @ q @ q) / 6 + g1 * (p @ q @ p) / 2
    v = f4 * (q @ q @ q @ q) / 24 + g2 * (p @ q @ q @ p) / 4
    operators = (b0 * p, b1 * (p @ q + q @ p) / 2,
                 b2 * (p @ q @ q + q @ q @ p) / 4)
    energies = omega * np.arange(levels)

    def correction(index):
        ket = np.eye(levels)[:, index]
        denominator = energies[index] - energies
        denominator[index] = np.inf
        inverse = 1 / denominator
        first = inverse * (w @ ket)
        second = inverse * (w @ first + v @ ket)
        return ket, first, second

    ground, ag, bg = correction(0)
    for state in result.states:
        final, af, bf = correction(state[0])
        d1, d2, d3 = operators
        reference = np.array((
            final @ d1 @ ground,
            final @ d2 @ ground + af @ d1 @ ground + final @ d1 @ ag,
            final @ d3 @ ground + af @ d2 @ ground + final @ d2 @ ag
            + bf @ d1 @ ground + final @ d1 @ bg + af @ d1 @ ag
            - 0.5 * (af @ af + ag @ ag) * (final @ d1 @ ground),
        ))
        index = result.states.index(state)
        np.testing.assert_allclose([order[index, 0] for order in observed], reference,
                                   atol=2e-11)
    spectrum = sonic_gvpt2_spectrum(
        result, dipole=_dipole(), magnetic_dipole=magnetic, field=field,
    )
    fundamental = result.states.index((1,))
    assert spectrum.magnetic_moments_au[fundamental, 0].imag != 0
    assert spectrum.vcd_rotatory_strength_au[fundamental] != 0
    electric = spectrum.dipole_moment_orders_au[:, fundamental]
    axial = spectrum.magnetic_moment_orders_au[:, fundamental]
    expected = np.array([
        np.imag(np.vdot(axial[0], electric[0])),
        np.imag(np.vdot(axial[1], electric[0]) + np.vdot(axial[0], electric[1])),
        np.imag(np.vdot(axial[2], electric[0]) + np.vdot(axial[1], electric[1])
                + np.vdot(axial[0], electric[2])),
    ])
    np.testing.assert_allclose(
        spectrum.vcd_rotatory_strength_orders_au[:, fundamental], expected,
    )


def test_collected_one_mode_magnetic_hot_band_matches_full_contraction():
    field = _one_mode_field()
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    magnetic = SonicMomentumPropertyDerivatives(
        np.array([[0.3]]), np.array([[[0.1]]]), np.array([[[[0.04]]]]),
    )
    for initial, final in (((0,), (1,)), ((0,), (3,)), ((1,), (2,)),
                           ((1,), (3,))):
        reduced = _curvilinear_basis_moments_by_order(
            result, magnetic, 1, field, momentum=True, initial_state=initial,
        )
        full = _curvilinear_basis_moments_by_order(
            result, magnetic, 1, field, momentum=True, initial_state=initial,
            explicit_formulas=False,
        )
        index = result.states.index(final)
        for order in range(3):
            np.testing.assert_allclose(reduced[order][index], full[order][index], atol=2e-11)


def test_collected_one_mode_second_order_random_fields_match_full_contraction():
    rng = np.random.default_rng(743)
    for _ in range(12):
        field = _one_mode_field(
            omega=float(rng.uniform(700, 2500)), f3=float(rng.uniform(-90, 90)),
            f4=float(rng.uniform(-40, 40)), g1=float(rng.uniform(-25, 25)),
            g2=float(rng.uniform(-15, 15)),
        )
        result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
        values = rng.normal(size=3)
        electric = SonicPropertyDerivatives(
            np.array([[values[0]]]), np.array([[[values[1]]]]),
            np.array([[[[values[2]]]]]),
        )
        magnetic = SonicMomentumPropertyDerivatives(
            electric.first, electric.second, electric.third,
        )
        for property_field, is_momentum in ((electric, False), (magnetic, True)):
            for initial, final in (((0,), (1,)), ((0,), (3,)), ((1,), (2,))):
                reduced = _curvilinear_basis_moments_by_order(
                    result, property_field, 1, field, momentum=is_momentum,
                    initial_state=initial,
                )[2]
                full = _curvilinear_basis_moments_by_order(
                    result, property_field, 1, field, momentum=is_momentum,
                    initial_state=initial, explicit_formulas=False,
                )[2]
                index = result.states.index(final)
                np.testing.assert_allclose(reduced[index], full[index], atol=2e-11)


def test_all_two_mode_transition_classes_match_independent_matrix():
    """Check every retained cold/hot class, including mixed three-quanta states."""
    rng = np.random.default_rng(751)
    omega = np.array((910.0, 1730.0))
    f3 = rng.normal(size=(2, 2, 2)) * 38
    f3 = sum(np.transpose(f3, axes) for axes in __import__("itertools").permutations(range(3))) / 6
    f4 = rng.normal(size=(2, 2, 2, 2)) * 18
    f4 = sum(np.transpose(f4, axes) for axes in __import__("itertools").permutations(range(4))) / 24
    g1 = rng.normal(size=(2, 2, 2)) * 6
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    g2 = rng.normal(size=(2, 2, 2, 2)) * 4
    g2 = (g2 + g2.swapaxes(0, 1) + g2.swapaxes(2, 3)
          + g2.swapaxes(0, 1).swapaxes(2, 3)) / 4
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((omega / HESSIAN_EIGENVALUE_TO_CM)**2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", f3, gamma, gamma, gamma) / CM_PER_HARTREE,
        quartic_sonic=np.einsum("ijkl,i,j,k,l->ijkl", f4, gamma, gamma, gamma, gamma) / CM_PER_HARTREE,
        metric_sonic=np.eye(2),
        metric_first_sonic=np.einsum("ijk,k,i,j->ijk", g1, gamma, 1 / gamma, 1 / gamma) / metric_scale,
        metric_second_sonic=np.einsum("ijkl,k,l,i,j->ijkl", g2, gamma, gamma, 1 / gamma, 1 / gamma) / metric_scale,
        pseudopotential_cm=0.0,
    )
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    levels = 7
    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    one_q = (lowering + lowering.T) / np.sqrt(2)
    one_p = 1j * (lowering.T - lowering) / np.sqrt(2)
    identity = np.eye(levels)
    q = (np.kron(one_q, identity), np.kron(identity, one_q))
    p = (np.kron(one_p, identity), np.kron(identity, one_p))
    size = levels**2
    w = np.zeros((size, size), complex)
    v = np.zeros_like(w)
    for i in range(2):
        for j in range(2):
            for k in range(2):
                w += f3[i, j, k] * (q[i] @ q[j] @ q[k]) / 6
                w += g1[i, j, k] * (p[i] @ q[k] @ p[j]) / 2
                for ell in range(2):
                    v += f4[i, j, k, ell] * (q[i] @ q[j] @ q[k] @ q[ell]) / 24
                    v += g2[i, j, k, ell] * (p[i] @ q[k] @ q[ell] @ p[j]) / 4
    energy = np.array([omega[0] * i + omega[1] * j
                       for i in range(levels) for j in range(levels)])

    def corrected(state):
        index = state[0] * levels + state[1]
        ket = np.eye(size)[:, index]
        inverse = np.zeros(size)
        np.divide(1, energy[index] - energy, out=inverse,
                  where=np.arange(size) != index)
        first = inverse * (w @ ket)
        second = inverse * (v @ ket + w @ first)
        return ket, first, second

    first_tensor = rng.normal(size=(1, 2))
    second_tensor = rng.normal(size=(1, 2, 2))
    second_tensor = (second_tensor + second_tensor.swapaxes(1, 2)) / 2
    third_tensor = rng.normal(size=(1, 2, 2, 2))
    third_tensor = sum(np.transpose(third_tensor, (0, *tuple(axis + 1 for axis in axes)))
                       for axes in __import__("itertools").permutations(range(3))) / 6
    for momentum in (False, True):
        derivatives = (SonicMomentumPropertyDerivatives if momentum
                       else SonicPropertyDerivatives)(
            first_tensor, second_tensor, third_tensor,
        )
        if momentum:
            d1 = sum(first_tensor[0, i] * p[i] for i in range(2))
            d2 = sum(second_tensor[0, i, j] * (p[i] @ q[j] + q[j] @ p[i]) / 2
                     for i in range(2) for j in range(2))
            d3 = sum(third_tensor[0, i, j, k]
                     * (p[i] @ q[j] @ q[k] + q[j] @ q[k] @ p[i]) / 4
                     for i in range(2) for j in range(2) for k in range(2))
        else:
            d1 = sum(first_tensor[0, i] * q[i] for i in range(2))
            d2 = sum(second_tensor[0, i, j] * q[i] @ q[j] / 2
                     for i in range(2) for j in range(2))
            d3 = sum(third_tensor[0, i, j, k] * q[i] @ q[j] @ q[k] / 6
                     for i in range(2) for j in range(2) for k in range(2))
        for initial in ((0, 0), (1, 0)):
            observed = _curvilinear_basis_moments_by_order(
                result, derivatives, 1, field, momentum=momentum, initial_state=initial,
            )
            contracted = _curvilinear_basis_moments_by_order(
                result, derivatives, 1, field, momentum=momentum, initial_state=initial,
                explicit_formulas=False,
            )
            for reduced, full in zip(observed, contracted, strict=True):
                np.testing.assert_allclose(reduced, full, atol=2e-11)
            ket_a, first_a, second_a = corrected(initial)
            for index, final in enumerate(result.states):
                ket_f, first_f, second_f = corrected(final)
                reference = np.array((
                    ket_f @ d1 @ ket_a,
                    ket_f @ d2 @ ket_a + first_f @ d1 @ ket_a + ket_f @ d1 @ first_a,
                    ket_f @ d3 @ ket_a + first_f @ d2 @ ket_a + ket_f @ d2 @ first_a
                    + second_f @ d1 @ ket_a + ket_f @ d1 @ second_a
                    + first_f @ d1 @ first_a
                    - 0.5 * (first_f @ first_f + first_a @ first_a)
                    * (ket_f @ d1 @ ket_a),
                ))
                for order in range(3):
                    np.testing.assert_allclose(observed[order][index, 0], reference[order],
                                               atol=2e-10)


def test_three_distinct_quanta_match_independent_sparse_matrix():
    from scipy import sparse

    rng = np.random.default_rng(757)
    omega = np.array((910.0, 1480.0, 2170.0))
    n = 3
    f3 = rng.normal(size=(n,) * 3) * 25
    f3 = sum(np.transpose(f3, axes) for axes in __import__("itertools").permutations(range(3))) / 6
    f4 = rng.normal(size=(n,) * 4) * 10
    f4 = sum(np.transpose(f4, axes) for axes in __import__("itertools").permutations(range(4))) / 24
    g1 = rng.normal(size=(n,) * 3) * 5
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    g2 = rng.normal(size=(n,) * 4) * 3
    g2 = (g2 + g2.swapaxes(0, 1) + g2.swapaxes(2, 3)
          + g2.swapaxes(0, 1).swapaxes(2, 3)) / 4
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((omega / HESSIAN_EIGENVALUE_TO_CM)**2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", f3, gamma, gamma, gamma) / CM_PER_HARTREE,
        quartic_sonic=np.einsum("ijkl,i,j,k,l->ijkl", f4, gamma, gamma, gamma, gamma) / CM_PER_HARTREE,
        metric_sonic=np.eye(n),
        metric_first_sonic=np.einsum("ijk,k,i,j->ijk", g1, gamma, 1 / gamma, 1 / gamma) / metric_scale,
        metric_second_sonic=np.einsum("ijkl,k,l,i,j->ijkl", g2, gamma, gamma, 1 / gamma, 1 / gamma) / metric_scale,
        pseudopotential_cm=0.0,
    )
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    levels = 7
    lowering = sparse.diags(np.sqrt(np.arange(1, levels)), 1, format="csr")
    q_one = (lowering + lowering.T) / np.sqrt(2)
    p_one = 1j * (lowering.T - lowering) / np.sqrt(2)
    eye = sparse.eye(levels, format="csr")

    def on_mode(operator, mode):
        factors = [eye, eye, eye]
        factors[mode] = operator
        return sparse.kron(sparse.kron(factors[0], factors[1]), factors[2], format="csr")

    q = tuple(on_mode(q_one, mode) for mode in range(n))
    p = tuple(on_mode(p_one, mode) for mode in range(n))
    size = levels**n
    w = sparse.csr_matrix((size, size), dtype=complex)
    v = w.copy()
    for i in range(n):
        for j in range(n):
            for k in range(n):
                w += f3[i, j, k] * (q[i] @ q[j] @ q[k]) / 6
                w += g1[i, j, k] * (p[i] @ q[k] @ p[j]) / 2
                for ell in range(n):
                    v += f4[i, j, k, ell] * (q[i] @ q[j] @ q[k] @ q[ell]) / 24
                    v += g2[i, j, k, ell] * (p[i] @ q[k] @ q[ell] @ p[j]) / 4
    d1_coeff = rng.normal(size=n)
    d2_coeff = rng.normal(size=(n, n))
    d2_coeff = (d2_coeff + d2_coeff.T) / 2
    d3_coeff = rng.normal(size=(n, n, n))
    d3_coeff = sum(np.transpose(d3_coeff, axes)
                   for axes in __import__("itertools").permutations(range(3))) / 6
    derivatives = SonicPropertyDerivatives(
        d1_coeff[None, :], d2_coeff[None, :, :], d3_coeff[None, :, :, :],
    )
    d1 = sum(d1_coeff[i] * q[i] for i in range(n))
    d2 = sum(d2_coeff[i, j] * q[i] @ q[j] / 2
             for i in range(n) for j in range(n))
    d3 = sum(d3_coeff[i, j, k] * q[i] @ q[j] @ q[k] / 6
             for i in range(n) for j in range(n) for k in range(n))
    energy = np.array([omega[0] * i + omega[1] * j + omega[2] * k
                       for i in range(levels) for j in range(levels)
                       for k in range(levels)])

    def corrected(state):
        index = state[0] * levels**2 + state[1] * levels + state[2]
        ket = np.eye(size)[:, index]
        inverse = np.zeros(size)
        np.divide(1, energy[index] - energy, out=inverse,
                  where=np.arange(size) != index)
        first = inverse * (w @ ket)
        second = inverse * (v @ ket + w @ first)
        return ket, first, second

    for initial in ((0, 0, 0), (1, 0, 0)):
        observed = _curvilinear_basis_moments_by_order(
            result, derivatives, 1, field, initial_state=initial,
        )
        full = _curvilinear_basis_moments_by_order(
            result, derivatives, 1, field, initial_state=initial,
            explicit_formulas=False,
        )
        for reduced, contraction in zip(observed, full, strict=True):
            np.testing.assert_allclose(reduced, contraction, atol=2e-11)
        ket_a, first_a, second_a = corrected(initial)
        for final in ((1, 1, 1), (2, 1, 0), (3, 0, 0)):
            ket_f, first_f, second_f = corrected(final)
            reference = np.array((
                ket_f @ d1 @ ket_a,
                ket_f @ d2 @ ket_a + first_f @ d1 @ ket_a + ket_f @ d1 @ first_a,
                ket_f @ d3 @ ket_a + first_f @ d2 @ ket_a + ket_f @ d2 @ first_a
                + second_f @ d1 @ ket_a + ket_f @ d1 @ second_a
                + first_f @ d1 @ first_a
                - 0.5 * (first_f @ first_f + first_a @ first_a)
                * (ket_f @ d1 @ ket_a),
            ))
            index = result.states.index(final)
            for order in range(3):
                np.testing.assert_allclose(observed[order][index, 0], reference[order],
                                           atol=2e-10)
    magnetic = SonicMomentumPropertyDerivatives(
        d1_coeff[None, :], d2_coeff[None, :, :], d3_coeff[None, :, :, :],
    )
    b1 = sum(d1_coeff[i] * p[i] for i in range(n))
    b2 = sum(d2_coeff[i, j] * (p[i] @ q[j] + q[j] @ p[i]) / 2
             for i in range(n) for j in range(n))
    b3 = sum(d3_coeff[i, j, k]
             * (p[i] @ q[j] @ q[k] + q[j] @ q[k] @ p[i]) / 4
             for i in range(n) for j in range(n) for k in range(n))
    for initial in ((0, 0, 0), (1, 0, 0)):
        observed = _curvilinear_basis_moments_by_order(
            result, magnetic, 1, field, momentum=True, initial_state=initial,
        )
        full = _curvilinear_basis_moments_by_order(
            result, magnetic, 1, field, momentum=True, initial_state=initial,
            explicit_formulas=False,
        )
        for reduced, contraction in zip(observed, full, strict=True):
            np.testing.assert_allclose(reduced, contraction, atol=2e-11)
        ket_a, first_a, second_a = corrected(initial)
        for final in ((1, 1, 1), (2, 1, 0), (3, 0, 0)):
            ket_f, first_f, second_f = corrected(final)
            reference = np.array((
                ket_f @ b1 @ ket_a,
                ket_f @ b2 @ ket_a + first_f @ b1 @ ket_a + ket_f @ b1 @ first_a,
                ket_f @ b3 @ ket_a + first_f @ b2 @ ket_a + ket_f @ b2 @ first_a
                + second_f @ b1 @ ket_a + ket_f @ b1 @ second_a
                + first_f @ b1 @ first_a
                - 0.5 * (first_f @ first_f + first_a @ first_a)
                * (ket_f @ b1 @ ket_a),
            ))
            index = result.states.index(final)
            for order in range(3):
                np.testing.assert_allclose(observed[order][index, 0], reference[order],
                                           atol=2e-10)


@pytest.mark.parametrize("g1,g2", [(18.0, 12.0), (0.0, 0.0)])
def test_three_quanta_and_hot_band_moments_match_independent_oscillator_matrix(g1, g2):
    parameters = dict(omega=1000.0, f3=120.0, f4=35.0, g1=g1, g2=g2,
                      mu1=0.8, mu2=0.4, mu3=0.12)
    field = _one_mode_field(**{name: parameters[name]
                              for name in ("omega", "f3", "f4", "g1", "g2")})
    dipole = _dipole(parameters["mu1"], parameters["mu2"], parameters["mu3"])
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    assert (3,) in result.states
    for initial, final in ((0, 3), (1, 2), (1, 3)):
        orders = _curvilinear_basis_moments_by_order(
            result, dipole, 3, field, initial_state=(initial,),
        )
        full_orders = _curvilinear_basis_moments_by_order(
            result, dipole, 3, field, initial_state=(initial,),
            explicit_formulas=False,
        )
        for collected, full in zip(orders, full_orders, strict=True):
            np.testing.assert_allclose(collected, full, atol=2e-11)
        observed = np.array([order[result.states.index((final,)), 0] for order in orders])
        reference = _dense_pair_reference(initial=initial, final=final, **parameters)
        np.testing.assert_allclose(observed, reference.real, atol=2e-11)
        spectrum = sonic_gvpt2_spectrum(
            result, dipole=dipole, field=field, transition_order="second",
            initial_state=(initial,),
        )
        index = result.states.index((final,))
        np.testing.assert_allclose(spectrum.dipole_moment_orders_au[:, index, 0],
                                   reference.real, atol=2e-11)
        assert spectrum.transition_energies_cm[index] > 0
        assert spectrum.ir_intensities_km_mol[index] > 0
        assert spectrum.initial_state == (initial,)


@pytest.mark.parametrize("g1,g2", [(18.0, 12.0), (0.0, 0.0)])
def test_curvilinear_second_order_matches_independent_oscillator_matrix(g1, g2):
    omega, f3, f4 = 1000.0, 120.0, 35.0
    mu1, mu2, mu3 = 0.8, 0.4, 0.12
    field = _one_mode_field(omega=omega, f3=f3, f4=f4, g1=g1, g2=g2)
    dipole = _dipole(mu1, mu2, mu3)
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    orders = _curvilinear_basis_moments_by_order(result, dipole, 3, field)
    reference = _dense_reference(
        omega=omega, f3=f3, f4=f4, g1=g1, g2=g2,
        mu1=mu1, mu2=mu2, mu3=mu3,
    )
    for index, state in enumerate(result.states):
        assert np.array([order[index, 0] for order in orders]) == pytest.approx(
            reference[:, state[0]].real, abs=2e-11
        )
    overtone = result.states.index((2,))
    expected = (mu2 + mu1 * (f3 / 3 + g1) / omega) / (2 * np.sqrt(2))
    assert orders[1][overtone, 0] == pytest.approx(expected, abs=2e-12)
    spectrum = sonic_gvpt2_spectrum(
        result, dipole=dipole, field=field, transition_order="second",
    )
    assert spectrum.mechanical_correction == "curvilinear-second-order"
    assert spectrum.dipole_moments_au[:, 0] == pytest.approx(sum(orders)[:, 0])
    assert spectrum.ir_intensities_km_mol[overtone] > 0
    assert spectrum.dipole_moment_orders_au[:, :, 0] == pytest.approx(
        np.stack(orders)[:, :, 0]
    )
    fundamental = result.states.index((1,))
    m0, m1, m2 = spectrum.dipole_moment_orders_au[:, fundamental, 0]
    factor = IR_TRANSITION_FACTOR * spectrum.transition_energies_cm[fundamental]
    assert spectrum.ir_intensity_orders_km_mol[:, fundamental] == pytest.approx(
        factor * np.array([m0**2, 2 * m0 * m1, m1**2 + 2 * m0 * m2])
    )
    expected_b = (
        (11 * f3**2 - 24 * f3 * g1 - 27 * g1**2 - 9 * f4 * omega) * mu1
        - (60 * f3 + 36 * g1) * omega * mu2 + 36 * omega**2 * mu3
    ) / (144 * np.sqrt(2) * omega**2)
    assert m2 == pytest.approx(expected_b, abs=2e-12)
    expected_x = (f4 + 2 * g2) / 16 - (
        5 * f3**2 + 6 * f3 * g1 + 9 * g1**2
    ) / (48 * omega)
    assert sonic_vpt2_x_matrix(field)[0, 0] == pytest.approx(expected_x)
    assert solve_sonic_vpt2(field).x_matrix_cm[0, 0] == pytest.approx(expected_x)


def test_second_order_requires_complete_property_surface():
    field = _one_mode_field()
    result = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy="none")
    with pytest.raises(ValueError, match="D1/D2/D3"):
        sonic_gvpt2_spectrum(
            result, dipole=SonicPropertyDerivatives(_dipole().first),
            field=field, transition_order="second",
        )
    with pytest.raises(ValueError, match="force field"):
        sonic_gvpt2_spectrum(result, dipole=_dipole(), transition_order="second")


def test_public_spectrum_defaults_to_second_order_transport():
    field = _one_mode_field()
    result = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy="none")
    default = sonic_gvpt2_spectrum(result, dipole=_dipole(), field=field)
    explicit = sonic_gvpt2_spectrum(
        result, dipole=_dipole(), field=field, transition_order="second",
    )
    assert default.mechanical_correction == "curvilinear-second-order"
    np.testing.assert_allclose(default.ir_intensities_km_mol,
                               explicit.ir_intensities_km_mol)
    with pytest.raises(ValueError, match="force field"):
        sonic_gvpt2_spectrum(result, dipole=_dipole())


def test_algebraic_x_rejects_resonant_fermi_denominator():
    omega = np.array([1000.0, 2000.0])
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    cubic = np.zeros((2, 2, 2))
    cubic[0, 0, 1] = cubic[0, 1, 0] = cubic[1, 0, 0] = 40.0
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((omega / HESSIAN_EIGENVALUE_TO_CM) ** 2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", cubic, gamma, gamma, gamma)
        / CM_PER_HARTREE,
        quartic_sonic=np.zeros((2, 2, 2, 2)),
        metric_sonic=np.eye(2),
        metric_first_sonic=np.zeros((2, 2, 2)),
        metric_second_sonic=np.zeros((2, 2, 2, 2)),
        pseudopotential_cm=0.0,
    )
    with pytest.raises(ValueError, match="resonant denominator"):
        sonic_vpt2_x_matrix(field)


def test_second_order_dresses_fermi_polyad_without_resonant_denominator():
    omega = np.array([1000.0, 1990.0])
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    cubic = np.zeros((2, 2, 2))
    cubic[0, 0, 1] = cubic[0, 1, 0] = cubic[1, 0, 0] = 90.0
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((omega / HESSIAN_EIGENVALUE_TO_CM) ** 2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", cubic, gamma, gamma, gamma)
        / CM_PER_HARTREE,
        quartic_sonic=np.zeros((2, 2, 2, 2)),
        metric_sonic=np.eye(2),
        metric_first_sonic=np.zeros((2, 2, 2)),
        metric_second_sonic=np.zeros((2, 2, 2, 2)),
        pseudopotential_cm=0.0,
    )
    result = solve_sonic_gvpt2(field, max_quanta=2)
    dipole = SonicPropertyDerivatives(
        first=np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
        second=np.zeros((3, 2, 2)),
        third=np.zeros((3, 2, 2, 2)),
    )
    spectrum = sonic_gvpt2_spectrum(
        result, dipole=dipole, field=field, transition_order="second",
    )
    assert len(result.blocks) == 1
    assert np.all(np.isfinite(spectrum.dipole_moments_au))
    assert spectrum.ir_intensities_km_mol[result.states.index((2, 0))] > 0
    reduced = _curvilinear_basis_moments_by_order(result, dipole, 3, field)
    contracted = _curvilinear_basis_moments_by_order(
        result, dipole, 3, field, explicit_formulas=False,
    )
    # Remove the Fermi pole before collecting the finite L717 remainder.
    # The generic contraction remains a diagnostic reference and deliberately
    # differs here because it collects the polynomial before pole removal.
    fundamental = result.states.index((0, 1))
    expected = _rectilinear_dvpt2_fundamental_mechanical(
        omega, cubic, np.zeros((2, 2, 2, 2)), dipole.first, 1,
        _direct_polyad_exclusions(result),
    )
    np.testing.assert_allclose(reduced[2][fundamental], expected, atol=2e-11)
    assert not np.allclose(reduced[2][fundamental], contracted[2][fundamental])
    for order in (0, 1):
        np.testing.assert_allclose(reduced[order], contracted[order], atol=2e-11)
    magnetic = SonicMomentumPropertyDerivatives(
        dipole.first, dipole.second, dipole.third,
    )
    reduced_magnetic = _curvilinear_basis_moments_by_order(
        result, magnetic, 3, field, momentum=True,
    )
    contracted_magnetic = _curvilinear_basis_moments_by_order(
        result, magnetic, 3, field, momentum=True, explicit_formulas=False,
    )
    for explicit, full in zip(reduced_magnetic, contracted_magnetic, strict=True):
        np.testing.assert_allclose(explicit, full, atol=2e-11)


@pytest.mark.parametrize("with_metric", [False, True])
def test_multimode_contractions_include_rectilinear_and_mixed_metric_terms(with_metric):
    from itertools import permutations

    omega = np.array([1000.0, 1450.0])
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    f3 = np.zeros((2,) * 3)
    f4 = np.zeros((2,) * 4)
    for indices, value in (((0, 0, 0), 70.0), ((0, 0, 1), 45.0),
                           ((0, 1, 1), 23.0), ((1, 1, 1), 50.0)):
        for ordered in set(permutations(indices)):
            f3[ordered] = value
    for indices, value in (((0, 0, 0, 0), 30.0), ((0, 0, 1, 1), 25.0),
                           ((1, 1, 1, 1), 20.0)):
        for ordered in set(permutations(indices)):
            f4[ordered] = value
    g1 = np.zeros((2,) * 3)
    g2 = np.zeros((2,) * 4)
    if with_metric:
        g1[0, 0, 1] = 6.0
        g1[0, 1, 0] = g1[1, 0, 0] = 4.0
        g2[0, 0, 1, 1] = 3.0
        for i, j in ((0, 1), (1, 0)):
            for k, l in ((0, 1), (1, 0)):
                g2[i, j, k, l] = 2.0
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((omega / HESSIAN_EIGENVALUE_TO_CM) ** 2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", f3, gamma, gamma, gamma)
        / CM_PER_HARTREE,
        quartic_sonic=np.einsum("ijkl,i,j,k,l->ijkl", f4, gamma, gamma, gamma, gamma)
        / CM_PER_HARTREE,
        metric_sonic=np.eye(2),
        metric_first_sonic=np.einsum("ijk,k,i,j->ijk", g1, gamma, 1 / gamma, 1 / gamma)
        / metric_scale,
        metric_second_sonic=np.einsum(
            "ijkl,k,l,i,j->ijkl", g2, gamma, gamma, 1 / gamma, 1 / gamma,
        ) / metric_scale,
        pseudopotential_cm=0.0,
    )
    first = np.array([[0.8, 0.3], [0.0, 0.0], [0.0, 0.0]])
    second = np.zeros((3, 2, 2))
    second[0] = [[0.25, 0.1], [0.1, 0.15]]
    third = np.zeros((3, 2, 2, 2))
    third[0, 0, 0, 0] = 0.07
    for ordered in set(permutations((0, 0, 1))):
        third[(0, *ordered)] = 0.03
    dipole = SonicPropertyDerivatives(first, second, third)
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    orders = _curvilinear_basis_moments_by_order(result, dipole, 3, field)

    levels = 7
    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    identity = np.eye(levels)
    q0 = (lowering + lowering.T) / np.sqrt(2)
    p0 = 1j * (lowering.T - lowering) / np.sqrt(2)
    q = (np.kron(q0, identity), np.kron(identity, q0))
    p = (np.kron(p0, identity), np.kron(identity, p0))
    size = levels**2
    w = np.zeros((size, size), complex)
    v = np.zeros((size, size), complex)
    d1 = np.zeros((size, size), complex)
    d2 = np.zeros((size, size), complex)
    d3 = np.zeros((size, size), complex)
    for i in range(2):
        d1 += first[0, i] * q[i]
        for j in range(2):
            d2 += second[0, i, j] * q[i] @ q[j] / 2
            for k in range(2):
                w += f3[i, j, k] * q[i] @ q[j] @ q[k] / 6
                w += g1[i, j, k] * p[i] @ q[k] @ p[j] / 2
                d3 += third[0, i, j, k] * q[i] @ q[j] @ q[k] / 6
                for l in range(2):
                    v += f4[i, j, k, l] * q[i] @ q[j] @ q[k] @ q[l] / 24
                    v += g2[i, j, k, l] * p[i] @ q[k] @ q[l] @ p[j] / 4
    energy = np.array([
        omega[0] * (i + 0.5) + omega[1] * (j + 0.5)
        for i in range(levels) for j in range(levels)
    ])

    def state_corrections(state):
        index = state[0] * levels + state[1]
        basis = np.eye(size)[:, index]
        gap = energy[index] - energy
        gap[index] = np.inf
        inverse = 1 / gap
        a = inverse * (w @ basis)
        b = inverse * (w @ a + v @ basis)
        return basis, a, b

    ground, ag, bg = state_corrections((0, 0))
    for index, state in enumerate(result.states):
        final, af, bf = state_corrections(state)
        m0 = final @ d1 @ ground
        m1 = final @ d2 @ ground + af @ d1 @ ground + final @ d1 @ ag
        m2 = (
            final @ d3 @ ground + af @ d2 @ ground + final @ d2 @ ag
            + bf @ d1 @ ground + final @ d1 @ bg + af @ d1 @ ag
            - 0.5 * (af @ af + ag @ ag) * m0
        )
        assert [order[index, 0] for order in orders] == pytest.approx(
            np.real([m0, m1, m2]), abs=2e-10,
        )

    def dense_second_order_energy(state):
        index = state[0] * levels + state[1]
        gaps = energy[index] - energy
        gaps[index] = np.inf
        return v[index, index].real + np.sum(np.abs(w[index]) ** 2 / gaps)

    ground = dense_second_order_energy((0, 0))
    single_i = dense_second_order_energy((1, 0))
    single_j = dense_second_order_energy((0, 1))
    expected_x = np.array([
        [
            (dense_second_order_energy((2, 0)) - 2 * single_i + ground) / 2,
            dense_second_order_energy((1, 1)) - single_i - single_j + ground,
        ],
        [
            dense_second_order_energy((1, 1)) - single_i - single_j + ground,
            (dense_second_order_energy((0, 2)) - 2 * single_j + ground) / 2,
        ],
    ])
    assert sonic_vpt2_x_matrix(field) == pytest.approx(expected_x, abs=2e-10)
    assert solve_sonic_vpt2(field).x_matrix_cm == pytest.approx(expected_x, abs=2e-10)
