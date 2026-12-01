"""Coordinate-gauge regression for a near-resonant Fermi polyad."""

import numpy as np
import pytest

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.coordinate_gauge import (
    QuadraticChartConnection, assess_chart_consistency, assess_large_amplitude_dvr,
    quadratic_chart_connection, transport_fermi_polyad,
    transport_resonance_polyad, transport_sonic_field_second_order,
    transport_sonic_property_second_order, solve_common_gauge_vp2td,
)
from matrix_trinity.curvilinear_vpt2 import (
    SonicVPT2Input, _modalize_sonic_field, solve_sonic_gvpt2,
)
from matrix_trinity.gvpt2_spectroscopy import (
    SonicPropertyDerivatives, mix_sonic_polyad_property_moments,
    sonic_gvpt2_spectrum,
)
from matrix_trinity.coordinate_gauge import _fock_support


def test_chart_consistency_separates_semi_rigid_and_dvr_modes() -> None:
    frequencies = np.array((900.0, 1500.0))
    cubic_i = np.zeros((2, 2, 2))
    cubic_c = np.zeros_like(cubic_i)
    for indices in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        cubic_i[indices] = 4.0
        cubic_c[indices] = 7.0
    field_i = _field(frequencies, cubic_i, np.zeros((2,) * 4),
                     np.zeros((2,) * 3), np.zeros((2,) * 4))
    field_c = _field(frequencies, cubic_c, np.zeros((2,) * 4),
                     np.zeros((2,) * 3), np.zeros((2,) * 4))
    options = dict(
        native_field=field_i, reference_field=field_c,
        native_fundamentals_cm=np.array((899.9, 1490.0)),
        reference_fundamentals_cm=np.array((900.0, 1500.0)),
        common_fundamentals_cm=np.array((900.2, 1495.0)),
        reference_ir_km_mol=np.array((10.0, 1.0)),
        common_ir_km_mol=np.array((10.1, 0.1)),
        frequency_tolerance_cm=0.5, ir_tolerance_km_mol=0.5,
        large_amplitude_modes=(1,),
    )
    missing = assess_chart_consistency(**options)
    assert missing["semi_rigid_passed"]
    assert not missing["passed"]
    assert not assess_chart_consistency(
        **options, dvr_diagnostics={1: {}},
    )["passed"]
    dvr = assess_large_amplitude_dvr(
        mode=1, harmonic_cm=60.0,
        potential_intermode_norm_native_cm=4.0,
        potential_intermode_norm_reference_cm=7.0,
        dvr_levels_relative_cm=np.array((0.0, 72.0, 143.0)),
        path_mode_overlap=0.99, grid_gap_difference_cm=0.04,
        grid_ir_difference_km_mol=0.03,
    )
    complete = assess_chart_consistency(**options, dvr_diagnostics={1: dvr})
    assert complete["passed"]
    assert complete["modes"][1]["potential_intermode_norm_native_cm"] == pytest.approx(4.0)
    assert complete["modes"][1]["potential_intermode_norm_reference_cm"] == pytest.approx(7.0)
    assert dvr["localization_ratio_native_to_reference"] == pytest.approx(4 / 7)


def test_chart_consistency_uses_relative_ir_limit_for_strong_bands() -> None:
    frequencies = np.array((1000.0,))
    field = _field(frequencies, np.zeros((1,) * 3), np.zeros((1,) * 4),
                   np.zeros((1,) * 3), np.zeros((1,) * 4))
    options = dict(
        native_field=field, reference_field=field,
        native_fundamentals_cm=frequencies,
        reference_fundamentals_cm=frequencies,
        common_fundamentals_cm=frequencies,
        reference_ir_km_mol=np.array((40.0,)),
        frequency_tolerance_cm=0.5, ir_tolerance_km_mol=0.5,
    )
    accepted = assess_chart_consistency(
        **options, common_ir_km_mol=np.array((40.6,)),
    )
    rejected = assess_chart_consistency(
        **options, common_ir_km_mol=np.array((41.0,)),
    )
    assert accepted["passed"]
    assert accepted["modes"][0]["ir_limit_km_mol"] == pytest.approx(0.812)
    assert not rejected["passed"]


def _field(
    frequencies: np.ndarray, f3: np.ndarray, f4: np.ndarray,
    g1: np.ndarray, g2: np.ndarray,
) -> SonicVPT2Input:
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    return SonicVPT2Input(
        harmonic_sonic=np.diag((frequencies / HESSIAN_EIGENVALUE_TO_CM) ** 2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", f3, gamma, gamma, gamma) / CM_PER_HARTREE,
        quartic_sonic=np.einsum(
            "ijkl,i,j,k,l->ijkl", f4, gamma, gamma, gamma, gamma,
        ) / CM_PER_HARTREE,
        metric_sonic=np.eye(len(frequencies)),
        metric_first_sonic=np.einsum(
            "ijk,k,i,j->ijk", g1, gamma, 1 / gamma, 1 / gamma,
        ) / metric_scale,
        metric_second_sonic=np.einsum(
            "ijkl,k,l,i,j->ijkl", g2, gamma, gamma, 1 / gamma, 1 / gamma,
        ) / metric_scale,
        pseudopotential_cm=0.0,
    )


def test_quadratic_chart_transport_restores_fermi_roots() -> None:
    # Reference: w=(1000,1990), f112=90. Native chart:
    # q1=s1+0.1*s1*s2, q2=s2. The potential and inverse metric below
    # are the analytic chain-rule derivatives through fourth/second order.
    frequencies = np.array((1000.0, 1990.0))
    f3_ref = np.zeros((2,) * 3)
    f3_ref[0, 0, 1] = f3_ref[0, 1, 0] = f3_ref[1, 0, 0] = 90.0
    reference = _field(
        frequencies, f3_ref, np.zeros((2,) * 4),
        np.zeros((2,) * 3), np.zeros((2,) * 4),
    )
    f3_native = f3_ref.copy()
    f3_native[0, 0, 1] = f3_native[0, 1, 0] = f3_native[1, 0, 0] = 290.0
    f4_native = np.zeros((2,) * 4)
    for indices in ((0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0),
                    (1, 0, 0, 1), (1, 0, 1, 0), (1, 1, 0, 0)):
        f4_native[indices] = 56.0
    g1_native = np.zeros((2,) * 3)
    g1_native[0, 0, 1] = -200.0
    g1_native[0, 1, 0] = g1_native[1, 0, 0] = -199.0
    g2_native = np.zeros((2,) * 4)
    g2_native[0, 0, 0, 0] = 39.8
    g2_native[0, 0, 1, 1] = 60.0
    for indices in ((0, 1, 0, 1), (0, 1, 1, 0),
                    (1, 0, 0, 1), (1, 0, 1, 0)):
        g2_native[indices] = 19.9
    native = _field(frequencies, f3_native, f4_native, g1_native, g2_native)
    connection = np.zeros((2, 2, 2))
    connection[0, 0, 1] = connection[0, 1, 0] = 0.1
    transported = transport_fermi_polyad(
        native, QuadraticChartConnection(connection, np.ones(2), np.eye(2)),
        pairs=((2, 3),), max_quanta=2,
    )
    reference_block = next(
        block for block in solve_sonic_gvpt2(
            reference, max_quanta=2, resonance_policy="fermi",
        ).blocks if 2 in block["indices"]
    )
    native_block = next(
        block for block in solve_sonic_gvpt2(
            native, max_quanta=2, resonance_policy="fermi",
        ).blocks if 2 in block["indices"]
    )
    assert abs(np.asarray(native_block["eigenvalues_cm"])[0]
               - np.asarray(reference_block["eigenvalues_cm"])[0]) > 0.25
    assert transported.eigenvalues_cm == pytest.approx(
        reference_block["eigenvalues_cm"], abs=1e-9,
    )


def test_full_polyad_has_reproducible_gauge_for_nonabelian_o_group() -> None:
    # The 24 proper signed permutations form a non-Abelian point group with
    # a three-dimensional irrep. Its doubly excited shell contains DD pairs.
    from itertools import permutations, product

    operations = []
    for order in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            matrix = np.zeros((3, 3))
            matrix[np.arange(3), order] = signs
            if round(np.linalg.det(matrix)) == 1:
                operations.append(matrix)
    assert len(operations) == 24
    assert any(not np.allclose(a @ b, b @ a)
               for a in operations for b in operations)
    frequency = np.full(3, 1000.0)
    quartic = np.zeros((3,) * 4)
    for i in range(3):
        quartic[i, i, i, i] = 60.0
        for j in range(3):
            if j != i:
                quartic[i, i, j, j] = 12.0
                quartic[i, j, i, j] = 12.0
                quartic[i, j, j, i] = 12.0
    states = tuple(tuple(int(k == j) for k in range(3)) for j in range(3))
    states += tuple(tuple(2 if k == j else 0 for k in range(3))
                    for j in range(3))
    states += ((1, 1, 0), (1, 0, 1), (0, 1, 1))
    geometry = lambda s: np.array(((s[0], s[1], s[2]), (0.0, 0.0, 0.0)))
    angle = 0.37
    rotation = np.array(((np.cos(angle), -np.sin(angle), 0.0),
                         (np.sin(angle), np.cos(angle), 0.0),
                         (0.0, 0.0, 1.0)))

    def result(reference_frame: np.ndarray, native_frame: np.ndarray):
        native_quartic = np.einsum(
            "abcd,ai,bj,ck,dl->ijkl", quartic, native_frame, native_frame,
            native_frame, native_frame,
        )
        field = _field(frequency, np.zeros((3,) * 3), native_quartic,
                       np.zeros((3,) * 3), np.zeros((3,) * 4))
        connection = quadratic_chart_connection(
            native_geometry_at_s=geometry, reference_geometry_at_s=geometry,
            native_displacement_per_q=native_frame,
            reference_displacement_per_q=reference_frame,
            masses_amu=np.ones(2), degenerate_blocks=((0, 1, 2),),
            include_cubic=True,
        )
        transported_field = transport_sonic_field_second_order(field, connection)
        _, _, _, reference_quartic, _, _ = _modalize_sonic_field(transported_field)
        expected_quartic = np.einsum(
            "ijkl,ia,jb,kc,ld->abcd", quartic, reference_frame,
            reference_frame, reference_frame, reference_frame,
        )
        assert reference_quartic == pytest.approx(expected_quartic, abs=1e-7)
        property_field = SonicPropertyDerivatives(
            first=native_frame[:1, :], second=np.zeros((1, 3, 3)),
            third=np.zeros((1, 3, 3, 3)),
        )
        reference_property = transport_sonic_property_second_order(
            property_field, connection,
        )
        assert reference_property.first == pytest.approx(
            reference_frame[:1, :], abs=1e-8,
        )
        actions = tuple(reference_frame.T @ action @ reference_frame
                        for action in operations)
        transported = transport_resonance_polyad(
            field, connection, polyad_states=states, symmetry_actions=actions,
        )
        automatic = solve_sonic_gvpt2(
            field, max_quanta=2, max_states=10, resonance_policy="auto",
            dd_window_cm=0.1, dd_coupling_threshold_cm=0.0,
            numerical_zero_cm=0.0, chart_connection=connection,
            symmetry_actions=actions,
        )
        basis_moments = np.zeros((len(automatic.states), 1))
        for state, amplitude in _fock_support(
            native_frame.T, (2, 0, 0),
        ).items():
            basis_moments[automatic.states.index(state), 0] = amplitude
        moments = mix_sonic_polyad_property_moments(automatic, basis_moments)
        with pytest.raises(ValueError, match="both chart and group"):
            solve_sonic_gvpt2(field, max_quanta=2, chart_connection=connection)
        with pytest.raises(ValueError, match="not closed|complete point-group partners"):
            transport_resonance_polyad(
                field, connection, polyad_states=states[:-1],
                symmetry_actions=actions,
            )
        return transported, automatic, moments

    (first, automatic_first, moments_first), (rotated, automatic_rotated, moments_rotated) = (
        result(np.eye(3), np.eye(3)), result(rotation, rotation.T))
    assert first.hamiltonian_cm == pytest.approx(rotated.hamiltonian_cm, abs=1e-8)
    assert first.eigenvalues_cm == pytest.approx(rotated.eigenvalues_cm, abs=1e-8)
    assert first.eigenvectors == pytest.approx(rotated.eigenvectors, abs=1e-8)
    assert first.group_closure_residual < 1e-10
    assert first.group_invariance_residual_cm < 1e-8
    assert automatic_first.diagnostics["common_gauge"]["polyads"] >= 1
    assert automatic_rotated.diagnostics["common_gauge"]["polyads"] >= 1
    assert np.sort(abs(moments_first[:, 0]) ** 2) == pytest.approx(
        np.sort(abs(moments_rotated[:, 0]) ** 2), abs=1e-8,
    )
    # The DD term must actually be present in the doubly excited shell.
    assert np.max(abs(first.hamiltonian_cm[3:, 3:]
                      - np.diag(np.diag(first.hamiltonian_cm[3:, 3:])))) > 0.1


def test_cubic_chart_transports_field_metric_and_property_to_second_order() -> None:
    frequency, quadratic, cubic, dipole_slope = 1000.0, 0.2, 0.1, 0.4

    def reference(s: np.ndarray) -> np.ndarray:
        return np.array(((s[0], 0.0, 0.0), (0.0, 0.0, 0.0)))

    def native(s: np.ndarray) -> np.ndarray:
        x = s[0]
        return reference(np.array((x + quadratic * x*x / 2 + cubic * x**3 / 6,)))

    connection = quadratic_chart_connection(
        native_geometry_at_s=native, reference_geometry_at_s=reference,
        native_displacement_per_q=np.eye(1),
        reference_displacement_per_q=np.eye(1), masses_amu=np.ones(2),
        include_cubic=True,
    )
    assert connection.second[0, 0, 0] == pytest.approx(quadratic, abs=1e-9)
    assert connection.third[0, 0, 0, 0] == pytest.approx(cubic, abs=1e-8)
    field = _field(np.array((frequency,)), np.zeros((1,) * 3),
                   np.zeros((1,) * 4), np.zeros((1,) * 3),
                   np.zeros((1,) * 4))
    transported = transport_sonic_field_second_order(field, connection)
    _, _, f3, f4, g1, g2 = _modalize_sonic_field(transported)
    assert f3[0, 0, 0] == pytest.approx(-3 * frequency * quadratic, abs=1e-6)
    assert f4[0, 0, 0, 0] == pytest.approx(
        frequency * (15 * quadratic**2 - 4 * cubic), abs=1e-6,
    )
    assert g1[0, 0, 0] == pytest.approx(2 * frequency * quadratic, abs=1e-6)
    assert g2[0, 0, 0, 0] == pytest.approx(2 * frequency * cubic, abs=1e-6)
    property_field = SonicPropertyDerivatives(
        first=np.array(((dipole_slope,),)),
        second=np.zeros((1, 1, 1)), third=np.zeros((1, 1, 1, 1)),
    )
    property_transported = transport_sonic_property_second_order(
        property_field, connection,
    )
    common = solve_common_gauge_vp2td(
        field, property_field, connection, max_quanta=3,
        resonance_policy="none",
    )
    assert common.field.cubic_sonic == pytest.approx(transported.cubic_sonic)
    assert common.dipole.third == pytest.approx(property_transported.third)
    assert property_transported.first[0, 0] == pytest.approx(dipole_slope)
    assert property_transported.second[0, 0, 0] == pytest.approx(
        -dipole_slope * quadratic,
    )
    assert property_transported.third[0, 0, 0, 0] == pytest.approx(
        dipole_slope * (3 * quadratic**2 - cubic),
    )
    analytical = _field(
        np.array((frequency,)), np.array([[[-3 * frequency * quadratic]]]),
        np.array([[[[frequency * (15 * quadratic**2 - 4 * cubic)]]]]),
        np.array([[[2 * frequency * quadratic]]]),
        np.array([[[[2 * frequency * cubic]]]]),
    )
    analytical_dipole = SonicPropertyDerivatives(
        first=np.array(((dipole_slope,),)),
        second=np.array([[[-dipole_slope * quadratic]]]),
        third=np.array([[[[dipole_slope * (3 * quadratic**2 - cubic)]]]]),
    )
    def dipole3(derivatives: SonicPropertyDerivatives) -> SonicPropertyDerivatives:
        return SonicPropertyDerivatives(
            first=np.pad(derivatives.first, ((0, 2), (0, 0))),
            second=np.pad(derivatives.second, ((0, 2), (0, 0), (0, 0))),
            third=np.pad(derivatives.third, ((0, 2), (0, 0), (0, 0), (0, 0))),
        )

    for initial in (None, (1,)):
        observed = sonic_gvpt2_spectrum(
            common.gvpt2, dipole=dipole3(common.dipole), field=common.field,
            transition_order="second", initial_state=initial,
        )
        expected = sonic_gvpt2_spectrum(
            solve_sonic_gvpt2(analytical, max_quanta=3, resonance_policy="none"),
            dipole=dipole3(analytical_dipole), field=analytical,
            transition_order="second", initial_state=initial,
        )
        # Includes ground-to-3 and fundamental-origin hot-band channels.
        np.testing.assert_allclose(observed.dipole_moment_orders_au,
                                   expected.dipole_moment_orders_au, atol=1e-9)


def test_second_order_transport_matches_independent_two_mode_chart_evaluation() -> None:
    from itertools import permutations

    rng = np.random.default_rng(71)

    def symmetric(shape: tuple[int, ...], axes: tuple[int, ...]) -> np.ndarray:
        raw = rng.normal(size=shape)
        return sum(np.transpose(raw, order) for order in set(permutations(axes))) / len(
            set(permutations(axes))
        )

    frequencies = np.array((1000.0, 1100.0))
    a = 0.1 * rng.normal(size=(2, 2, 2))
    a = (a + a.swapaxes(1, 2)) / 2
    b = 0.05 * rng.normal(size=(2, 2, 2, 2))
    b = sum(np.transpose(b, (0,) + tuple(axis + 1 for axis in order))
            for order in permutations(range(3))) / 6
    f3 = 20 * symmetric((2,) * 3, (0, 1, 2))
    f4 = 10 * symmetric((2,) * 4, (0, 1, 2, 3))
    g1 = 5 * (rng.normal(size=(2, 2, 2)))
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    g2 = 3 * rng.normal(size=(2, 2, 2, 2))
    g2 = (g2 + g2.swapaxes(0, 1)) / 2
    g2 = (g2 + g2.swapaxes(2, 3)) / 2
    d1 = rng.normal(size=(3, 2))
    d2 = rng.normal(size=(3, 2, 2))
    d2 = (d2 + d2.swapaxes(1, 2)) / 2
    d3 = rng.normal(size=(3, 2, 2, 2))
    d3 = sum(np.transpose(d3, (0,) + order)
             for order in permutations(range(1, 4))) / 6
    connection = QuadraticChartConnection(a, np.ones(2), np.eye(2),
                                          np.eye(2), third=b)
    native = _field(frequencies, f3, f4, g1, g2)
    transported = transport_sonic_field_second_order(native, connection)
    _, _, tf3, tf4, tg1, tg2 = _modalize_sonic_field(transported)
    property_native = SonicPropertyDerivatives(d1, d2, d3)
    property_reference = transport_sonic_property_second_order(
        property_native, connection,
    )

    def discrepancy(scale: float) -> tuple[float, float, float]:
        target = scale * np.array((0.7, -0.4))
        source = target.copy()
        for _ in range(6):
            mapped = source + np.einsum("ijk,j,k->i", a, source, source) / 2
            mapped += np.einsum("ijkl,j,k,l->i", b, source, source, source) / 6
            jacobian = np.eye(2) + np.einsum("ijk,k->ij", a, source)
            jacobian += np.einsum("ijkl,k,l->ij", b, source, source) / 2
            source -= np.linalg.solve(jacobian, mapped - target)
        harmonic = np.diag(frequencies)

        def energy(q, cubic, quartic):
            return (q @ harmonic @ q / 2
                    + np.einsum("ijk,i,j,k", cubic, q, q, q) / 6
                    + np.einsum("ijkl,i,j,k,l", quartic, q, q, q, q) / 24)

        native_energy = energy(source, f3, f4)
        transformed_energy = energy(target, tf3, tf4)
        native_metric = (harmonic + np.einsum("ijk,k->ij", g1, source)
                         + np.einsum("ijkl,k,l->ij", g2, source, source) / 2)
        direct_metric = jacobian @ native_metric @ jacobian.T
        transformed_metric = (harmonic + np.einsum("ijk,k->ij", tg1, target)
                              + np.einsum("ijkl,k,l->ij", tg2, target, target) / 2)

        def property_value(q, derivatives):
            return (derivatives.first @ q
                    + np.einsum("pij,i,j->p", derivatives.second, q, q) / 2
                    + np.einsum("pijk,i,j,k->p", derivatives.third, q, q, q) / 6)

        return (abs(native_energy - transformed_energy),
                float(np.max(abs(direct_metric - transformed_metric))),
                float(np.max(abs(property_value(source, property_native)
                                 - property_value(target, property_reference)))))

    small = discrepancy(0.015)
    large = discrepancy(0.03)
    # Potential, metric, and property are retained through q^4, q^2, q^3.
    assert all(big > 5 * little for little, big in zip(small, large, strict=True))
