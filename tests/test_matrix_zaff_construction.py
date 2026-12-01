from __future__ import annotations

import numpy as np
from types import SimpleNamespace

from matrix_zaff import (
    DirectionalExpPEInteraction,
    ExpPELookupPlan,
    ResolvedDirectionalExpPEContacts,
    ResolvedExpPEPairTable,
    all_pair_candidate_csr,
    batch_candidate_interactions,
    compile_uff_exppe_pair_table,
)


def _interaction(
    distances: tuple[float, ...],
    *,
    electrostatic_model: str = "gaussian_erf_all_pairs",
):
    candidates = np.asarray([[[distance, 0.0, 0.0]] for distance in distances])
    return batch_candidate_interactions(
        candidates,
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([1.0]),
        np.asarray([0.7]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([-1.0]),
        np.asarray([0.7]),
        np.zeros(len(distances), dtype=np.int64),
        np.arange(len(distances) + 1, dtype=np.int64),
        cutoff_angstrom=np.inf,
        electrostatic_model=electrostatic_model,
    )


def test_zaff_construction_scoring_is_continuous_and_owner_audited():
    result = _interaction((2.0, 2.0 + 1.0e-7))
    assert np.max(np.abs(np.diff(result.electrostatic_kcal_per_mol))) < 1.0e-3
    assert np.max(np.abs(np.diff(result.short_range_kcal_per_mol))) < 1.0e-3
    assert result.execution["owner"] == "matrix-zaff"
    assert result.execution["electrostatics"] == "gaussian_erf_all_pairs"
    assert result.execution["short_range"] == "exppe"


def test_zaff_exppe_has_finite_positive_contact_repulsion():
    from matrix_zaff.radial import exppe_from_minimum, mie_minimum_derivatives
    from matrix_zaff import evaluate_damped_exppe_dimensionless

    well = exppe_from_minimum(mie_minimum_derivatives(0.001, 3.0, 12.0, 6.0))
    contact = well.epsilon * evaluate_damped_exppe_dimensionless(np.asarray(0.0), well.alpha)
    assert np.isfinite(contact) and contact > 0.0
    np.testing.assert_allclose(
        contact,
        well.epsilon * (np.exp(well.alpha) - 3.0 * np.exp(0.5 * well.alpha)),
        rtol=1.0e-12,
    )
    lookup_contact = well.epsilon * evaluate_damped_exppe_dimensionless(
        np.asarray(0.0), well.alpha, radial_evaluation="lookup"
    )
    np.testing.assert_allclose(lookup_contact, contact, rtol=1.0e-10)
    np.testing.assert_allclose(well.energy(well.r_min), -well.epsilon, rtol=1.0e-12)


def test_directional_hbond_is_summed_into_the_construction_total():
    candidates = np.asarray(
        [
            [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, -1.0, 0.0], [0.0, 0.0, 0.0]],
        ]
    )
    contacts = ResolvedDirectionalExpPEContacts(
        interactions=(
            DirectionalExpPEInteraction(
                kind="hydrogen_bond",
                anchor_side="candidate",
                anchor_index=0,
                contact_side="candidate",
                contact_index=1,
                terminal_side="environment",
                terminal_index=0,
                epsilon_kcal_per_mol=1.0,
                radial_scale_angstrom=2.0,
                alpha=12.0,
                angular_power=4,
            ),
        ),
        source="calibrated test residual",
    )
    indices, offsets = all_pair_candidate_csr(2, 1)
    result = batch_candidate_interactions(
        candidates,
        np.asarray([[2.0, 0.0, 0.0]]),
        np.asarray([0.1]),
        np.asarray([1.5]),
        np.asarray([0.0]),
        np.asarray([0.7]),
        np.asarray([0.1, 0.1]),
        np.asarray([1.5, 1.5]),
        np.asarray([0.0, 0.0]),
        np.asarray([0.7, 0.7]),
        indices,
        offsets,
        cutoff_angstrom=np.inf,
        resolved_directional=contacts,
    )
    assert result.directional_kcal_per_mol[0] < 0.0
    assert abs(result.directional_kcal_per_mol[1]) < abs(
        result.directional_kcal_per_mol[0]
    )
    np.testing.assert_allclose(
        result.total_kcal_per_mol,
        result.electrostatic_kcal_per_mol
        + result.short_range_kcal_per_mol
        + result.directional_kcal_per_mol,
    )


def test_resident_hbond_switch_vanishes_at_cutoff_in_both_batch_paths():
    contact = DirectionalExpPEInteraction(
        kind="hydrogen_bond",
        anchor_side="candidate", anchor_index=0,
        contact_side="candidate", contact_index=1,
        terminal_side="environment", terminal_index=0,
        epsilon_kcal_per_mol=1.0, radial_scale_angstrom=2.0,
        alpha=12.0, angular_power=4,
    )
    resolved = ResolvedDirectionalExpPEContacts((contact,), source="switch test")
    distances = np.asarray((2.0, 3.5, 4.0, 4.5))
    candidate = np.repeat(
        np.asarray([[[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]),
        len(distances), axis=0,
    )
    environment = np.stack(
        (distances, np.zeros_like(distances), np.zeros_like(distances)),
        axis=1,
    )
    fixed = resolved.energies(candidate, np.asarray([[2.0, 0.0, 0.0]]),
                              radial_evaluation="analytic")
    paired = resolved.paired_energies(
        candidate, environment[:, None, :], radial_evaluation="analytic"
    )
    assert fixed.shape == (4,)
    assert paired[0] < 0.0
    assert paired[1] < 0.0
    np.testing.assert_allclose(paired[2:], 0.0, atol=1.0e-13)


def test_zaff_construction_electrostatics_defaults_to_gaussian_penetration():
    result = _interaction((0.1, 10.0, 100.0))
    point_charge_at_01 = -627.5094740631 / (0.1 / 0.52917721092)
    assert abs(result.electrostatic_kcal_per_mol[0]) < abs(point_charge_at_01)
    ratio = (
        result.electrostatic_kcal_per_mol[1]
        / result.electrostatic_kcal_per_mol[2]
    )
    assert np.isclose(ratio, 10.0, rtol=1.0e-8)


def test_zaff_construction_offers_explicit_point_charge_alternative():
    result = _interaction(
        (0.1, 2.0, 10.0),
        electrostatic_model="point_charge_all_pairs",
    )
    expected = -627.5094740631 / (
        np.asarray((0.1, 2.0, 10.0)) / 0.52917721092
    )
    np.testing.assert_allclose(
        result.electrostatic_kcal_per_mol,
        expected,
        rtol=2.0e-15,
        atol=2.0e-12,
    )
    assert result.execution["electrostatics"] == "point_charge_all_pairs"
    default = _interaction((0.1,))
    assert abs(default.electrostatic_kcal_per_mol[0]) < abs(
        result.electrostatic_kcal_per_mol[0]
    )


def test_zaff_squared_distance_lookups_match_analytic_point_charge_and_exppe():
    distances = tuple(np.linspace(0.45, 11.5, 257))
    analytic = _interaction(
        distances,
        electrostatic_model="point_charge_all_pairs",
    )
    candidates = np.asarray([[[distance, 0.0, 0.0]] for distance in distances])
    lookup = batch_candidate_interactions(
        candidates,
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([1.0]),
        np.asarray([0.7]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([-1.0]),
        np.asarray([0.7]),
        np.zeros(len(distances), dtype=np.int64),
        np.arange(len(distances) + 1, dtype=np.int64),
        cutoff_angstrom=np.inf,
        electrostatic_model="point_charge_all_pairs",
        radial_evaluation="lookup",
    )
    np.testing.assert_allclose(
        lookup.electrostatic_kcal_per_mol,
        analytic.electrostatic_kcal_per_mol,
        rtol=2.0e-8,
        atol=2.0e-8,
    )
    np.testing.assert_allclose(
        lookup.short_range_kcal_per_mol,
        analytic.short_range_kcal_per_mol,
        rtol=2.0e-6,
        atol=2.0e-8,
    )
    assert lookup.execution["radial_evaluation"] == "lookup"


def test_zaff_lookup_can_tabulate_gaussian_coulomb_kernel_directly():
    distances = tuple(np.linspace(0.05, 14.0, 311))
    analytic = _interaction(distances)
    candidates = np.asarray([[[distance, 0.0, 0.0]] for distance in distances])
    lookup = batch_candidate_interactions(
        candidates,
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([1.0]),
        np.asarray([0.7]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([-1.0]),
        np.asarray([0.7]),
        np.zeros(len(distances), dtype=np.int64),
        np.arange(len(distances) + 1, dtype=np.int64),
        cutoff_angstrom=np.inf,
        electrostatic_model="gaussian_erf_all_pairs",
        radial_evaluation="lookup",
    )
    np.testing.assert_allclose(
        lookup.electrostatic_kcal_per_mol,
        analytic.electrostatic_kcal_per_mol,
        rtol=2.0e-7,
        atol=2.0e-7,
    )
    np.testing.assert_allclose(
        lookup.short_range_kcal_per_mol,
        analytic.short_range_kcal_per_mol,
        rtol=2.0e-6,
        atol=2.0e-8,
    )


def test_zaff_owns_all_pair_csr_and_audits_gpu_fallback():
    indices, offsets = all_pair_candidate_csr(3, 2)
    np.testing.assert_array_equal(indices, (0, 1, 0, 1, 0, 1))
    np.testing.assert_array_equal(offsets, (0, 2, 4, 6))
    result = batch_candidate_interactions(
        np.asarray([[[2.0, 0.0, 0.0]]]),
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([1.0]),
        np.asarray([0.7]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([-1.0]),
        np.asarray([0.7]),
        *all_pair_candidate_csr(1, 1),
        cutoff_angstrom=np.inf,
        requested_backend="cuda",
    )
    assert result.execution["asymptotic_pair_scope"] == "all_pairs"
    assert result.execution["pair_work"] == 1
    assert result.execution["short_range_backend"] in {
        "numpy-vectorized",
        "torch",
    }
    if result.execution["device"] == "cpu":
        assert result.execution["accelerator_fallback"] is True


def test_zaff_neighbor_csr_limits_short_range_but_not_long_range_coulomb():
    common = (
        np.asarray([[[2.0, 0.0, 0.0]]]),
        np.asarray([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]]),
        np.asarray([0.10, 0.10]),
        np.asarray([1.5, 1.5]),
        np.asarray([1.0, 1.0]),
        np.asarray([0.7, 0.7]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([-1.0]),
        np.asarray([0.7]),
    )
    all_pairs = batch_candidate_interactions(
        *common,
        *all_pair_candidate_csr(1, 2),
        cutoff_angstrom=np.inf,
        electrostatic_model="point_charge_all_pairs",
    )
    local = batch_candidate_interactions(
        *common,
        np.asarray([0], dtype=np.int64),
        np.asarray([0, 1], dtype=np.int64),
        cutoff_angstrom=4.0,
        electrostatic_model="point_charge_all_pairs",
    )
    np.testing.assert_allclose(
        local.electrostatic_kcal_per_mol,
        all_pairs.electrostatic_kcal_per_mol,
        atol=1.0e-12,
    )
    assert local.short_range_kcal_per_mol[0] != all_pairs.short_range_kcal_per_mol[0]
    assert local.execution["short_range_pair_scope"] == "neighbor_csr"
    assert local.execution["short_range_pair_work"] == 1


def test_zaff_accepts_pair_specific_compiled_exppe_parameters():
    common = (
        np.asarray([[[2.0, 0.0, 0.0]]]),
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([0.0]),
        np.asarray([0.7]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([0.0]),
        np.asarray([0.7]),
        *all_pair_candidate_csr(1, 1),
    )
    default = batch_candidate_interactions(*common, cutoff_angstrom=np.inf)
    resolved = batch_candidate_interactions(
        *common,
        cutoff_angstrom=np.inf,
        resolved_short_range=ResolvedExpPEPairTable(
            epsilon_kcal_per_mol=np.asarray([[0.25]]),
            r_min_angstrom=np.asarray([[2.4]]),
            alpha=np.asarray([[15.0]]),
            source="GFN-FF charge/CN compiled",
        ),
    )
    resolved_lookup = batch_candidate_interactions(
        *common,
        cutoff_angstrom=np.inf,
        radial_evaluation="lookup",
        resolved_short_range=ResolvedExpPEPairTable(
            epsilon_kcal_per_mol=np.asarray([[0.25]]),
            r_min_angstrom=np.asarray([[2.4]]),
            alpha=np.asarray([[15.0]]),
            source="GFN-FF charge/CN compiled",
        ),
    )
    assert resolved.short_range_kcal_per_mol[0] != default.short_range_kcal_per_mol[0]
    np.testing.assert_allclose(
        resolved_lookup.short_range_kcal_per_mol,
        resolved.short_range_kcal_per_mol,
        rtol=2.0e-6,
    )
    assert (
        resolved.execution["short_range_parameter_source"]
        == "GFN-FF charge/CN compiled"
    )


def test_uff_pair_compiler_outputs_construction_units_and_preserves_well():
    from matrix_chem import uff_pair_parameters
    from matrix_zaff import evaluate_damped_exppe_dimensionless

    table = compile_uff_exppe_pair_table(np.asarray([8]), np.asarray([1]))
    target_r_bohr, target_e_hartree = uff_pair_parameters(8, 1)
    target_r_angstrom = target_r_bohr * 0.52917721092
    target_e_kcal = target_e_hartree * 627.5094740631
    compiled = float(
        table.epsilon_kcal_per_mol[0, 0]
        * evaluate_damped_exppe_dimensionless(
            np.asarray(target_r_angstrom / table.r_min_angstrom[0, 0]),
            table.alpha[0, 0],
        )
    )
    np.testing.assert_allclose(
        compiled,
        -target_e_kcal,
        rtol=1.0e-5,
    )


def test_damped_exppe_lookup_broadcasts_distances_and_pair_alphas():
    from matrix_zaff import evaluate_damped_exppe_dimensionless

    distances = np.linspace(0.7, 2.0, 31)[:, None]
    alphas = np.asarray((6.0, 12.0, 24.0))[None, :]
    analytic = evaluate_damped_exppe_dimensionless(
        distances,
        alphas,
        radial_evaluation="analytic",
    )
    lookup = evaluate_damped_exppe_dimensionless(
        distances,
        alphas,
        radial_evaluation="lookup",
    )
    assert lookup.shape == (31, 3)
    np.testing.assert_allclose(lookup, analytic, rtol=2.0e-6, atol=2.0e-8)


def test_preindexed_exppe_lookup_plan_reuses_discrete_type_groups():
    from matrix_zaff import evaluate_damped_exppe_dimensionless

    alphas = np.asarray([[8.0, 12.0], [12.0, 16.0]])
    distances = np.linspace(0.8, 2.0, 17)[:, None, None] * np.ones((1, 2, 2))
    plan = ExpPELookupPlan.compile(alphas)
    lookup = plan.evaluate_squared(distances**2)
    analytic = evaluate_damped_exppe_dimensionless(
        distances, alphas, radial_evaluation="analytic"
    )
    assert plan.alpha_keys == (8.0, 12.0, 16.0)
    np.testing.assert_allclose(lookup, analytic, rtol=2.0e-6, atol=2.0e-8)


def test_resolved_pair_matrix_is_forwarded_to_accelerated_kernel(monkeypatch):
    import matrix_zaff.construction as construction

    captured = {}

    def fake_kernel(*args, **kwargs):
        captured["resolved"] = kwargs["resolved_pair_arrays"]
        count = len(args[0])
        return np.zeros(count), np.zeros(count), "float64"

    monkeypatch.setattr(construction, "_torch_construction_device", lambda _requested: "fake")
    monkeypatch.setattr(construction, "_torch_all_pair_batch", fake_kernel)
    candidates = np.asarray([[[2.0, 0.0, 0.0]]])
    table = ResolvedExpPEPairTable(
        np.asarray([[0.2]]), np.asarray([[2.5]]), np.asarray([[14.0]]), "test"
    )
    result = batch_candidate_interactions(
        candidates,
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([0.1]),
        np.asarray([1.5]),
        np.asarray([0.0]),
        np.asarray([0.7]),
        np.asarray([0.1]),
        np.asarray([1.5]),
        np.asarray([0.0]),
        np.asarray([0.7]),
        *all_pair_candidate_csr(1, 1),
        cutoff_angstrom=np.inf,
        requested_backend="gpu",
        validate_accelerator=False,
        resolved_short_range=table,
    )
    assert captured["resolved"] is not None
    assert result.execution["short_range_backend"] == "torch"


def test_zaff_point_charge_construction_preserves_fmm_route(monkeypatch):
    import matrix_zaff.construction as construction

    calls = {}

    def fake_targets(sources, charges, targets, **kwargs):
        calls["backend"] = kwargs["backend"]
        delta = targets[:, None, :] - sources[None, :, :]
        potential = (1.0 / np.linalg.norm(delta, axis=2)) @ charges
        return SimpleNamespace(
            potential=potential,
            gradient=np.zeros_like(targets),
            backend="fmm",
        )

    monkeypatch.setattr(
        construction,
        "laplace_potential_gradient_targets",
        fake_targets,
    )
    result = _interaction(
        (2.0, 3.0),
        electrostatic_model="point_charge_all_pairs",
    )
    explicit = batch_candidate_interactions(
        np.asarray([[[2.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]]]),
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([1.0]),
        np.asarray([0.7]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([-1.0]),
        np.asarray([0.7]),
        *all_pair_candidate_csr(2, 1),
        cutoff_angstrom=np.inf,
        electrostatic_model="point_charge_all_pairs",
        electrostatic_backend="fmm",
    )
    np.testing.assert_allclose(
        explicit.electrostatic_kcal_per_mol,
        result.electrostatic_kcal_per_mol,
        atol=1.0e-12,
    )
    assert calls["backend"] == "fmm"
    assert explicit.execution["electrostatic_backend"] == "fmm"


def test_paired_construction_batch_matches_candidate_local_environments():
    from matrix_zaff import batch_paired_candidate_interactions

    rng = np.random.default_rng(118)
    candidates = rng.normal(size=(11, 3, 3))
    environments = rng.normal(size=(11, 6, 3)) + 3.0
    candidate_epsilon = np.asarray((0.10, 0.02, 0.02))
    candidate_rmin = np.asarray((1.5, 1.1, 1.1))
    candidate_charge = np.asarray((-0.8, 0.4, 0.4))
    candidate_width = np.asarray((0.4, 0.3, 0.3))
    environment_epsilon = np.tile(candidate_epsilon, 2)
    environment_rmin = np.tile(candidate_rmin, 2)
    environment_charge = np.tile(candidate_charge, 2)
    environment_width = np.tile(candidate_width, 2)
    paired = batch_paired_candidate_interactions(
        candidates, environments,
        environment_epsilon, environment_rmin,
        environment_charge, environment_width,
        candidate_epsilon, candidate_rmin,
        candidate_charge, candidate_width,
        electrostatic_model="point_charge_all_pairs",
    )
    expected = []
    indices, offsets = all_pair_candidate_csr(1, 6)
    for candidate, environment in zip(candidates, environments, strict=True):
        result = batch_candidate_interactions(
            candidate[None, :, :], environment,
            environment_epsilon, environment_rmin,
            environment_charge, environment_width,
            candidate_epsilon, candidate_rmin,
            candidate_charge, candidate_width,
            indices, offsets,
            cutoff_angstrom=np.inf,
            electrostatic_model="point_charge_all_pairs",
            requested_backend="cpu",
        )
        expected.append(result.total_kcal_per_mol[0])
    np.testing.assert_array_equal(paired.total_kcal_per_mol, expected)
