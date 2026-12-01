from __future__ import annotations

from itertools import combinations

import numpy as np

from matrix_zaff.charge_response import (
    ChargeResponseSite,
    PersistentAllPairSplitChargeResponse,
    PersistentLocalPairSplitChargeResponse,
    PersistentSplitChargeResponse,
    SplitChargeChannel,
    solve_split_charge_response,
    split_charge_response_hessian_vector_product,
    with_reference_channel_biases,
)
from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM


def _response_case():
    rng = np.random.default_rng(20260726)
    count = 12
    reference_coordinates = rng.uniform(-5.0, 5.0, size=(count, 3))
    reference_charges = rng.normal(0.0, 0.15, size=count)
    reference_charges -= np.mean(reference_charges)
    sites = tuple(
        ChargeResponseSite(
            float(reference_charges[index]),
            0.55 + 0.15 * rng.random(),
            ((index, 1.0),),
            f"SITE_{index + 1}",
        )
        for index in range(count)
    )
    channels = with_reference_channel_biases(
        reference_coordinates,
        sites,
        tuple(
            SplitChargeChannel(left, right, 0.8, 6.5, 6)
            for left, right in combinations(range(count), 2)
        ),
    )
    displaced = reference_coordinates + rng.normal(0.0, 0.04, size=(count, 3))
    direction = rng.normal(0.0, 0.03, size=(count, 3))
    return displaced, sites, channels, direction


def test_site_schur_response_is_exactly_equivalent_to_flow_pcg(monkeypatch):
    coordinates, sites, channels, direction = _response_case()
    results = {}
    products = {}
    for solver in ("flow", "site"):
        monkeypatch.setenv("MATRIX_QEQ_SOLVER", solver)
        results[solver] = solve_split_charge_response(
            coordinates,
            sites,
            channels,
            tolerance=1.0e-12,
        )
        products[solver] = split_charge_response_hessian_vector_product(
            coordinates,
            sites,
            channels,
            direction,
            tolerance=1.0e-12,
        )

    np.testing.assert_allclose(
        results["site"].energy_correction_hartree,
        results["flow"].energy_correction_hartree,
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    np.testing.assert_allclose(
        results["site"].gradient_correction_hartree_per_bohr,
        results["flow"].gradient_correction_hartree_per_bohr,
        atol=2.0e-11,
        rtol=2.0e-11,
    )
    np.testing.assert_allclose(
        results["site"].site_charges,
        results["flow"].site_charges,
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    np.testing.assert_allclose(
        results["site"].charge_flows,
        results["flow"].charge_flows,
        atol=2.0e-11,
        rtol=2.0e-11,
    )
    np.testing.assert_allclose(
        products["site"],
        products["flow"],
        atol=2.0e-10,
        rtol=2.0e-10,
    )
    assert results["site"].backend.endswith("SITE_SCHUR")
    assert results["flow"].backend == "DIRECT_GAUSSIAN"


def test_persistent_response_matches_stateless_contract(monkeypatch):
    coordinates, sites, channels, direction = _response_case()
    monkeypatch.setenv("MATRIX_QEQ_SOLVER", "site")
    runtime = PersistentSplitChargeResponse(
        sites,
        channels,
        tolerance=1.0e-12,
    )
    persistent = runtime.solve(coordinates)
    stateless = solve_split_charge_response(
        coordinates,
        sites,
        channels,
        tolerance=1.0e-12,
    )
    np.testing.assert_allclose(
        persistent.energy_correction_hartree,
        stateless.energy_correction_hartree,
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    np.testing.assert_allclose(
        persistent.gradient_correction_hartree_per_bohr,
        stateless.gradient_correction_hartree_per_bohr,
        atol=2.0e-12,
        rtol=2.0e-12,
    )
    np.testing.assert_allclose(
        runtime.hessian_vector_product(coordinates, direction),
        split_charge_response_hessian_vector_product(
            coordinates,
            sites,
            channels,
            direction,
            tolerance=1.0e-12,
        ),
        atol=2.0e-12,
        rtol=2.0e-12,
    )


def test_implicit_all_pair_response_matches_explicit_flow_contract(monkeypatch):
    rng = np.random.default_rng(20260727)
    count = 9
    reference_coordinates = rng.uniform(-4.0, 4.0, size=(count, 3))
    reference_charges = rng.normal(0.0, 0.12, size=count)
    reference_charges -= np.mean(reference_charges)
    response_lengths = rng.uniform(0.55, 0.95, size=count)
    rmin_half = rng.uniform(1.35, 1.85, size=count)
    sites = tuple(
        ChargeResponseSite(
            float(reference_charges[index]),
            0.48 + 0.08 * rng.random(),
            ((index, 1.0),),
            f"SITE_{index + 1}",
        )
        for index in range(count)
    )
    channels = with_reference_channel_biases(
        reference_coordinates,
        sites,
        tuple(
            SplitChargeChannel(
                left,
                right,
                0.5 * (response_lengths[left] + response_lengths[right]),
                max(4.0, 1.25 * (rmin_half[left] + rmin_half[right]))
                / BOHR_TO_ANGSTROM,
                6,
            )
            for left, right in combinations(range(count), 2)
        ),
    )
    implicit = PersistentAllPairSplitChargeResponse(
        sites,
        response_lengths,
        rmin_half,
        reference_coordinates,
        tolerance=1.0e-12,
        pair_chunk_size=3,
    )
    explicit = PersistentSplitChargeResponse(
        sites,
        channels,
        tolerance=1.0e-12,
    )
    displaced = reference_coordinates + rng.normal(0.0, 0.03, size=(count, 3))
    direction = rng.normal(0.0, 0.02, size=(count, 3))
    monkeypatch.setenv("MATRIX_QEQ_SOLVER", "site")
    explicit_result = explicit.solve(displaced)
    implicit_result = implicit.solve(displaced)
    assert implicit_result.channel_count == len(channels)
    assert not implicit_result.flows_materialized
    assert implicit_result.charge_flows.size == 0
    np.testing.assert_allclose(
        implicit_result.energy_correction_hartree,
        explicit_result.energy_correction_hartree,
        atol=2.0e-11,
        rtol=2.0e-11,
    )
    np.testing.assert_allclose(
        implicit_result.site_charges,
        explicit_result.site_charges,
        atol=2.0e-11,
        rtol=2.0e-11,
    )
    np.testing.assert_allclose(
        implicit_result.gradient_correction_hartree_per_bohr,
        explicit_result.gradient_correction_hartree_per_bohr,
        atol=3.0e-10,
        rtol=3.0e-10,
    )
    np.testing.assert_allclose(
        implicit.hessian_vector_product(displaced, direction),
        explicit.hessian_vector_product(displaced, direction),
        atol=2.0e-9,
        rtol=2.0e-9,
    )


def test_implicit_all_pair_persistent_metadata_is_linear_in_site_count():
    rng = np.random.default_rng(20260728)
    count = 64
    coordinates = rng.uniform(-12.0, 12.0, size=(count, 3))
    charges = rng.normal(0.0, 0.1, size=count)
    charges -= np.mean(charges)
    sites = tuple(
        ChargeResponseSite(
            float(charges[index]),
            0.6,
            ((index, 1.0),),
            f"SITE_{index + 1}",
        )
        for index in range(count)
    )
    runtime = PersistentAllPairSplitChargeResponse(
        sites,
        np.full(count, 0.75),
        np.full(count, 1.65),
        coordinates,
    )
    stored_arrays = (
        runtime.response_lengths,
        runtime.rmin_half_angstrom,
        runtime.reference_coordinates_bohr,
        runtime._reference_site_xyz,
        runtime._reference,
        runtime._reference_potential,
    )
    assert sum(array.nbytes for array in stored_arrays) <= count * 12 * 8
    assert runtime.channel_count == count * (count - 1) // 2


def test_local_response_channel_count_grows_linearly_at_bounded_density():
    counts = []
    for count in (32, 64, 128):
        coordinates = np.zeros((count, 3))
        coordinates[:, 0] = np.arange(count) * (2.0 / BOHR_TO_ANGSTROM)
        charges = np.where(np.arange(count) % 2, 0.05, -0.05)
        sites = tuple(
            ChargeResponseSite(
                float(charges[index]),
                0.6,
                ((index, 1.0),),
                f"SITE_{index + 1}",
            )
            for index in range(count)
        )
        runtime = PersistentLocalPairSplitChargeResponse(
            sites,
            np.full(count, 0.75),
            np.full(count, 1.65),
            coordinates,
            backend="direct",
            fmm_minimum_sites=10_000,
            channel_cutoff_angstrom=12.0,
        )
        pairs = runtime.active_pairs(coordinates)
        counts.append(len(pairs))
        assert runtime.linear_scaling_certified
        assert len(pairs) <= 6 * count
        assert runtime._channel_neighbors.candidate_pair_array.nbytes <= 16 * count * 8
    assert counts[1] < 2.2 * counts[0]
    assert counts[2] < 2.2 * counts[1]


def test_local_response_taper_has_analytic_gradient_and_hessian_vector():
    reference = np.asarray(((0.0, 0.0, 0.0), (10.0 / BOHR_TO_ANGSTROM, 0.0, 0.0)))
    sites = (
        ChargeResponseSite(-0.12, 0.6, ((0, 1.0),), "LEFT"),
        ChargeResponseSite(0.12, 0.6, ((1, 1.0),), "RIGHT"),
    )
    runtime = PersistentLocalPairSplitChargeResponse(
        sites,
        np.full(2, 0.75),
        np.full(2, 1.65),
        reference,
        tolerance=1.0e-13,
        backend="direct",
        channel_cutoff_angstrom=12.0,
    )
    displaced = reference.copy()
    displaced[1, 0] += 0.08
    direction = np.asarray(((0.01, -0.02, 0.0), (-0.015, 0.01, 0.005)))
    result = runtime.solve(displaced)
    step = 2.0e-5
    numerical_gradient = np.zeros_like(displaced)
    for atom in range(2):
        for axis in range(3):
            plus = displaced.copy()
            minus = displaced.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            numerical_gradient[atom, axis] = (
                runtime.solve(plus, compute_gradient=False).energy_correction_hartree
                - runtime.solve(minus, compute_gradient=False).energy_correction_hartree
            ) / (2.0 * step)
    np.testing.assert_allclose(
        result.gradient_correction_hartree_per_bohr.reshape(2, 3),
        numerical_gradient,
        atol=2.0e-8,
        rtol=2.0e-6,
    )
    analytic_product = runtime.hessian_vector_product(displaced, direction)
    plus_gradient = runtime.solve(displaced + step * direction).gradient_correction_hartree_per_bohr
    minus_gradient = runtime.solve(displaced - step * direction).gradient_correction_hartree_per_bohr
    np.testing.assert_allclose(
        analytic_product,
        (plus_gradient - minus_gradient) / (2.0 * step),
        atol=2.0e-7,
        rtol=2.0e-5,
    )


def test_local_response_energy_gradient_and_hvp_are_continuous_at_cutoff():
    reference = np.asarray(((0.0, 0.0, 0.0), (10.0 / BOHR_TO_ANGSTROM, 0.0, 0.0)))
    sites = (
        ChargeResponseSite(-0.12, 0.6, ((0, 1.0),), "LEFT"),
        ChargeResponseSite(0.12, 0.6, ((1, 1.0),), "RIGHT"),
    )
    runtime = PersistentLocalPairSplitChargeResponse(
        sites,
        np.full(2, 0.75),
        np.full(2, 1.65),
        reference,
        tolerance=1.0e-13,
        backend="direct",
        channel_cutoff_angstrom=12.0,
    )
    direction = np.asarray(((0.01, 0.0, 0.0), (-0.01, 0.0, 0.0)))
    boundary = []
    for distance_angstrom in (11.9999, 12.0001):
        coordinates = reference.copy()
        coordinates[1, 0] = distance_angstrom / BOHR_TO_ANGSTROM
        result = runtime.solve(coordinates)
        boundary.append(
            (
                result.energy_correction_hartree,
                result.gradient_correction_hartree_per_bohr,
                runtime.hessian_vector_product(coordinates, direction),
            )
        )
    assert abs(boundary[0][0] - boundary[1][0]) < 1.0e-15
    np.testing.assert_allclose(boundary[0][1], boundary[1][1], atol=1.0e-15, rtol=0.0)
    np.testing.assert_allclose(boundary[0][2], boundary[1][2], atol=1.0e-15, rtol=0.0)
