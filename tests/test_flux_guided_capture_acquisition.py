import numpy as np
import pytest
from matrix_architect.capture_acquisition import (
    select_flux_disagreement_batch,
    stratified_flux_residual_correction,
)


def test_flux_weighting_fixed_budget_and_native_diversity():
    domain = np.repeat([0, 1], 6)
    mean = np.ones((12, 2))
    deviation = np.zeros_like(mean)
    deviation[[2, 8], 0] = 0.9
    deviation[[3, 9], 1] = 0.6
    contribution = np.stack((mean - deviation, mean + deviation))
    distance = lambda i, j: np.abs(i - j).astype(float)
    a = select_flux_disagreement_batch(
        contribution,
        domain,
        fit_per_domain=2,
        validation_per_domain=2,
        native_distances=distance,
        minimum_distance=0.5,
        seed=7,
    )
    b = select_flux_disagreement_batch(
        contribution,
        domain,
        fit_per_domain=2,
        validation_per_domain=2,
        native_distances=distance,
        minimum_distance=0.5,
        seed=17,
    )
    assert a.fit_indices.tolist() == [2, 8, 3, 9]
    assert np.array_equal(a.fit_indices, b.fit_indices)
    assert not set(a.fit_indices) & set(a.validation_indices)
    assert len(a.validation_indices) == 4
    assert np.all(a.validation_inclusion_probabilities == 0.5)
    # Overall units and independently changing units of one flux bin do not
    # affect the ordering: scores measure relative flux uncertainty.
    scaled = contribution * np.array([10.0, 1e-6])
    c = select_flux_disagreement_batch(
        scaled,
        domain,
        fit_per_domain=2,
        validation_per_domain=2,
        native_distances=distance,
        minimum_distance=0.5,
        seed=7,
    )
    assert np.array_equal(a.fit_indices, c.fit_indices)


def test_finite_pool_correction_is_exact_for_stratum_constant_residuals():
    domain = np.repeat([0, 1], 5)
    surrogate = np.ones((10, 2))
    qm = surrogate + np.where(domain[:, None] == 0, [0.1, 0.3], [0.5, 0.2])
    result = stratified_flux_residual_correction(
        surrogate,
        domain,
        known_indices=np.array([0, 5]),
        known_qm_contributions=qm[[0, 5]],
        validation_indices=np.array([1, 2, 6, 7]),
        validation_qm_contributions=qm[[1, 2, 6, 7]],
    )
    assert np.allclose(result["estimated_qm_flux"], qm.sum(0))
    assert np.allclose(result["conditional_standard_error"], 0)


def test_correction_unbiased_over_every_possible_small_random_subset():
    from itertools import combinations

    domain = np.zeros(5, dtype=int)
    s = np.ones((5, 1))
    qm = np.arange(5.0)[:, None] + 1
    values = []
    variance = []
    for indices in combinations(range(1, 5), 2):
        result = stratified_flux_residual_correction(
            s,
            domain,
            known_indices=np.array([0]),
            known_qm_contributions=qm[[0]],
            validation_indices=np.array(indices),
            validation_qm_contributions=qm[list(indices)],
        )
        values.append(result["estimated_qm_flux"][0])
        variance.append(result["conditional_standard_error"][0] ** 2)
    assert np.isclose(np.mean(values), qm.sum())
    assert np.isclose(np.mean(variance), np.var(values))
    with pytest.raises(ValueError):
        stratified_flux_residual_correction(
            s,
            domain,
            known_indices=np.array([0]),
            known_qm_contributions=qm[[0]],
            validation_indices=np.array([1]),
            validation_qm_contributions=qm[[1]],
        )
