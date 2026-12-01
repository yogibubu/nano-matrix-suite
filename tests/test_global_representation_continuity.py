import numpy as np


def test_periodic_embedding_is_continuous_at_scalar_branch_cut():
    from matrix_smith import PeriodicEmbeddingContract, periodic_embed

    contract = PeriodicEmbeddingContract(identifier="torsion", period=2.0 * np.pi)
    left = periodic_embed(np.pi - 1.0e-9, contract)
    right = periodic_embed(-np.pi + 1.0e-9, contract)
    np.testing.assert_allclose(left, right, atol=3.0e-9)


def test_periodic_embedding_derivative_matches_finite_difference_across_wrap():
    from matrix_smith import (
        PeriodicEmbeddingContract,
        periodic_embed,
        periodic_embedding_derivative,
    )

    contract = PeriodicEmbeddingContract(identifier="torsion", period=2.0 * np.pi)
    value = np.pi - 1.0e-6
    step = 1.0e-7
    numerical = (periodic_embed(value + step, contract) - periodic_embed(value - step, contract)) / (2.0 * step)
    analytic = periodic_embedding_derivative(value, contract)
    np.testing.assert_allclose(numerical, analytic, rtol=1.0e-6, atol=1.0e-7)


def test_quaternion_gauge_alignment_removes_sign_jump():
    from matrix_smith import (
        QuaternionPoseContract,
        align_quaternion_gauge,
        quaternion_from_exponential,
    )

    contract = QuaternionPoseContract(identifier="pose", axis=(0.0, 0.0, 1.0))
    reference = quaternion_from_exponential(np.pi - 1.0e-7, contract)
    raw = -quaternion_from_exponential(np.pi - 0.5e-7, contract)
    aligned = align_quaternion_gauge(raw, reference)
    assert float(np.dot(aligned, reference)) >= 0.0
    assert np.linalg.norm(aligned - reference) < 1.0e-6
