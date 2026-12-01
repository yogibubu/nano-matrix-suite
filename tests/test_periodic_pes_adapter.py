import numpy as np


def test_periodic_pes_adapter_roundtrip_and_tangent_gradient():
    from matrix_link import PeriodicPESAdapter
    from matrix_smith import PeriodicEmbeddingContract

    adapter = PeriodicPESAdapter(
        (PeriodicEmbeddingContract("phi", 2.0 * np.pi),),
        reference_values=np.asarray([0.7]),
    )
    embedding = adapter.embed(np.asarray([0.7]))
    np.testing.assert_allclose(adapter.decode(embedding), [0.7], atol=1.0e-12)
    tangent_gradient = adapter.scalar_gradient_to_embedding(np.asarray([2.0]))
    assert np.isfinite(tangent_gradient).all()


def test_periodic_pes_adapter_exposes_chain_rule_jacobian_and_hessian():
    from matrix_link import PeriodicPESAdapter
    from matrix_smith import PeriodicEmbeddingContract

    adapter = PeriodicPESAdapter((PeriodicEmbeddingContract("phi", 2.0 * np.pi),))
    jacobian = adapter.embedding_jacobian(np.asarray([0.4]))
    hessian = adapter.scalar_hessian_to_embedding(
        np.asarray([0.4]), np.asarray([0.2]), np.asarray([[1.5]])
    )
    assert jacobian.shape == (2, 1)
    assert hessian.shape == (2, 2)
    np.testing.assert_allclose(hessian, hessian.T, atol=1.0e-12)


def test_periodic_pes_chain_rule_matches_tangent_finite_difference():
    from matrix_link import PeriodicPESAdapter
    from matrix_smith import PeriodicEmbeddingContract

    adapter = PeriodicPESAdapter((PeriodicEmbeddingContract("phi", 2.0 * np.pi),))
    value = np.asarray([0.35])
    embedding = adapter.embed(value)
    step = 1.0e-6
    scalar_gradient = np.asarray([2.0 * value[0]])
    jacobian = adapter.embedding_jacobian(value)
    numerical_embedding = (
        adapter.embed(value + step) - adapter.embed(value - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(numerical_embedding, jacobian[:, 0], rtol=1.0e-6, atol=1.0e-7)
    embedding_gradient = adapter.scalar_gradient_to_embedding(
        scalar_gradient, scalar_values=value
    )
    np.testing.assert_allclose(
        float(np.dot(embedding_gradient, numerical_embedding)), scalar_gradient[0], rtol=1.0e-6
    )
    assert np.isclose(np.linalg.norm(embedding), 1.0)
