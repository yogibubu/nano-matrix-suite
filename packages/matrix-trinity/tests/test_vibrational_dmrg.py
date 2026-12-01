import numpy as np
import pytest

from matrix_trinity import (
    TensorProductTerm,
    TensorTrainSettings,
    compressed_product_sum_mpo,
    solve_vibrational_dmrg,
)


def test_modal_operator_and_resolved_roots(tmp_path):
    qt = pytest.importorskip("quimb.tensor")
    identity = np.eye(2)
    number = np.diag([0.0, 1.0])
    flip = np.array([[0.0, 1.0], [1.0, 0.0]])
    terms = [
        TensorProductTerm(3.0, (number, identity)),
        TensorProductTerm(5.0, (identity, number)),
        TensorProductTerm(0.2, (flip, flip)),
    ]
    operator, certificate = compressed_product_sum_mpo(terms)
    expected = sum(t.coefficient * np.kron(*t.factors) for t in terms)
    energies = np.linalg.eigvalsh(expected)
    assert certificate["qualified"]
    np.testing.assert_allclose(operator.to_dense(), expected, atol=1e-10)
    settings = TensorTrainSettings(
        bond_dimensions=(2, 3),
        energy_tolerance_cm=1e-8,
        residual_tolerance_cm=1e-8,
        sweeps_per_rank=4,
    )
    for root, product in enumerate(("00", "10")):
        seed = qt.MPS_computational_state(product, dtype="float64")
        options = dict(
            excited=bool(root),
            reference_state=seed if root else None,
            settings=settings,
            checkpoint=tmp_path / f"root{root}.pkl",
        )
        solved = solve_vibrational_dmrg(operator, seed, **options)
        assert solved["converged"]
        assert solved["history"][-1]["energy_cm"] == pytest.approx(energies[root], abs=1e-9)
        assert solved["history"][-1]["residual_norm_cm"] < 1e-8
        resumed = solve_vibrational_dmrg(operator, seed, **options)
        assert resumed["history"] == solved["history"]


def test_packed_local_operator_preserves_action_and_diagonal():
    qt = pytest.importorskip("quimb.tensor")
    from matrix_trinity.vibrational_dmrg import _pack_two_site_operator
    from quimb.tensor.tensor_core import TNLinearOperator

    rng = np.random.default_rng(17)
    tensors = [
        qt.Tensor(rng.normal(size=(2, 3, 2)), inds=("a", "w", "b"), tags="_LEFT"),
        qt.Tensor(rng.normal(size=(3, 4, 5, 5)), inds=("w", "v", "p", "d")),
        qt.Tensor(rng.normal(size=(4, 3, 2, 2)), inds=("v", "z", "q", "e")),
        qt.Tensor(rng.normal(size=(3, 3, 3)), inds=("c", "z", "k"), tags="_RIGHT"),
    ]
    operator = TNLinearOperator(
        qt.TensorNetwork(tensors), ("a", "p", "c", "q"), ("b", "d", "k", "e")
    )
    packed, diagonal = _pack_two_site_operator(operator)
    probe = rng.normal(size=operator.shape[1])
    assert packed is not operator
    np.testing.assert_allclose(packed @ probe, operator @ probe, atol=1e-10)
    np.testing.assert_allclose(diagonal, np.diag(operator.to_dense()), atol=1e-10)


@pytest.mark.parametrize("dimension", [1, 0, -1, 2.5, True])
def test_ground_krylov_dimension_validation(dimension):
    with pytest.raises(ValueError, match="convergence settings"):
        TensorTrainSettings(ground_local_krylov_dimension=dimension)


def test_complex_hermitian_ground_and_targeted_state(tmp_path):
    qt = pytest.importorskip("quimb.tensor")
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1., -1.])
    h = np.kron(y, np.eye(2)) + .3*np.kron(z,z) + .2*np.kron(np.eye(2),z)
    energies, vectors = np.linalg.eigh(h)
    operator = qt.MatrixProductOperator.from_dense(h, dims=[2,2], cutoff=0.)
    settings = TensorTrainSettings(bond_dimensions=(2,3), sweeps_per_rank=4,
        energy_tolerance_cm=1e-9, residual_tolerance_cm=1e-8)
    for root in (0, 1):
        # An independent phase-distorted seed follows the desired excited root.
        seed = qt.MatrixProductState.from_dense(vectors[:,root]*np.exp(.03j*np.arange(4)), dims=[2,2])
        result = solve_vibrational_dmrg(operator, seed, settings=settings,
            excited=bool(root), reference_state=seed if root else None,
            checkpoint=tmp_path/f"complex{root}.pkl")
        state = result["state"].to_dense().ravel()
        assert result["converged"]
        assert abs(np.vdot(state,h@state).real-energies[root]) < 1e-9
        assert np.linalg.norm(h@state-energies[root]*state) < 1e-8
