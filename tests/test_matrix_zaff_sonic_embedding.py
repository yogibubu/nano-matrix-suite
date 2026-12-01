import numpy as np
import pytest
from scipy import sparse

from matrix_zaff.sonic_embedding import SparseSonicEmbedding
from matrix_zaff.sonic_bonded import DirectSonicBondedRuntime, LocalSonicTerm, ScalarSonicKernel
from matrix_zaff.sonic_variables import SonicVariableMap, NaturalSonicVariable
from matrix_zaff.radial import MorsePotential
from matrix_smith.models import GICDefinition, GICPrimitive, FrozenGIC


def _definition():
    return GICDefinition(
        backend="test", point_group="C1", symmetrize=False, target_rank=2, rank=2,
        candidate_count=2, reference_coordinates_angstrom=(),
        primitives=tuple(GICPrimitive(p, p, "STRETCH", "R", (1, i + 2))
                         for i, p in enumerate(("r1", "r2"))),
        gics=(FrozenGIC("s1", "s1", "STRETCH", "A", "r1", "", (("r1", 1.), ("r2", 2.))),
              FrozenGIC("s2", "s2", "STRETCH", "A", "r2", "", (("r2", 3.),))))


def test_nonorthogonal_smith_coordinates_and_frozen_rows():
    embedding = SparseSonicEmbedding.from_smith(_definition(), local_labels=("r1", "r2"),
                                               reference_natural=[.1, -.2], active_labels=("s1",))
    delta = embedding.push([.4])
    np.testing.assert_allclose(embedding.analysis @ delta, [.4, 0.], atol=1e-14)
    np.testing.assert_allclose(embedding.expand([.4]), [.5, -.2], atol=1e-14)
    assert embedding.audit["frozen_coordinate_count"] == 1
    assert np.dot(embedding.push([.4]), [.3, -.2]) == pytest.approx(
        np.dot([.4], embedding.pull([.3, -.2])))


def test_full_sparse_embedding_exact_energy_gradient_and_hvp():
    embedding = SparseSonicEmbedding.from_smith(_definition(), local_labels=("r1", "r2"),
                                               reference_natural=[0., 0.])
    variables = SonicVariableMap([NaturalSonicVariable("inverse_distance", 1.4)] * 2)
    kernel = ScalarSonicKernel(MorsePotential(.2, 1.4, 2.4))
    runtime = DirectSonicBondedRuntime(variables, [LocalSonicTerm((i,), kernel) for i in range(2)])
    z, v, step = np.array([.02, -.03]), np.array([.2, -.1]), 1e-5
    value = embedding.evaluate(runtime, z, direction=v)
    plus, minus = embedding.evaluate(runtime, z + step * v), embedding.evaluate(runtime, z - step * v)
    assert value.gradient_natural @ v == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2 * step), abs=1e-10)
    np.testing.assert_allclose(value.hessian_vector_natural,
                              (plus.gradient_natural - minus.gradient_natural) / (2 * step), atol=1e-9)


def test_rank_deficiency_large_blocks_and_bad_labels_fail_closed():
    for matrix, policy, match in [
        ([[1., 1.], [2., 2.]], {}, "rank deficient"),
        ([[1., 1.], [0., 1.]], {"maximum_block_size": 1}, "bounded inverse"),
    ]:
        with pytest.raises(ValueError, match=match):
            SparseSonicEmbedding(sparse.csr_matrix(matrix), local_labels=("a", "b"),
                                 labels=("s1", "s2"), reference_natural=[0., 0.], **policy)
    with pytest.raises(ValueError, match="active"):
        SparseSonicEmbedding.from_smith(_definition(), local_labels=("r1", "r2"),
                                       reference_natural=[0., 0.], active_labels=("missing",))


def test_many_disjoint_blocks_and_all_frozen():
    n = 1024
    labels = tuple(map(str, range(n)))
    embedding = SparseSonicEmbedding(sparse.eye(n, format="csr"), local_labels=labels,
                                     labels=labels, reference_natural=np.zeros(n), active_labels=())
    assert embedding.synthesis.shape == (n, 0)
    assert embedding.audit["maximum_block_size"] == 1
    np.testing.assert_array_equal(embedding.expand([]), np.zeros(n))
