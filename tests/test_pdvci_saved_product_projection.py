"""Independent Kronecker-space checks of the existing generalized PDVCI kernel."""
from itertools import product
import numpy as np
import pytest
from matrix_pdvci import ContractedModeBasis, ProductOperator, ProductTerm


@pytest.mark.parametrize('count', [3, 4, 6])
def test_full_support_real_and_complex_saved_integrals_match_direct_kronecker(count):
    rng = np.random.default_rng(20261121+count)
    modes = []
    for i in range(count):
        a = rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2))
        h = a+a.conj().T
        modes.append(ContractedModeBasis(str(i), 'qualification', np.array([0., 1.]),
                        2, 2, 2, {'identity': np.eye(2), 'h': h, 'a': a, 'ad': a.conj().T}))
    terms = (ProductTerm(.7, tuple((i, 'h') for i in range(count))),
             ProductTerm(.3+.2j, ((0, 'a'), (count-1, 'h'))),
             ProductTerm(.3-.2j, ((0, 'ad'), (count-1, 'h'))), ProductTerm(-.4, ()))
    operator = ProductOperator(tuple(modes), terms)
    rows = list(product(range(2), repeat=count))
    reference = np.zeros((len(rows), len(rows)), complex)
    for term in terms:
        factors = dict(term.factors)
        matrix = np.array([[term.coefficient]])
        for i, mode in enumerate(modes):
            matrix = np.kron(matrix, mode.operators[factors.get(i, 'identity')])
        reference += matrix
    keep = np.array([i for i, row in enumerate(rows) if sum(row) <= 3])
    selected = [rows[i] for i in keep]
    expected = reference[np.ix_(keep, keep)]
    for workers in (1, 2):
        actual = operator.compiled_matrix(selected, workers=workers)
        assert np.max(abs(actual-expected)) < 5e-12
    for i, j in ((0, len(selected)-1), (len(selected)//2, 1)):
        assert abs(operator.element(selected[i], selected[j])-expected[i, j]) < 5e-12


def test_real_saved_projection_keeps_real_dtype_and_spectator_zeros():
    modes = tuple(ContractedModeBasis(str(i), 'qualification', np.array([0., 1.]),
             2, 2, 2, {'identity': np.eye(2), 'x': np.array([[0., 1.], [1., 0.]])}) for i in range(5))
    operator = ProductOperator(modes, (ProductTerm(2., ((0, 'x'), (3, 'x'))),))
    rows = list(product(range(2), repeat=5))
    actual = operator.compiled_matrix(rows, workers=2)
    assert np.isrealobj(actual)
    assert np.array_equal(actual, operator.matrix(rows))
    assert np.count_nonzero(actual) == len(rows)


def test_saved_projection_retains_explicit_memory_and_integer_contracts():
    mode = ContractedModeBasis('x', 'qualification', np.array([0., 1.]), 2, 2, 2, {'identity': np.eye(2)})
    operator = ProductOperator((mode, mode), (ProductTerm(1., ()),))
    with pytest.raises(MemoryError):
        operator.compiled_matrix([(0, 0), (1, 1)], maximum_workspace_bytes=1)
    with pytest.raises(ValueError):
        operator.compiled_matrix([(0.5, 0)])


def test_coupled_block_contraction_matches_an_independent_full_space_congruence():
    from matrix_trinity.polyspherical_kinetic import (ModalProduct,
            contract_modal_product_blocks, modal_product_matrix)
    rng = np.random.default_rng(9921)
    factors = [rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)) for _ in range(4)]
    factors = [a+a.conj().T for a in factors]
    terms = [ModalProduct(.7, tuple(enumerate(factors))), ModalProduct(1.2, ((1, factors[1]),))]
    reference = .7*np.kron(np.kron(np.kron(factors[0], factors[1]), factors[2]), factors[3])
    reference += 1.2*np.kron(np.kron(np.kron(np.eye(2), factors[1]), np.eye(2)), np.eye(2))
    groups = ((0, 2), (1, 3))
    vectors = [np.linalg.qr(rng.normal(size=(4, 2))+1j*rng.normal(size=(4, 2)))[0] for _ in groups]
    original = list(product(range(2), repeat=4))
    contracted = list(product(range(2), repeat=2))
    transform = np.array([[vectors[0][2*q[0]+q[2], c[0]]*vectors[1][2*q[1]+q[3], c[1]]
                           for c in contracted] for q in original])
    projected = contract_modal_product_blocks(terms, (2,)*4, groups, vectors)
    actual = modal_product_matrix(projected, np.array(contracted))
    assert np.max(abs(actual-transform.conj().T@reference@transform)) < 2e-12


@pytest.mark.parametrize('workers', [1, 2])
def test_compiled_projection_rejects_nonhermitian_input(workers):
    mode = ContractedModeBasis('x', 'qualification', np.array([0., 1.]),
        2, 2, 2, {'identity': np.eye(2), 'a': np.array([[0., 1.], [0., 0.]])})
    operator = ProductOperator((mode,), (ProductTerm(1., ((0, 'a'),)),))
    rows = [(0,), (1,)]
    with pytest.raises(ValueError, match='Hermitian'):
        operator.sparse_matrix(rows)
    with pytest.raises(ValueError, match='Hermitian'):
        operator.compiled_matrix(rows, workers=workers)
