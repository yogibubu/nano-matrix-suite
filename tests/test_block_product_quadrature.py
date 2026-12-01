import itertools
import numpy as np
import pytest
from matrix_pdvci.block_quadrature import BlockProductQuadrature, contract_block_overlaps
from matrix_pdvci.tabulated_pairs import project_modal_pair_products


def test_different_block_grids_joint_mixture_and_exhaustive_projection():
    rng = np.random.default_rng(8191)
    tables = [np.linalg.qr(rng.normal(size=(4, 3)))[0], np.linalg.qr(rng.normal(size=(5, 2)))[0]]
    rows = np.array([[0, 0], [1, 1], [2, 0]])
    model = BlockProductQuadrature(tables, rows)
    ids = np.array(list(itertools.product(range(4), range(5))))
    direct = np.array([[tables[0][i, a]*tables[1][j, b] for a, b in rows] for i, j in ids])
    p = np.mean(direct**2, axis=1); b = model.values(ids, workers=2)
    np.testing.assert_allclose(np.sum(b*b, axis=1), len(rows))
    np.testing.assert_allclose(b.T@(p[:, None]*b), np.eye(3), atol=1e-12)
    v = rng.normal(size=len(ids))
    projected, _ = model.project(ids, v*p*len(ids), workers=2, sample_batch_size=7)
    np.testing.assert_allclose(projected, direct.T@(v[:, None]*direct), atol=1e-12)
    symmetric, _ = model.project(ids, v*p*len(ids), workers=2, sample_batch_size=7,
                                symmetric_projection=True)
    np.testing.assert_allclose(symmetric, projected, atol=1e-12)
    draws = rng.random((100, 3)); chosen = model.sample(draws)
    assert chosen.shape == (100, 2) and np.all(chosen[:, 1] < 5)
    overlap = [rng.normal(size=(3, 2)), rng.normal(size=(4, 3))]
    initial = np.array(list(itertools.product(range(2), range(3))))
    final = np.array([[0, 1], [2, 3]])
    c = rng.normal(size=(6, 2))+1j*rng.normal(size=(6, 2))
    exact = np.array([[overlap[0][a, i]*overlap[1][b, j] for i, j in initial] for a, b in final])@c
    np.testing.assert_allclose(contract_block_overlaps(overlap, initial, c, final, workers=2), exact)
    with pytest.raises(ValueError): BlockProductQuadrature([np.ones((4, 2))], np.array([[0]]))


def test_pair_products_retain_complex_momenta_and_exact_connections():
    rng = np.random.default_rng(8192); n = 4; local = 3
    f = rng.normal(size=(n, local, local))+1j*rng.normal(size=(n, local, local))
    f += f.conj().swapaxes(1, 2)
    coupling = rng.normal(size=(n, n)); coupling += coupling.T; np.fill_diagonal(coupling, 0.)
    rows = np.array(list(itertools.product(range(local), repeat=n)))
    actual = project_modal_pair_products(f, coupling, rows)
    exact = np.zeros_like(actual)
    for a, left in enumerate(rows):
        for b, right in enumerate(rows):
            for i in range(n):
                for j in range(i+1, n):
                    if all(left[k] == right[k] for k in range(n) if k not in (i, j)):
                        exact[a,b] += coupling[i,j]*f[i,left[i],right[i]]*f[j,left[j],right[j]]
    np.testing.assert_allclose(actual, exact, atol=1e-12)


def test_tensor_block_rosenblatt_sampling_preserves_the_joint_density():
    from scipy.stats import qmc
    rng = np.random.default_rng(8193)
    tables = [np.linalg.qr(rng.normal(size=(6, 3)))[0], np.linalg.qr(rng.normal(size=(4, 2)))[0]]
    rows = np.array([[0, 0], [1, 1], [2, 0]])
    model = BlockProductQuadrature(tables, rows, grid_shapes=[(2, 3), (4,)])
    assert model.uniform_dimensions == 4
    ids = model.sample(qmc.Sobol(4, scramble=True, seed=8194).random_base2(14))
    all_ids = np.array(list(itertools.product(range(6), range(4))))
    exact = np.array([np.mean([tables[0][i, a]**2*tables[1][j, b]**2 for a, b in rows]) for i, j in all_ids])
    counts = np.array([np.mean(np.all(ids == point, axis=1)) for point in all_ids])
    np.testing.assert_allclose(counts, exact, atol=.004)
    with pytest.raises(ValueError): BlockProductQuadrature(tables, rows, grid_shapes=[(2, 2), (4,)])


@pytest.mark.parametrize('blocks', [1, 2, 7, 25])
def test_shared_product_plan_matches_direct_products_including_nodes(blocks):
    from matrix_pdvci.block_quadrature import _evaluate, _product_plan
    rng = np.random.default_rng(8195+blocks)
    tables = tuple(rng.normal(size=(5+i % 3, 3)) for i in range(blocks))
    tables[0][0, :] = 0.
    rows = np.unique(rng.integers(0, 3, size=(80, blocks)), axis=0)
    ids = np.column_stack([rng.integers(0, len(t), size=100) for t in tables])
    ids[0, 0] = 0
    plan = _product_plan(rows)
    direct = _evaluate(tables, rows, ids, 1)
    for workers in (1, 2):
        actual = _evaluate(tables, rows, ids, workers, plan)
        np.testing.assert_allclose(actual, direct, atol=1e-12, rtol=2e-14)
        np.testing.assert_array_equal(actual[0], 0.)


def test_core_grid_transfer_preserves_product_coefficients():
    from scipy.sparse import diags
    from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
    rng = np.random.default_rng(8201)
    functions = [np.linalg.qr(rng.normal(size=(5, 3)))[0].T,
                 np.linalg.qr(rng.normal(size=(7, 2)))[0].T]
    rows = np.array([[0, 0], [2, 1], [1, 0]])
    operator = NativeTensorQuadratureOperator(rows, functions, np.zeros(35),
                                             reference=diags(np.zeros(3)))
    coefficients = rng.normal(size=(3, 2))+1j*rng.normal(size=(3, 2))
    ids = np.array(list(itertools.product(range(5), range(7))))
    direct = np.ones((35, 3))
    for i, f in enumerate(functions): direct *= f[rows[:, i][None], ids[:, i, None]]
    np.testing.assert_allclose(operator.evaluate_grid(coefficients), direct@coefficients, atol=1e-13)


def test_conditional_binary_search_preserves_zero_mass_and_ties():
    from matrix_pdvci.block_quadrature import _conditional_search
    cdf = np.array([[0., .25, .25, 1.], [.2, .2, .8, 1.], [0., 0., 0., 1.]])
    for draws in (np.array([0., .2, .999]), np.array([.25, .8, 0.])):
        expected = np.minimum(cdf.shape[1]-1, np.sum(cdf <= draws[:,None]*cdf[:,-1,None], axis=1))
        np.testing.assert_array_equal(_conditional_search(cdf, draws), expected)


@pytest.mark.parametrize('shapes', [((6,), (4,)), ((2, 3), (2, 2))])
def test_binary_sampler_matches_linear_reference_exactly(shapes):
    rng = np.random.default_rng(8202)
    tables = [np.linalg.qr(rng.normal(size=(6, 3)))[0], np.linalg.qr(rng.normal(size=(4, 2)))[0]]
    rows = np.array([[0, 0], [1, 1], [2, 0]])
    model = BlockProductQuadrature(tables, rows, grid_shapes=shapes)
    u = rng.random((300, model.uniform_dimensions)); u[0] = 0.; u[1] = np.nextafter(1., 0.)
    selected = rows[np.minimum(len(rows)-1, (len(rows)*u[:,0]).astype(int))]
    expected = np.empty((len(u),2), dtype=int); offset = 1
    for block, (table, shape) in enumerate(zip(tables, shapes)):
        for level in np.unique(selected[:,block]):
            mask = selected[:,block] == level
            probability = (table[:,level]**2).reshape(shape)
            coordinates = np.empty((int(mask.sum()),len(shape)), dtype=int)
            for axis in range(len(shape)):
                marginal = probability.sum(axis=tuple(range(axis+1,len(shape)))) if axis+1<len(shape) else probability
                cdf = marginal.cumsum(axis=-1)
                if axis: cdf = cdf[tuple(coordinates[:,j] for j in range(axis))]
                else: cdf = np.broadcast_to(cdf,(len(coordinates),shape[0]))
                coordinates[:,axis] = np.minimum(shape[axis]-1,
                    np.sum(cdf <= (u[mask,offset+axis]*cdf[:,-1])[:,None],axis=1))
            expected[mask,block] = np.ravel_multi_index(tuple(coordinates.T),shape)
        offset += len(shape)
    np.testing.assert_array_equal(model.sample(u), expected)


def test_cached_sample_operator_matches_dense_signed_projection():
    from scipy.sparse.linalg import eigsh
    rng=np.random.default_rng(8205)
    tables=[np.linalg.qr(rng.normal(size=(5,3)))[0],np.linalg.qr(rng.normal(size=(7,2)))[0]]
    rows=np.array([[0,0],[1,0],[2,1],[0,1]])
    model=BlockProductQuadrature(tables,rows)
    ids=model.sample(rng.random((93,3)));v=rng.normal(size=len(ids));base=np.diag(np.arange(1.,5.))
    correction,gram=model.project(ids,v,sample_batch_size=13)
    operator=model.residual_operator(ids,v,base=base,workers=2,sample_batch_size=17)
    x=rng.normal(size=(4,3))+1j*rng.normal(size=(4,3))
    np.testing.assert_allclose(operator@x,(base+correction)@x,atol=1e-12)
    np.testing.assert_allclose(operator.gram_diagonal,gram,atol=1e-13)
    np.testing.assert_allclose(eigsh(operator,k=1,which='SA',v0=np.ones(4))[0],
                               np.linalg.eigvalsh(base+correction)[:1],atol=1e-12)
    model.maximum_workspace_bytes=6000
    limited=model.residual_operator(ids,v,sample_batch_size=1)
    with pytest.raises(MemoryError):limited@np.ones((4,2))
    model.maximum_workspace_bytes=1
    with pytest.raises(MemoryError):model.residual_operator(ids,v)


def test_component_stratified_mixture_is_nested_and_matches_direct_uniforms():
    from scipy.stats import qmc
    rng = np.random.default_rng(8208)
    tables = [np.linalg.qr(rng.normal(size=(5, 3)))[0], np.linalg.qr(rng.normal(size=(7, 2)))[0]]
    rows = np.array([[0, 0], [1, 0], [2, 1]])
    model = BlockProductQuadrature(tables, rows)
    a = model.sample_stratified(6, seed=91); b = model.sample_stratified(7, seed=91)
    np.testing.assert_array_equal(b[:len(a)], a)
    assert len(a) == 3*16 and len(b) == 3*32
    net = qmc.Sobol(2, scramble=False, bits=52).random_base2(4)
    shifts = np.random.default_rng(91).integers(0, 2**52, size=(3, 2), dtype=np.uint64)
    uniforms = np.empty((16, 3, 3)); uniforms[:, :, 0] = (np.arange(3)+.5)/3
    uniforms[:, :, 1:] = np.bitwise_xor((net*2**52).astype(np.uint64)[:, None, :], shifts)/2**52
    np.testing.assert_array_equal(a, model.sample(uniforms.reshape(-1, 3)))
    with pytest.raises(ValueError): model.sample_stratified(0, seed=91)
    model.maximum_workspace_bytes = 1
    with pytest.raises(MemoryError): model.sample_stratified(6, seed=91)


def test_expanded_products_reuse_exact_reference_importance_density():
    rng=np.random.default_rng(8209)
    tables=[np.linalg.qr(rng.normal(size=(5,3)))[0],np.linalg.qr(rng.normal(size=(7,2)))[0]]
    reference=np.array([[0,0],[1,0]])
    rows=np.array([[0,0],[1,0],[2,1]])
    model=BlockProductQuadrature(tables,rows,reference_configurations=reference)
    original=BlockProductQuadrature(tables,reference)
    uniforms=rng.random((93,3))
    np.testing.assert_array_equal(model.sample(uniforms),original.sample(uniforms))
    ids=np.array(list(itertools.product(range(5),range(7))))
    functions=np.array([[np.prod([u[point[i],row[i]] for i,u in enumerate(tables)])
                         for row in rows] for point in ids])
    probability=np.sum(functions[:,:2]**2,axis=1)/2
    np.testing.assert_allclose(model.values(ids),functions/np.sqrt(probability[:,None]),atol=1e-12)
    np.testing.assert_allclose(model.values(ids)[:,:2],original.values(ids),atol=1e-12)
    np.testing.assert_allclose(model.values(ids).T@(probability[:,None]*model.values(ids)),np.eye(3),atol=1e-12)


def test_nonuniform_reference_mixture_preserves_exact_discrete_integrals():
    rng=np.random.default_rng(8213)
    tables=[np.linalg.qr(rng.normal(size=(5,3)))[0],np.linalg.qr(rng.normal(size=(7,2)))[0]]
    rows=np.array([[0,0],[1,0],[2,1]]);weights=np.array([.1,.3,.6])
    model=BlockProductQuadrature(tables,rows,mixture_weights=weights)
    ids=np.array(list(itertools.product(range(5),range(7))))
    phi=np.array([[np.prod([u[point[i],row[i]] for i,u in enumerate(tables)])
                   for row in rows] for point in ids])
    probability=phi**2@weights
    np.testing.assert_allclose(model.values(ids),phi/np.sqrt(probability[:,None]),atol=1e-12)
    np.testing.assert_allclose(model.values(ids).T@(probability[:,None]*model.values(ids)),np.eye(3),atol=1e-12)
    with pytest.raises(ValueError):model.sample_stratified(6,seed=91)


def test_full_reference_has_pointwise_bounded_sample_norm():
    rng=np.random.default_rng(8216)
    tables=[np.linalg.qr(rng.normal(size=(5,3)))[0],np.linalg.qr(rng.normal(size=(7,2)))[0]]
    rows=np.array([[0,0],[1,0],[2,1]]);ids=np.array(list(itertools.product(range(5),range(7))))
    uniform=BlockProductQuadrature(tables,rows)
    np.testing.assert_allclose(np.sum(uniform.values(ids)**2,axis=1),len(rows),atol=1e-12)
    floor=.2;weights=floor/len(rows)+(1-floor)*np.array([.8,.1,.1])
    weighted=BlockProductQuadrature(tables,rows,mixture_weights=weights)
    assert np.max(np.sum(weighted.values(ids)**2,axis=1))<=len(rows)/floor+1e-12
