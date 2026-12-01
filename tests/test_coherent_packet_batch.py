"""Compiled packet batches preserve the independent scalar contractions."""
import numpy as np
import pytest
from matrix_trinity.gaussian_source_polynomial import GaussianSourceAmplitude
from matrix_trinity.gaussian_partial_trace import GaussianCoherentBathPackets
from tests.test_native_gaussian_bath import fixture


@pytest.mark.parametrize('degree',[0,8])
def test_packet_batch_matches_scalar_source_polynomial(degree):
    rows=np.array([[i,j] for i in range(degree+1) for j in range(degree+1-i)])
    rng=np.random.default_rng(948)
    c=rng.normal(size=len(rows))+1j*rng.normal(size=len(rows));c/=np.linalg.norm(c)
    amplitude=GaussianSourceAmplitude(rows,c,np.array([[8],[0],[3]]),
        maximum_integrals=200000,maximum_workspace_bytes=256*1024**2)
    matrix=rng.normal(size=(3,3))*.1+1j*rng.normal(size=(3,3))*.03
    matrix=(matrix+matrix.T)/2
    linear=rng.normal(size=(64,3))*.3+1j*rng.normal(size=(64,3))*.2
    constants=rng.normal(size=64)+1j*rng.normal(size=64)
    expected=np.array([amplitude.evaluate(matrix,r,k) for r,k in zip(linear,constants)])
    np.testing.assert_allclose(amplitude.evaluate_batch(matrix,linear,constants),expected,
                               rtol=3e-13,atol=3e-15)
    np.testing.assert_allclose(amplitude.evaluate_batch(matrix,linear[:2],constants[:2]),expected[:2],
                               rtol=3e-13,atol=3e-15)


def test_real_spectral_embedding_batch_matches_direct_complex_product():
    model,initial,*_=fixture((2,0))
    basis=np.array([[0,0],[1,0],[0,1],[1,1]])
    rng=np.random.default_rng(711)
    embedding=np.linalg.qr(rng.normal(size=(4,4)))[0][:,:3]
    plain=GaussianCoherentBathPackets(model,initial,basis,[2,0],kind='absorption')
    mapped=GaussianCoherentBathPackets(model,initial,basis,[2,0],kind='absorption',embedding=embedding)
    nodes=rng.normal(size=(12,1))+1j*rng.normal(size=(12,1))
    times=np.array([-13.,0.,41.])
    values=plain.evaluate_grid(nodes,times)
    expected=np.array([embedding.T@v for v in values])
    np.testing.assert_allclose(mapped.evaluate_grid(nodes,times),expected,rtol=3e-13,atol=3e-15)
    assert np.isrealobj(mapped.embedding_adjoint)


def test_four_active_coordinates_preserve_scalar_packets():
    import itertools
    rng=np.random.default_rng(9521)
    source=np.array([[0,0],[1,0],[0,1],[2,0],[1,1],[0,2]])
    coefficients=rng.normal(size=6)+1j*rng.normal(size=6)
    coefficients/=np.linalg.norm(coefficients)
    basis=np.array(list(itertools.product(range(3),repeat=4)))[::-1]
    amplitude=GaussianSourceAmplitude(source,coefficients,basis,
        maximum_integrals=200000,maximum_workspace_bytes=256*1024**2)
    matrix=rng.normal(size=(6,6))*.04+1j*rng.normal(size=(6,6))*.01
    matrix=(matrix+matrix.T)/2
    linear=rng.normal(size=(32,6))*.2+1j*rng.normal(size=(32,6))*.1
    constants=np.exp(rng.normal(size=32)*.1+1j*rng.normal(size=32)*.1)
    expected=np.array([amplitude.evaluate(matrix,row,value) for row,value in zip(linear,constants)])
    np.testing.assert_allclose(amplitude.evaluate_batch(matrix,linear,constants),expected,
                               rtol=5e-13,atol=3e-15)
