"""Actual Metal execution: run on the Mac Studio GPU, never emulate on CPU."""
import numpy as np
import pytest
from matrix_trinity.vibronic_metal_products import MetalCompensatedProducts


@pytest.fixture(scope='module')
def backend():
    torch = pytest.importorskip('torch')
    if not torch.backends.mps.is_available():
        pytest.skip('actual Metal GPU required')
    return MetalCompensatedProducts(comparison='full')


@pytest.mark.parametrize('inner', [2, 48, 129])
@pytest.mark.parametrize('noncontiguous', [False, True])
def test_gpu_compensated_products_against_float64(backend, inner, noncontiguous):
    rng = np.random.default_rng(inner); a = rng.normal(size=(37, inner)); b = rng.normal(size=(inner, 51))
    if noncontiguous:
        a = np.asfortranarray(a); b = np.asfortranarray(b)
    np.testing.assert_allclose(backend.matmul(a, b), a@b, rtol=1e-10, atol=2e-11)


def test_gpu_retains_information_lost_by_single_precision(backend):
    a = np.array([[1e8+1, -1e8], [2**24+1, -2**24]], float)
    np.testing.assert_array_equal(backend.matmul(a, np.ones((2, 1))), [[1.], [1.]])


def test_gpu_workspace_guard(backend):
    limited = MetalCompensatedProducts(maximum_workspace_bytes=1)
    with pytest.raises(MemoryError): limited.matmul(np.eye(2), np.eye(2))


def test_persistent_gpu_tensor_action_full_cpu_check(backend):
    from scipy.sparse import diags
    from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
    rng = np.random.default_rng(531)
    fs = [np.linalg.qr(rng.normal(size=(7, 4)))[0].T,
          np.linalg.qr(rng.normal(size=(6, 3)))[0].T]
    basis = np.array([[i,j] for i in range(4) for j in range(3) if i+j<=3])
    residual = rng.normal(size=(7,6)); ref = diags(np.arange(len(basis))+1.)
    cpu = NativeTensorQuadratureOperator(basis,fs,residual,reference=ref)
    gpu = NativeTensorQuadratureOperator(basis,fs,residual,reference=ref,product_backend=backend)
    x = rng.normal(size=(len(basis),3))
    np.testing.assert_allclose(gpu@x,cpu@x,atol=1e-11)
    np.testing.assert_allclose(gpu@x,cpu@x,atol=1e-11)  # cached GPU tables and residual
