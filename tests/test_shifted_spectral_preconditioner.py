import numpy as np
import pytest
from matrix_numerics.sternheimer import spectral_diagonal_inverse


def test_complex_shift_spectral_and_complement_blocks():
    rng=np.random.default_rng(72)
    u,_=np.linalg.qr(rng.normal(size=(12,3))+1j*rng.normal(size=(12,3)))
    d=np.linspace(.1,2.,12);e=np.array([.08,.1,.14]);z=-.09+.004j
    q=np.eye(12)-u@u.conj().T
    expected=q@np.diag(1/(d+z))@q+(u/(e+z))@u.conj().T
    m=spectral_diagonal_inverse(d,e,u,shift=z)
    rhs=rng.normal(size=12)+1j*rng.normal(size=12)
    np.testing.assert_allclose(m@rhs,expected@rhs,rtol=1e-13,atol=1e-12)
    np.testing.assert_allclose(m@(u[:,0]),u[:,0]/(e[0]+z),rtol=1e-13,atol=1e-12)


def test_rejects_nonorthogonal_vectors_and_unshifted_poles():
    with pytest.raises(ValueError,match='orthonormal'):
        spectral_diagonal_inverse([1.,2.],[1.],np.ones((2,1)))
    with pytest.raises(ValueError,match='denominator'):
        spectral_diagonal_inverse([1.,2.],[1.],np.eye(2)[:,:1],shift=-1.)


def test_complex_ritz_energy_is_not_silently_discarded():
    with pytest.raises(ValueError,match='must be real'):
        spectral_diagonal_inverse([1.,2.],[1.+.01j],np.eye(2)[:,:1],shift=.01j)
