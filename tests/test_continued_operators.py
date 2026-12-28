from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from continued_operators import envelope,moment_orders


def test_envelope_is_symmetric_and_preserves_acquired_low_domain():
    a=np.array([[0.,0.],[5.,3.]]);b=np.array([[1.,1.],[3.,5.]])
    reference=np.array([100.,200.])
    np.testing.assert_array_equal(envelope(a[:1],b[:1],reference,400.),[1.])
    np.testing.assert_allclose(envelope(a,b,reference,400.),envelope(b,a,reference,400.))


def test_orders_remain_coherent_and_operator_is_hermitian():
    a=np.array([[4.]]);b=np.array([[5.]]);w=np.array([100.])
    raw=np.array([[[1.+1j],[2.-3j],[-2.+1j]]])
    forward=moment_orders(raw,a,b,w,100.);reverse=moment_orders(raw.conj(),b,a,w,100.)
    np.testing.assert_allclose(reverse,forward.conj())
    lam=envelope(a,b,w,100.)[0]
    np.testing.assert_allclose(forward.sum(),raw[0,0,0]+lam*raw[0,1,0]+lam**2*raw[0,2,0])
