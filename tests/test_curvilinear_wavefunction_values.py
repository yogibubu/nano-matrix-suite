"""Flat-measure quadrature wavefunctions preserve the DVR scalar product."""
import numpy as np
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR


def test_quadrature_values_preserve_state_norm_and_operator_overlap():
    dvr=CurvilinearSineDVR([[-2,2],[-1,1]],(5,4),(16,14),
        lambda q: np.broadcast_to(np.eye(2),(len(q),2,2)),
        lambda q:np.zeros_like(q),lambda q:np.sum(q*q,axis=1))
    rng=np.random.default_rng(43)
    vectors,_=np.linalg.qr(rng.normal(size=(20,3)))
    waves=dvr.quadrature_wavefunctions(vectors)
    np.testing.assert_allclose(waves.T@waves,np.eye(3),atol=1e-14)
    # A constant property must reproduce the original nodal-basis overlap.
    np.testing.assert_allclose(waves.T@waves,vectors.T@vectors,atol=1e-14)
