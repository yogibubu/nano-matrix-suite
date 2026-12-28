"""Periodic mixed forces use measured scan values and exact reference jets."""
import numpy as np
import pytest
from matrix_architect.reduced_internal_protocol import fit_periodic_transverse_gradients


def samples():
    q=np.r_[np.arange(12)*np.pi/6,(np.arange(6)+.5)*np.pi/3]
    held=np.arange(len(q))>=12
    values=np.column_stack((.2+3*np.sin(q)+4*(1-np.cos(2*q)),
                            -1+.4*np.sin(2*q)-2*(1-np.cos(3*q))))
    return q,held,values


def test_periodic_scan_keeps_shared_derivatives_and_independent_points():
    q,held,values=samples()
    models,audits=fit_periodic_transverse_gradients(q,values,
        reference_gradient=[.2,-1],reference_first=[3,.8],reference_second=[16,-18],
        validation_mask=held,maximum_gradient_error=1.e-8)
    np.testing.assert_allclose(np.column_stack([m.evaluate(q)for m in models]),values,atol=1.e-10)
    np.testing.assert_allclose([m.evaluate(0.,derivative=1)for m in models],[3,.8],atol=1.e-12)
    np.testing.assert_allclose([m.evaluate(0.,derivative=2)for m in models],[16,-18],atol=1.e-12)
    assert all(a['reference_twojet_preserved']for a in audits)


def test_failed_independent_periodic_force_control_is_rejected():
    q,held,values=samples();values[held,0]+=1.
    with pytest.raises(ValueError,match='independent interpolation gate'):
        fit_periodic_transverse_gradients(q,values,
            reference_gradient=[.2,-1],reference_first=[3,.8],reference_second=[16,-18],
            validation_mask=held,maximum_gradient_error=.1)
