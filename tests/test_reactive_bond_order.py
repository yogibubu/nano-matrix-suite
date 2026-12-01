import numpy as np
import pytest
from matrix_architect.reactive_bond_order import ReactiveBondOrderFunctions
from matrix_chem import BOHR_TO_ANGSTROM


def test_native_reactive_function_cartesian_jets_and_state_exchange():
    xyz=np.array([[0.,0,0],[1.2,.1,0],[-1.,.8,.2]])
    model=ReactiveBondOrderFunctions(3,(0,1),(0,2),(1.1,1.2),(4.,6.))
    reverse=ReactiveBondOrderFunctions(3,(0,2),(0,1),(1.2,1.1),(6.,4.))
    for function in (model.progress,model.overlap,lambda x:model.occupancy(x,0),lambda x:model.occupancy(x,1)):
        p=function(xyz);step=1e-5
        for i,delta in enumerate(np.eye(9)*step):
            plus=function(xyz+delta.reshape(3,3));minus=function(xyz-delta.reshape(3,3))
            assert p.gradient_per_bohr[i]==pytest.approx((plus.value-minus.value)/(2*step)*BOHR_TO_ANGSTROM,abs=2e-9)
            np.testing.assert_allclose(p.hessian_per_bohr2[:,i],(plus.gradient_per_bohr-minus.gradient_per_bohr)/(2*step)*BOHR_TO_ANGSTROM,atol=2e-8)
    assert model.progress(xyz).value == pytest.approx(-reverse.progress(xyz).value)
    np.testing.assert_allclose(model.progress(xyz).gradient_per_bohr,-reverse.progress(xyz).gradient_per_bohr)
    assert model.overlap(xyz).value == pytest.approx(reverse.overlap(xyz).value)


def test_reactive_native_limits_and_input_validation():
    model=ReactiveBondOrderFunctions(3,(0,1),(0,2),(1.1,1.2),(4.,6.))
    for xyz in (np.array([[0.,0,0],[1e6,0,0],[0,1.,0]]),np.array([[0.,0,0],[1.,0,0],[0,1e6,0]]),
                np.array([[0.,0,0],[1e6,0,0],[0,1e6,0]])):
        assert model.overlap(xyz).value<1e-20
        assert abs(model.progress(xyz).value)<=1.
    with pytest.raises(ValueError):ReactiveBondOrderFunctions(3,(0,1),(0,1),(1.,1.),(4.,6.))
    with pytest.raises(ValueError):model.progress(np.zeros((3,3)))
