import numpy as np
import pytest
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_architect.reactive_valence import ValenceConnectivity
from matrix_architect.reactive_bond_order import InversePowerValenceExchangeCoupling,ReactiveBondOrderFunctions


def test_inverse_power_exchange_cartesian_jets_and_state_symmetry():
    states=(ValenceConnectivity(3,((0,1),)),ValenceConnectivity(3,((0,2),)))
    xyz=np.array([[0.,0,0],[1.2,.1,0],[-1.,.8,.2]])
    refs={(0,1):1.1,(0,2):1.2};powers={(0,1):4.,(0,2):6.}
    model=InversePowerValenceExchangeCoupling(states,[[0.,.03],[.03,0.]],refs,powers)
    reverse=InversePowerValenceExchangeCoupling(states[::-1],[[0.,.03],[.03,0.]],refs,powers)
    p=model(xyz);q=reverse(xyz)
    np.testing.assert_allclose(p.matrix,q.matrix)
    np.testing.assert_allclose(p.gradient,q.gradient)
    np.testing.assert_allclose(p.hessian,q.hessian)
    native=ReactiveBondOrderFunctions(3,(0,1),(0,2),(1.1,1.2),(4.,6.)).overlap(xyz)
    assert p.matrix[0,1]==pytest.approx(.03*native.value)
    np.testing.assert_allclose(p.gradient[0,1],.03*native.gradient_per_bohr)
    np.testing.assert_allclose(p.hessian[0,1],.03*native.hessian_per_bohr2)
    step=1e-5
    for i,e in enumerate(np.eye(9)*step):
        plus=model(xyz+e.reshape(3,3));minus=model(xyz-e.reshape(3,3))
        np.testing.assert_allclose(p.gradient[:,:,i],(plus.matrix-minus.matrix)/(2*step)*BOHR_TO_ANGSTROM,atol=2e-10)
        np.testing.assert_allclose(p.hessian[:,:,:,i],(plus.gradient-minus.gradient)/(2*step)*BOHR_TO_ANGSTROM,atol=2e-9)


def test_multistate_exchange_limits_and_invalid_powers():
    states=(ValenceConnectivity(4,((0,1),)),ValenceConnectivity(4,((0,2),)),ValenceConnectivity(4,((0,3),)))
    refs={(0,1):1.1,(0,2):1.2,(0,3):1.3};powers={p:4. for p in refs}
    amp=np.ones((3,3))*.03;np.fill_diagonal(amp,0.)
    model=InversePowerValenceExchangeCoupling(states,amp,refs,powers)
    xyz=np.array([[0.,0,0],[1e6,0,0],[0,1e6,0],[0,0,1e6]])
    assert np.max(abs(model(xyz).matrix))<1e-40
    with pytest.raises(ValueError):InversePowerValenceExchangeCoupling(states,amp,refs,{p:-1. for p in refs})
