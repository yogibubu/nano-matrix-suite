import numpy as np
import pytest
from matrix_architect.irc_projection import ClosestIRCCoordinate
from matrix_architect.irc_hessian_refinement import IRCChartJet


def curve(s,nu=0):
    return [np.array([s,.2*s*s]),np.array([1.,.4*s]),np.array([0.,.4]),np.zeros(2)][nu]


def mapping(q):return IRCChartJet(np.asarray(q),np.eye(2),np.zeros((2,2,2)))


@pytest.mark.parametrize('s',[-1.,-.3,0.,.4,1.])
def test_projection_is_constant_on_metric_normal_displacements(s):
    W=np.array([[2.,.3],[.3,1.]])
    p=ClosestIRCCoordinate(curve,np.linspace(-2,2,41),mapping,W)
    t=W@curve(s,1);normal=np.array([-t[1],t[0]]);normal/=np.linalg.norm(normal)
    for z in [-.05,0.,.05]:assert p.coordinate_jet(curve(s)+z*normal)[0]==pytest.approx(s,abs=2e-12)


@pytest.mark.parametrize('q',[[.3,.1],[-.4,.2],[1.,.3]])
def test_implicit_projection_jets_match_finite_differences(q):
    p=ClosestIRCCoordinate(curve,np.linspace(-2,2,41),mapping,np.array([[2.,.3],[.3,1.]]))
    q=np.array(q);step=1e-5;s,g,H=p.coordinate_jet(q);eye=np.eye(2)*step
    fdg=np.array([(p(q+d).value-p(q-d).value)/(2*step) for d in eye])
    fdh=np.column_stack([(p(q+d).gradient_per_bohr-p(q-d).gradient_per_bohr)/(2*step) for d in eye])
    np.testing.assert_allclose(g,fdg,atol=1e-9)
    np.testing.assert_allclose(H,fdh,atol=1e-8)


def test_constant_extension_at_exterior_endpoint():
    p=ClosestIRCCoordinate(curve,np.linspace(-2,2,41),mapping,np.eye(2))
    s,g,h=p.coordinate_jet(np.array([4.,2.]))
    assert s==2.
    assert not np.any(g) and not np.any(h)


def test_invalid_metric_rejected():
    with pytest.raises(ValueError):ClosestIRCCoordinate(curve,[-1.,0.,1.],mapping,np.diag([1.,-1.]))
