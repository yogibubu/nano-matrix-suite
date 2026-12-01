"""Independent energy finite differences for moving off-plane response sites."""
import numpy as np
import pytest
from matrix_zaff.charge_response import ChargeResponseSite, SplitChargeChannel
from matrix_zaff.mapped_charge_response import MappedSplitChargeResponse, isolated_fragment_channel_biases


def site_map(x):
    torch = pytest.importorskip('torch')
    z = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    def mapping(t):
        a = t.reshape(4, 3)
        normal = torch.linalg.cross(a[1]-a[0], a[2]-a[0])
        normal = normal / torch.linalg.vector_norm(normal)
        return torch.cat((t, a[0] + .7*normal, a[0] - .7*normal))
    y = mapping(z).detach().numpy().reshape(-1, 3)
    jac = torch.autograd.functional.jacobian(mapping, z).detach().numpy()
    # Directional Jacobian derivatives are independently differentiated per site component.
    return y, jac, mapping, z


def case(overlap_bias=False):
    x = np.array([[0.,0.,0.],[1.8,0.,0.],[-.5,1.7,0.],[3.,2.,1.4]]).ravel()
    q = (.4,.15,.15,-.2,-.25,-.25)
    sites = tuple(ChargeResponseSite(v,.6,((i,1.),)) for i,v in enumerate(q))
    channels = tuple(SplitChargeChannel(0,j,.8,8.,6,0.,.03*j if overlap_bias else 0.) for j in (1,2,4,5))
    y,jac,_,_ = site_map(x)
    channels = isolated_fragment_channel_biases(y, sites, channels, ((0,1,2,4,5),(3,)))
    model = MappedSplitChargeResponse(q, (.6,)*6, channels)
    return x, model


@pytest.mark.parametrize("overlap_bias",[False,True])
def test_off_plane_map_gradient_and_relaxed_hessian(overlap_bias):
    import torch
    x,model = case(overlap_bias)
    assert any(c.overlap_bias_hartree for c in model.channels)==overlap_bias
    y,jac,mapping,z = site_map(x)
    result = model.evaluate(y,jac)
    step=2.e-5
    def energy(t):
        yy,jj,_,_=site_map(t)
        return model.evaluate(yy,jj).energy_correction_hartree
    numerical=np.array([(energy(x+np.eye(len(x))[i]*step)-energy(x-np.eye(len(x))[i]*step))/(2*step)
                        for i in range(len(x))])
    np.testing.assert_allclose(result.gradient_correction_hartree_per_bohr,numerical,atol=2.e-10,rtol=2.e-5)
    direction=np.random.default_rng(41).normal(size=len(x))*.1
    jacdot=np.array([torch.autograd.functional.hessian(lambda t: mapping(t)[i],z).detach().numpy()@direction
                     for i in range(y.size)])
    product=model.hessian_vector_product(y,jac,direction,jacdot)
    def grad(t):
        yy,jj,_,_=site_map(t)
        return model.evaluate(yy,jj).gradient_correction_hartree_per_bohr
    np.testing.assert_allclose(product,(grad(x+step*direction)-grad(x-step*direction))/(2*step),atol=2.e-9,rtol=3.e-5)
    assert abs(sum(result.site_charges[[0,1,2,4,5]])-.2)<1.e-12
    assert result.site_charges[3]==-.2
    # Moving all atoms translates every site and leaves the response energy unchanged.
    translated=x+np.tile([2.,-.4,.3],4)
    np.testing.assert_allclose(energy(translated),energy(x),atol=1.e-13)
    assert np.linalg.norm(result.gradient_correction_hartree_per_bohr.reshape(-1,3).sum(axis=0))<1.e-12


def test_fragment_biases_do_not_depend_on_partner_position_and_reject_transfer():
    x,model=case(); y,jac,_,_=site_map(x)
    sites=model._runtime.sites
    far=y.copy();far[3]+=[100.,50.,20.]
    channels=isolated_fragment_channel_biases(far,sites,model.channels,((0,1,2,4,5),(3,)))
    assert channels==model.channels
    with pytest.raises(ValueError,match='within their declared fragment'):
        isolated_fragment_channel_biases(y,sites,(SplitChargeChannel(0,3,.8,8.),),((0,1,2,4,5),(3,)))
    with pytest.raises(ValueError,match='complete disjoint'):
        isolated_fragment_channel_biases(y,sites,model.channels,((0,1,2,4),(3,)))
    # No polarization is generated for a single isolated, undeformed reference fragment.
    localsites=tuple(ChargeResponseSite(v,.6,((i,1.),)) for i,v in enumerate((.4,.15,.15,-.25,-.25)))
    localxyz=y[[0,1,2,4,5]]
    localchannels=tuple(SplitChargeChannel(0,i,.8,8.) for i in range(1,5))
    biased=isolated_fragment_channel_biases(localxyz,localsites,localchannels,(tuple(range(5)),))
    local=MappedSplitChargeResponse((.4,.15,.15,-.25,-.25),(.6,)*5,biased)
    response=local.evaluate(localxyz,np.eye(15))
    assert abs(response.energy_correction_hartree)<1.e-14
    np.testing.assert_allclose(response.site_charges,local.reference_charges_e,atol=1.e-12)
