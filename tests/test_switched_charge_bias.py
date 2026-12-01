"""Independent variational energies and finite derivatives of switched SQE drive."""
import numpy as np
from scipy.special import erf
from matrix_zaff.charge_response import ChargeResponseSite,SplitChargeChannel,PersistentSplitChargeResponse
from matrix_zaff.mapped_charge_response import isolated_fragment_electronegativity_channels


def test_two_site_transfer_energy_force_hessian_and_separated_limit():
    sites=(ChargeResponseSite(0.,.6,((0,1.),)),ChargeResponseSite(0.,.8,((1,1.),)))
    hard=.7;bias=.13;radius=3.1
    runtime=PersistentSplitChargeResponse(sites,(SplitChargeChannel(0,1,hard,radius,6,0.,bias),),backend='direct')
    x=np.array([[.2,.1,0.],[3.3,1.,-.2]])
    def independent(z):
        distance=np.linalg.norm(z[0]-z[1]);switch=1/(1+(distance/radius)**6)
        curvature=1/(np.sqrt(np.pi)*.6)+1/(np.sqrt(np.pi)*.8)-2*erf(distance/np.sqrt(2*(.6**2+.8**2)))/distance
        return -.5*(switch*bias)**2/(hard+switch**2*curvature)
    result=runtime.solve(x)
    np.testing.assert_allclose(result.energy_correction_hartree,independent(x),atol=1e-15)
    step=2e-5;eye=np.eye(6).reshape(6,2,3)
    numerical=np.array([(independent(x+step*v)-independent(x-step*v))/(2*step)for v in eye])
    np.testing.assert_allclose(result.gradient_correction_hartree_per_bohr,numerical,atol=2e-11)
    direction=np.random.default_rng(9).normal(size=x.shape)*.1
    hv=runtime.hessian_vector_product(x,direction)
    fd=(runtime.solve(x+step*direction).gradient_correction_hartree_per_bohr-runtime.solve(x-step*direction).gradient_correction_hartree_per_bohr)/(2*step)
    np.testing.assert_allclose(hv,fd,atol=1e-10,rtol=1e-6)
    far=x.copy();far[1,0]=1000.
    assert abs(runtime.solve(far).energy_correction_hartree)<1e-30
    assert abs(sum(result.site_charges))<1e-14


def test_isolated_fragment_bias_and_common_chemical_potential_gauge():
    x=np.array([[0.,0.,0.],[1.7,.1,0.],[5.,2.,1.],[6.5,2.,1.]])
    q=(.3,-.3,.2,-.2);sites=tuple(ChargeResponseSite(v,.6,((i,1.),))for i,v in enumerate(q))
    intramolecular=(SplitChargeChannel(0,1,.7,4.),SplitChargeChannel(2,3,.9,4.))
    graph=intramolecular+(SplitChargeChannel(1,2,1.2,3.),)
    a=isolated_fragment_electronegativity_channels(x,sites,graph,((0,1),(2,3)),[.1,.17])
    b=isolated_fragment_electronegativity_channels(x,sites,graph,((0,1),(2,3)),[3.1,3.17])
    np.testing.assert_allclose([c.overlap_bias_hartree for c in a],[c.overlap_bias_hartree for c in b],atol=5e-16)
    assert all(c.reference_bias_hartree==0 for c in a)
    # Removing the other fragment leaves q0 exactly stationary, even with the new bias convention.
    local=isolated_fragment_electronegativity_channels(x[:2],sites[:2],intramolecular[:1],((0,1),),[.1])
    result=PersistentSplitChargeResponse(sites[:2],local,backend='direct').solve(x[:2])
    np.testing.assert_allclose(result.site_charges,q[:2],atol=1e-14)
    np.testing.assert_allclose(result.gradient_correction_hartree_per_bohr,0.,atol=1e-14)
