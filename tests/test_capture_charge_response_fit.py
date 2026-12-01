import numpy as np
import pytest
from scipy.special import erf
from matrix_zaff.charge_response import (ChargeResponseSite,SplitChargeChannel,GaussianChargeResponseOperator,_incidence_matrix)
from matrix_zaff.mapped_charge_response import MappedSplitChargeResponse,isolated_fragment_channel_biases
from matrix_architect.capture_charge_response_fit import fit_gaussian_response_potentials


@pytest.mark.parametrize('free_reference',[False,True])
def test_inverse_fit_recovers_native_response_and_never_uses_excluded_potentials(free_reference):
    pytest.importorskip('torch')
    q=np.array([.4,-.4,-.3,.3]);ref=np.array([[0.,0.,0.],[1.7,0.,0.],[4.,2.,.3],[4.,3.6,.3]])
    sites=tuple(ChargeResponseSite(v,.6,((i,1.),))for i,v in enumerate(q))
    channels=isolated_fragment_channel_biases(ref,sites,(SplitChargeChannel(0,1,.8,8.),SplitChargeChannel(2,3,1.2,8.)),((0,1),(2,3)))
    native=MappedSplitChargeResponse(tuple(q),(.6,)*4,channels)
    J0=GaussianChargeResponseOperator.compile(ref,sites,backend='direct').dense_matrix.copy()
    J0[:2,2:]=0;J0[2:,:2]=0
    B0=_incidence_matrix(ref,channels)[0];D0=B0.T@J0
    rng=np.random.default_rng(5);J=[];B=[];p=[];y=[]
    for k in range(8):
        xyz=ref.copy();xyz[2:]+=[.3*k,-.15*k,.05*k]
        # The runtime solves the charges; no copy of the fitter's Schur formula generates targets.
        charges=native.evaluate(xyz,np.eye(12)).site_charges
        probes=rng.uniform(-6,6,(30,3));dist=np.linalg.norm(probes[:,None]-xyz[None],axis=-1)
        P=erf(dist/(np.sqrt(2)*.6))/dist
        p.append(P);y.append(P@charges)
        J.append(GaussianChargeResponseOperator.compile(xyz,sites,backend='direct').dense_matrix)
        B.append(_incidence_matrix(xyz,channels)[0])
    args=dict(isolated_probe_blocks=[np.eye(4)],isolated_potentials=[q],charge_constraint_matrix=(np.array([[1.,1.,0.,0.],[0.,0.,1.,1.]])if free_reference else np.eye(4)),
        charge_constraint_values=(np.zeros(2)if free_reference else q),
        initial_charges=(q+np.array([.02,-.02,.01,-.01])if free_reference else q),validation_indices=np.array([6,7]))
    result=fit_gaussian_response_potentials(p,y,J,B,np.repeat(D0[None],8,axis=0),[0,1],**args)
    np.testing.assert_allclose(result[0],q,atol=1.e-8)
    np.testing.assert_allclose(result[1],[.8,1.2],atol=2.e-5)
    assert result[3]['validation']['potential_rms_hartree_per_e']<1.e-8
    poisoned=[v.copy()for v in y];poisoned[6]+=1.;poisoned[7]-=1.
    changed=fit_gaussian_response_potentials(p,poisoned,J,B,np.repeat(D0[None],8,axis=0),[0,1],**args)
    np.testing.assert_allclose(changed[0],result[0],atol=1.e-12)
    np.testing.assert_allclose(changed[1],result[1],atol=1.e-12)
    assert changed[3]['validation']['potential_rms_hartree_per_e']>.99
