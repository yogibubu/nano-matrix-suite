"""Native HDCPT2 must reproduce the established tensor-based scalar formula."""
from itertools import permutations
from pathlib import Path
import socket,sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))


@pytest.mark.skipif(socket.gethostname()!='oracle.sns.it',reason='Numerical kernel control runs only on Oracle')
@pytest.mark.parametrize('metric',[False,True])
@pytest.mark.parametrize('gap',[0.,.04])
def test_native_hdc_energies_match_tensor_reference_at_and_near_fermi_resonance(metric,gap):
    from matrix_gf.harmonic import CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field,_quartic_expectation,_cubic_couplings
    from matrix_vpt2_vci.hdcpt2 import _hybrid_cubic_term
    from native_hdc_state_energy import native_hdc_state_energies
    w=np.array([700.,1000.,1700.+gap]);f3=np.zeros((3,)*3);f4=np.zeros((3,)*4)
    for ix in set(permutations((0,1,2))):f3[ix]=40.
    f3[0,0,0]=20.;f4[0,0,0,0]=5.
    g1=np.zeros_like(f3);g2=np.zeros_like(f4)
    if metric:g1[0,1,2]=g1[1,0,2]=.2;g2[0,0,1,1]=.3;g2[1,1,0,0]=.1
    scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),f3/CM_PER_HARTREE,f4/CM_PER_HARTREE,
        np.diag(w/scale),g1/scale,g2/scale,3.,quartic_coverage='complete')
    modal=_modalize_sonic_field(field);omega,_,c,q,k1,k2=modal
    states=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,0],[2,0,0],[0,2,0],[0,0,2],[2,1,0],[3,0,0]],np.int64)
    actual,report=native_hdc_state_energies(field,states,modalized=modal)
    expected=[]
    for state in states:
        energy=float(omega@(state+.5))+_quartic_expectation(tuple(state),q,k2,3.,0.)
        for other,coupling in _cubic_couplings(tuple(state),c,k1,0.).items():
            if other==tuple(state) or abs(coupling)<1e-14:continue
            gap=float(omega@(state-np.asarray(other)))
            if abs(gap)<=1e-8:gap=0.
            energy+=_hybrid_cubic_term(abs(coupling),gap,1.,5e5)
        expected.append(energy)
    np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=1e-12)
    assert report['variational_mixing'] is False and report['occupation_polynomial_fit'] is False
