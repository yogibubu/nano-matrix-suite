"""Independent finite number sums and standard/common full FC/HT controls."""
import numpy as np
import pytest
from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM, CM_PER_HARTREE
from matrix_trinity.gaussian_partial_trace import gaussian_vacuum_operator_trace_batch
from matrix_trinity import common_quadratic_correlation, common_quadratic_operator_correlation
from matrix_trinity.common_quadratic_modes import common_chart_states_from_harmonic, joint_quadratic_modes
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, orient_harmonic_model
from matrix_trinity.vibronic_td import harmonic_vibronic_correlation


def test_linear_bargmann_bank_against_explicit_number_sum():
    g=np.zeros(100);g[0]=np.exp(-.4)
    for n in range(1,len(g)):
        g[n]=(.3*g[n-1]+(.2*np.sqrt(n-1)*g[n-2] if n>1 else 0.))/np.sqrt(n)
    constants=np.array([.2+.3j,-.1j]);linear=np.array([[.4j],[.6]])
    amplitude=constants[:,None]*g
    amplitude[:,1:]+=linear*np.sqrt(np.arange(1,len(g)))[None,:]*g[None,:-1]
    z=np.array([[1.],[np.exp(-.7j)],[.4j]])
    actual=gaussian_vacuum_operator_trace_batch(np.array([[.2]]),np.array([.3]),-.4,z,constants,linear)
    expected=np.einsum('an,bn,tn->tab',amplitude,amplitude.conj(),z**np.arange(len(g))[None,:])
    np.testing.assert_allclose(actual['operator_kernel'],expected,atol=2e-14,rtol=2e-13)


@pytest.mark.parametrize('kind',['absorption','emission'])
@pytest.mark.parametrize('nonorthogonal',[False,True])
def test_common_fcht_components_match_standard(kind,nonorthogonal):
    j=np.array([[.96,-.28,0.],[.28,.96,0.],[0.,0.,1.]])
    if nonorthogonal:
        j=np.diag([1.2,.8,1.1])@j
    model=HarmonicVibronicModel([620.,1130.,1870.],[530.,1290.,1690.],j,
        [1.1,-.7,.3],23000.,[.2+.1j,-.1j,.03],
        [[.02,.04j,-.01],[.01j,.03,.02],[.04,0.,.01j]])
    times=np.arange(31)*.7
    standard=harmonic_vibronic_correlation(model,times,kind=kind,operator='FCHT',workers=1)
    oriented,_=orient_harmonic_model(model,kind)
    states=common_chart_states_from_harmonic(oriented,coordinate_identity='test-FCHT')
    frame=joint_quadratic_modes(states,origin=.5*(states[0].reference_esalc+states[1].reference_esalc))
    omega=HESSIAN_EIGENVALUE_TO_CM*np.sqrt(np.diag(frame.states[0].force_constants_hartree))
    gradient=oriented.transition_gradient_dimensionless_au*np.sqrt(oriented.initial_frequencies_cm)[None,:]
    gradient*=np.sqrt(CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
    actual=common_quadratic_operator_correlation(*frame.states,omega,times,
        electronic_gap_cm=oriented.electronic_gap_cm,transition_dipole_au=oriented.transition_dipole_au,
        transition_gradient_au=gradient@frame.transform,
        transition_reference=np.linalg.solve(frame.transform,-frame.origin),kind=kind)
    fc=common_quadratic_correlation(*frame.states,omega,times,electronic_gap_cm=oriented.electronic_gap_cm)['correlation']
    if kind=='emission':
        fc=fc.conj()
    np.testing.assert_allclose(actual['components']['FC'],fc*np.vdot(oriented.transition_dipole_au,oriented.transition_dipole_au).real,atol=3e-12,rtol=3e-10)
    for key in ('FC','HT','interference'):
        np.testing.assert_allclose(actual['components'][key],standard['components'][key],atol=3e-12,rtol=3e-10)
    np.testing.assert_allclose(actual['correlation'],standard['correlation'],atol=3e-12,rtol=3e-10)
