from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from boundary_anchored_statistical_tail import boundary_frequencies,continued_energy,monotonicity_certificate


def test_reference_uses_boundary_energy_differences():
    states=np.array([[0],[1],[2]]);e=np.array([0.,90.,170.]);p=np.array([0.,0.,1.])
    w,minimum=boundary_frequencies(states,e,p)
    np.testing.assert_allclose(w,[80.]);np.testing.assert_allclose(minimum,[80.])


def test_tangent_continuation_preserves_low_domain_and_avoids_turnover():
    n=np.arange(101.)[:,None];L=np.array([100.]);X=np.array([[-1.]])
    E=continued_energy(n,L,X,np.array([90.]),900.)
    np.testing.assert_allclose(E[:11],100*n[:11,0]-n[:11,0]**2)
    np.testing.assert_allclose(np.diff(E[10:]),80.)
    assert monotonicity_certificate(L,X,np.array([90.]),900.)['positive_global_gradient_certified']
    assert np.all(np.diff(E)>0)
    assert not monotonicity_certificate(L,X,np.array([90.]),9000.)['positive_global_gradient_certified']


def test_each_mode_uses_its_acquired_boundary_without_a_harmonic_fallback():
    from boundary_anchored_statistical_tail import mode_boundary_frequencies
    states=np.array([[0,0],[1,0],[2,0],[0,1]]);energies=np.array([0.,100.,190.,200.])
    reference,minimum,windows=mode_boundary_frequencies(states,energies,300.,width=20.)
    np.testing.assert_allclose(reference,[90.,200.])
    assert [w['center_cm'] for w in windows]==[190.,200.]
