import numpy as np

from matrix_trinity import (SAMVPT2Field, complete_continuous_hdc_normal_form,
    sam_continuous_hdc_polynomial_energy, solve_sam_hdcpt2)


def test_fermi_crossing_is_continuous_and_retains_the_avoided_crossing():
    v = np.array([[0., 7.], [7., 0.]])
    q = np.zeros((2,2))
    center = complete_continuous_hdc_normal_form([100.,100.], v, q,
                                                regularization_width_cm=20.)
    np.testing.assert_allclose(center.energies_cm, [93.,107.], atol=1e-12)
    for delta in [-1e-6, 1e-6]:
        r = complete_continuous_hdc_normal_form([100.,100.+delta],v,q,
                                               regularization_width_cm=20.)
        assert np.linalg.norm(r.hamiltonian_cm-center.hamiltonian_cm) < 2e-6
        assert max(abs(r.energies_cm-center.energies_cm)) < 2e-6


def test_collective_degeneracy_covariance_and_operator_closure():
    h0 = np.array([0.,0.,3.])
    v = np.array([[0.,.1j,.4],[-.1j,0.,.7],[.4,.7,0.]])
    q = np.diag([.1,-.2,.03])
    rotation = np.array([[1,1j,0],[1j,1,0],[0,0,np.sqrt(2)]])/np.sqrt(2)
    a = complete_continuous_hdc_normal_form(h0,v,q,regularization_width_cm=.8)
    b = complete_continuous_hdc_normal_form(h0,rotation.conj().T@v@rotation,
                rotation.conj().T@q@rotation,regularization_width_cm=.8)
    np.testing.assert_allclose(b.hamiltonian_cm,rotation.conj().T@a.hamiltonian_cm@rotation,atol=1e-12)
    np.testing.assert_allclose(a.energies_cm,b.energies_cm,atol=1e-12)
    op = np.array([[1.,.2j,.3],[-.2j,2.,.1],[.3,.1,4.]])
    transformed = a.eigenvectors.conj().T@op@a.eigenvectors
    np.testing.assert_allclose(transformed.conj().T,transformed,atol=1e-12)
    np.testing.assert_allclose(np.sum(abs(transformed[:,0])**2),
            (a.eigenvectors[:,0].conj()@op@op@a.eigenvectors[:,0]).real,atol=1e-12)


def test_second_order_contact_identity_with_retained_interactions():
    e = np.array([0.,1.,3.])
    v = np.array([[0.,.4,.2],[.4,0.,.3],[.2,.3,0.]])
    q = np.array([[.2,.1,0.],[.1,-.1,.2],[0.,.2,-.3]])
    errors=[]
    for scale in [.08,.04,.02]:
        r=complete_continuous_hdc_normal_form(e,scale*v,scale**2*q,
                                             regularization_width_cm=.7)
        errors.append(np.linalg.norm(r.hamiltonian_cm-(np.diag(e)+scale*v+scale**2*q)))
    assert min(np.array(errors[:-1])/errors[1:]) > 6.5


def test_geometry_and_method_homotopy_has_no_resonance_selection():
    def matrix(t):
        v=np.array([[0.,t*.7,.2],[t*.7,0.,.3],[.2,.3,0.]])
        q=np.diag([.1*t,.05,-.2*t])
        return complete_continuous_hdc_normal_form([0.,t,2.],v,q,
                    regularization_width_cm=.6).hamiltonian_cm
    for center in [-.6,0.,.6]:
        a=matrix(center)
        errors=[np.linalg.norm(matrix(center+h)+matrix(center-h)-2*a)
                for h in [.002,.001]]
        assert errors[0]/errors[1] > 3.9


def test_quadratic_diagonal_and_production_solver_at_fermi_degeneracy():
    from matrix_trinity.curvilinear_vpt2 import (_canonical_cubic_terms,
         _canonical_quartic_terms,_compiled_operator_couplings)
    c=np.zeros((2,)*3);c[0,0,1]=c[0,1,0]=c[1,0,0]=50.
    q=np.zeros((2,)*4);q[0,0,0,0]=-3.;q[1,1,1,1]=2.
    field=SAMVPT2Field([1000.,2000.],c,q)
    m=sam_continuous_hdc_polynomial_energy(field,regularization_width_cm=100.)
    cubic=_canonical_cubic_terms(c,np.zeros_like(c),0.)
    quartic=_canonical_quartic_terms(q,np.zeros_like(q))
    for state in [(3,0),(0,3),(2,2),(3,1)]:
        value=(np.array(state)+.5)@field.frequencies_cm
        value+=_compiled_operator_couplings(state,quartic).get(state,0.).real
        for target,amplitude in _compiled_operator_couplings(state,cubic).items():
            d=float((np.array(state)-target)@field.frequencies_cm)
            if d:
                value+=abs(amplitude)**2*(-np.expm1(-2*(d/100.)**2))/d
        np.testing.assert_allclose(m.energies(np.array([state]))[0],value,atol=1e-9)
    r=solve_sam_hdcpt2(field,maximum_total_quanta=5,
                     formulation='continuous_normal_form',regularization_width_cm=100.)
    assert r.diagnostics['resonance_selection'] is False
    assert r.diagnostics['orthogonality_error'] < 1e-11


def test_joint_vibronic_endpoint_control_and_identical_surface_closure():
    from matrix_trinity import HarmonicVibronicModel, hdc_vibronic_ti
    c = np.full((1, 1, 1), 12.)
    q = np.full((1, 1, 1, 1), 5.)
    field = SAMVPT2Field([500.], c, q)
    model = HarmonicVibronicModel([500.], [500.], np.eye(1), [0.],
                                 20000., [1., .2j, .1], np.zeros((3, 1)))
    actual = hdc_vibronic_ti(model, field, field, final_levels=list(range(7)),
                maximum_total_quanta=6, operator="FC", workers=1,
                formulation="continuous_normal_form", regularization_width_cm=73.)
    expected = np.zeros((7, 3), complex)
    expected[0] = model.transition_dipole_au
    np.testing.assert_allclose(actual["amplitudes"], expected, atol=2e-14)
