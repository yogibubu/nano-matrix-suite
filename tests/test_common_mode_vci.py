"""Common-mode two-surface VCI: exact product, native PES and PT2 paths."""
from itertools import product

import numpy as np
import pytest

from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_pdvci.operators import ProductTerm
from matrix_trinity import (CommonModeVCI, joint_quadratic_modes,
    common_quadratic_model, solve_common_mode_vci, common_vci_transition_orders)
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState


def surface(omega=(500., 810.), *, coupling=0., metric=None, point=None):
    w = np.asarray(omega)
    f = np.diag((w / HESSIAN_EIGENVALUE_TO_CM)**2)
    f[0, 1] = f[1, 0] = coupling * np.sqrt(f[0, 0]*f[1, 1])
    return ESALCHarmonicState(f, np.eye(2) if metric is None else metric,
        np.zeros(2) if point is None else point, 'qualified-test-chart')


def shared(a=None, b=None, size=5):
    frame = joint_quadratic_modes((surface() if a is None else a,
                                  surface() if b is None else b))
    omega = np.array([500., 810.])
    return CommonModeVCI(frame, omega, modal_sizes=[size, size])


def test_full_quadratic_agrees_with_resident_projection():
    model = shared(b=surface(coupling=.04, metric=np.array([[1.1,.02],[.02,.9]]), point=[.03,-.04]))
    basis = tuple(product(range(4), repeat=2))
    h = model.product_hamiltonian(1, np.asarray(basis))
    old = common_quadratic_model(model.frame.states[1], basis, model.omega,
        frequency_tolerance_cm=10000., mixing_weight_tolerance=.49)
    expected = np.diag(old.reference_energies_cm)
    for i,j,v in (*old.polyad_k_edges, *old.external_k_edges):
        expected[i,j] = expected[j,i] = v
    assert h.full().matrix_cm.toarray() == pytest.approx(expected, abs=1e-10)
    assert np.max(abs(h.quadratic_cm.data)) > 0


def test_same_anharmonic_surface_has_identity_overlaps_and_complex_ht():
    model = shared(size=4)
    basis = tuple(product(range(4),repeat=2))
    h = model.product_hamiltonian(0,basis,
        anharmonic_terms=(ProductTerm(3.,((0,'q4'),)),),
        correction_coordinate_identity=model.frame.states[0].coordinate_identity)
    states = solve_common_mode_vci(h,levels=12)
    overlap = common_vci_transition_orders(states,states)
    assert overlap['strengths'] == pytest.approx(np.eye(12),abs=1e-12)
    op = model.linear_properties([1+2j], [[0,0]], [0,0])[0]
    assert common_vci_transition_orders(states,states,op)['strengths'] == pytest.approx(5*np.eye(12),abs=1e-11)
    assert not overlap['Duschinsky_in_overlap']


def test_native_projection_matches_complete_potential_products_without_double_count():
    original = surface(coupling=.035, metric=np.array([[1.1,.03],[.03,.92]]), point=[.02,-.03])
    model = shared(b=original,size=5)
    inverse = np.linalg.inv(model.frame.transform)
    def native(rows):
        delta = rows-original.reference_esalc
        x = (rows-model.frame.origin) @ inverse.T
        q = x/model.length
        return .5*np.einsum('bi,ij,bj->b',delta,original.force_constants_hartree,delta) + 2*q[:,0]**4/CM_PER_HARTREE
    h = model.native_hamiltonian(1,native,potential_identifier='analytic-test',reference_energy_hartree=0.,
        maximum_total_quanta=3,maximum_harmonic_energy_cm=5000.,quadrature_points=8)
    expected = model.product_hamiltonian(1,h.reference.basis,
        anharmonic_terms=(ProductTerm(2.,((0,'q4'),)),),
        correction_coordinate_identity=model.frame.states[0].coordinate_identity)
    assert h.full().matrix_cm.toarray() == pytest.approx(expected.full().matrix_cm.toarray(),abs=1e-9)
    assert h.reference.matrix_cm.toarray() == pytest.approx(expected.reference.matrix_cm.toarray(),abs=1e-9)


def test_external_pt2_energy_and_transition_convergence():
    errors=[]
    for scale in (.02,.04):
        model = shared(a=surface(coupling=-scale), b=surface(coupling=scale),size=3)
        basis=tuple(product(range(3),repeat=2))
        h=model.product_hamiltonian(0,basis,
            anharmonic_terms=(ProductTerm(.3,((0,'q4'),)),),
            correction_coordinate_identity=model.frame.states[0].coordinate_identity)
        exact=solve_common_mode_vci(h,levels=4)
        perturb=solve_common_mode_vci(h,levels=4,quadratic_treatment='pt2',
            selection=dict(frequency_tolerance_cm=10000.,mixing_weight_tolerance=.49))
        errors.append(np.max(abs(exact.energies_cm-perturb.energies_cm)))
        unit=common_vci_transition_orders(perturb,perturb)
        assert unit['strengths'] == pytest.approx(np.eye(4),abs=1e-10)
    assert 10 < errors[1]/errors[0] < 22


def test_resonances_use_variational_polyads():
    model = shared(a=surface((500.,501.),coupling=-.03),b=surface((500.,501.),coupling=.03),size=3)
    h=model.product_hamiltonian(0,tuple(product(range(3),repeat=2)))
    selection=dict(frequency_tolerance_cm=1e-8,mixing_weight_tolerance=1e-8,max_polyad_states=20)
    with pytest.raises(ValueError,match='resonance'):
        solve_common_mode_vci(h,levels=4,quadratic_treatment='pt2',selection=selection)
    hybrid=solve_common_mode_vci(h,levels=9,quadratic_treatment='hybrid',selection=selection)
    exact=solve_common_mode_vci(h,levels=9)
    assert hybrid.energies_cm == pytest.approx(exact.energies_cm,abs=1e-9)
    assert max(hybrid.diagnostics['polyad_sizes']) > 1


def test_affine_property_transport_and_gauge_guards():
    a=surface(point=[.1,.2]); b=surface((600.,900.),coupling=.05)
    model=shared(a,b,size=3)
    prop=model.linear_properties([2+1j],[[.3+.2j,.5-.1j]],[.2,-.3])[0]
    q=np.array([[.2,.1]])
    # Constant matrix element gives property at the common origin.
    expected=2+1j+np.array([.3+.2j,.5-.1j])@(model.frame.origin-np.array([.2,-.3]))
    assert prop.sparse_matrix(((0,0),)).toarray()[0,0] == pytest.approx(expected)
    assert model.original_coordinates(q)[0] == pytest.approx(model.frame.origin+model.frame.transform@(model.length*q[0]))
    with pytest.raises(ValueError,match='identify'):
        model.product_hamiltonian(0,((0,0),),anharmonic_terms=(ProductTerm(1.,((0,'q4'),)),))
    with pytest.raises(ValueError,match='integer'):
        model.product_hamiltonian(0,[[0.,0.]])
    other=shared(size=4)
    left=solve_common_mode_vci(model.product_hamiltonian(0,((0,0),)),levels=1)
    right=solve_common_mode_vci(other.product_hamiltonian(0,((0,0),)),levels=1)
    with pytest.raises(ValueError,match='same modal'):
        common_vci_transition_orders(left,right)
    with pytest.raises(ValueError,match='property'):
        common_vci_transition_orders(right,right,prop)


def test_native_invalid_complex_potential_rejected():
    model=shared(size=3)
    with pytest.raises(ValueError,match='finite real'):
        model.native_hamiltonian(0,lambda q: np.ones(len(q),complex),
            potential_identifier='bad',reference_energy_hartree=0.,maximum_total_quanta=1,
            maximum_harmonic_energy_cm=2000.,quadrature_points=4)


def test_existing_nonorthogonal_harmonic_model_roundtrip():
    from matrix_trinity import common_chart_states_from_harmonic
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, harmonic_vibronic_from_esalc
    from matrix_trinity.vibronic_variational import harmonic_overlap_matrix
    angle=.24
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    j=rotation@np.diag([1.02,.98])
    original=HarmonicVibronicModel(np.array([500.,810.]),np.array([550.,770.]),j,
        np.array([.2,-.1]),0.,np.zeros(3),np.zeros((3,2)))
    a,b=common_chart_states_from_harmonic(original,coordinate_identity='mass-chart')
    assert b.metric_inverse_amu == pytest.approx(np.linalg.inv(j)@np.linalg.inv(j).T)
    frame=joint_quadratic_modes((a,b))
    recovered=harmonic_vibronic_from_esalc(*frame.states,electronic_gap_cm=0.,transition_dipole_au=np.zeros(3))
    assert recovered.initial_frequencies_cm == pytest.approx(original.initial_frequencies_cm)
    assert recovered.final_frequencies_cm == pytest.approx(original.final_frequencies_cm)
    assert abs(harmonic_overlap_matrix(recovered,[[0,0]],[[0,0]])[0][0,0]) == pytest.approx(
        abs(harmonic_overlap_matrix(original,[[0,0]],[[0,0]])[0][0,0]),abs=1e-12)


def test_native_tensor_projector_reuses_exact_dense_quadrature():
    from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
    def potential(q):
        return 250*q[:,0]**2+405*q[:,1]**2+4*np.expm1(.1*q[:,0])**2+3*q[:,0]*q[:,1]
    kwargs=dict(potential_identifier='complete-nonpolynomial-control',maximum_total_quanta=5,
        maximum_harmonic_energy_cm=6000.,quadrature_points=10)
    dense=build_native_modal_hamiltonian([500.,810.],potential,**kwargs)
    tensor=build_native_modal_hamiltonian([500.,810.],potential,**kwargs,projection_method='tensor')
    np.testing.assert_array_equal(dense.basis,tensor.basis)
    np.testing.assert_allclose(dense.matrix_cm.toarray(),tensor.matrix_cm.toarray(),atol=2e-11,rtol=1e-12)
    assert tensor.diagnostics['projection_method']=='tensor'
    with pytest.raises(ValueError,match='method'):
        build_native_modal_hamiltonian([500.,810.],potential,**kwargs,projection_method='invalid')


def test_common_affine_map_transports_momentum_contravariantly():
    model=shared(a=surface(metric=np.array([[1.2,.1],[.1,.9]])),b=surface(coupling=.04),size=3)
    desired=np.array([[.2+.3j,-.1j]])
    chart=model.frame.transform*model.length
    original=desired@chart.T
    prop=model.linear_properties([0.],[[0.,0.]],[0.,0.],momentum_coefficients_original=original)[0]
    basis=tuple(product(range(3),repeat=2))
    expected=(desired[0,0]*np.kron(model.modes[0].operators['p'],np.eye(3))
              +desired[0,1]*np.kron(np.eye(3),model.modes[1].operators['p']))
    np.testing.assert_allclose(prop.sparse_matrix(basis).toarray(),expected,atol=1e-14)


def test_native_action_only_matches_dense_and_ground_state():
    from scipy.sparse.linalg import eigsh
    from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
    def potential(q):return 250*q[:,0]**2+405*q[:,1]**2+2*np.expm1(.1*q[:,0])**2
    controls=dict(potential_identifier='action-source',maximum_total_quanta=5,
        maximum_harmonic_energy_cm=6000.,quadrature_points=10,projection_method='tensor')
    dense=build_native_modal_hamiltonian([500.,810.],potential,**controls)
    action=build_native_modal_hamiltonian([500.,810.],potential,**controls,action_only=True)
    rng=np.random.default_rng(14);probe=rng.normal(size=(len(action.basis),3))
    np.testing.assert_allclose(action.operator_cm@probe,dense.matrix_cm@probe,atol=2e-11,rtol=1e-12)
    np.testing.assert_allclose(action.operator_cm.matvec(probe[:,[0]]),
                               (dense.matrix_cm@probe[:,[0]]),atol=2e-11,rtol=1e-12)
    energy,_=eigsh(action.operator_cm,k=1,which='SA',tol=1e-12,v0=probe[:,0])
    assert energy[0]==pytest.approx(np.linalg.eigvalsh(dense.matrix_cm.toarray())[0],abs=1e-9)
    assert not action.diagnostics['dense_hamiltonian_constructed']
