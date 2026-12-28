"""Protect the existing complete-reference algebraic production route."""
import numpy as np
import pytest
from matrix_pdvci import ContractedModeBasis,ProductOperator
from matrix_pdvci.algebraic import PDVCI
from matrix_pdvci.product_algebraic import product_reference_with_accurate_modes
from matrix_pdvci.reduced_internal import solve_reduced_pdvci


def reference_problem():
    levels=np.array([0.,800.,1500.,2300.])
    h=np.diag(levels)+np.array([[0.,3.,5.,0.],[3.,0.,0.,7.],[5.,0.,0.,2.],[0.,7.,2.,0.]])
    mu=np.array([[.2,.7,-.1,.3],[.7,-.2,.4,0.],[-.1,.4,.1,.2],[.3,0.,.2,.3]])
    mode=ContractedModeBasis('control','finite-modal-reference',levels,2,4,4,
        {'identity':np.eye(4),'coupling':h-np.diag(levels),'mu':mu})
    reference=product_reference_with_accurate_modes((),(mode,),((1.,((0,'coupling'),),()),),(),
        properties={'mu':(((1.,((0,'mu'),),()),),(),())})
    return reference,mode,h,mu


def test_promotions_reuse_the_complete_reference_and_cancel_internally():
    reference,mode,h,mu=reference_problem()
    before={key:value.copy() for key,value in reference.generator_first.coefficients.items()}
    solver=PDVCI(reference,((0,),(1,)))
    initial=solver.solve(roots=2,targeted=True,guard_roots=0,matrix_free=False)
    solver.promote(((2,),(3,)))
    final=solver.solve(roots=2,targeted=True,guard_roots=0,matrix_free=False)
    exact,u=np.linalg.eigh(h)
    np.testing.assert_allclose(final.energies_cm,exact[:2],atol=1e-9)
    np.testing.assert_allclose(abs(final.transition_moments('mu'))**2,abs(u[:,:2].T@mu@u[:,:2])**2,atol=1e-10)
    assert solver.reference is reference
    assert final.diagnostics['reference_builds']==1
    assert final.diagnostics['external_state_sums']==0
    assert initial.diagnostics['coefficient_reference_signature']==final.diagnostics['coefficient_reference_signature']
    for key,value in before.items():np.testing.assert_array_equal(reference.generator_first.coefficients[key],value)


def test_only_explicit_contacts_are_reversed_in_the_saved_reference():
    reference, _, _, _ = reference_problem()
    states = tuple((i,) for i in range(4))
    baseline_solver = PDVCI(reference, states, promoted_contact_pairs=())
    baseline = baseline_solver.solve(roots=len(states))
    h = [p.matrix(states).toarray() for p in reference.transformed.components]
    mu = [p.matrix(states).toarray() for p in reference.properties['mu'].components]
    energies, vectors = np.linalg.eigh(sum(h))
    np.testing.assert_allclose(baseline.energies_cm, energies, atol=1e-10)
    np.testing.assert_allclose(abs(baseline.transition_moments('mu'))**2,
                               abs(vectors.conj().T @ sum(mu) @ vectors)**2, atol=1e-12)

    promoted = PDVCI(reference, states, promoted_contact_pairs=(((1,), (0,)),))
    result = promoted.solve(roots=len(states))
    pair = np.zeros((4, 4))
    pair[0, 1] = pair[1, 0] = 1
    first = reference.generator_first.matrix(states).toarray() * pair
    second = reference.generator_second.matrix(states).toarray() * pair

    def undo_contact(grades):
        zero, one, two = grades
        first_order = first @ zero - zero @ first
        return (zero + one + two + first_order + first @ one - one @ first
                + second @ zero - zero @ second
                + (first @ first_order - first_order @ first) / 2)

    energies, vectors = np.linalg.eigh(undo_contact(h))
    assert abs(result.hamiltonian_grades[1][0, 1] - baseline.hamiltonian_grades[1][0, 1]) > 1.
    assert result.hamiltonian_grades[1][0, 2] == baseline.hamiltonian_grades[1][0, 2]
    np.testing.assert_allclose(result.energies_cm, energies, atol=1e-10)
    np.testing.assert_allclose(abs(result.transition_moments('mu'))**2,
                               abs(vectors.conj().T @ undo_contact(mu) @ vectors)**2, atol=1e-12)
    assert result.diagnostics['explicit_promoted_contact_count'] == 1
    assert result.diagnostics['external_state_sums'] == 0
    assert result.diagnostics['coefficient_reference_signature'] == baseline.diagnostics['coefficient_reference_signature']
    with pytest.raises(ValueError, match='distinct selected products'):
        PDVCI(reference, states, promoted_contact_pairs=(((0,), (5,)),))


def test_energy_only_output_preserves_saved_property_and_full_moments():
    reference,mode,h,mu=reference_problem()
    solver=PDVCI(reference,((0,),(1,)))
    full=solver.solve(roots=2,targeted=True,guard_roots=0,matrix_free=False)
    energy=solver.solve(roots=2,targeted=True,guard_roots=0,matrix_free=False,property_names=())
    again=solver.solve(roots=2,targeted=True,guard_roots=0,matrix_free=False)
    assert not energy.property_grades and 'mu' in reference.properties
    np.testing.assert_allclose(energy.energies_cm,full.energies_cm,atol=1e-10)
    np.testing.assert_allclose(abs(again.transition_moments('mu'))**2,abs(full.transition_moments('mu'))**2,atol=1e-12)


def test_reduced_production_requires_the_complete_reference():
    reference,mode,h,mu=reference_problem()
    with pytest.raises(ValueError,match='COMPLETE algebraic reference'):
        solve_reduced_pdvci(ProductOperator((mode,),()),((0,),(1,)),((0,),(1,)))


def test_stretch_protection_preserves_vpt2_on_every_promotion_and_replay(tmp_path):
    from matrix_pdvci.algebraic import (algebraic_vp2td_reference, coordinate_terms,
        GradedBosonOperator, BosonPolynomial, protect_diagonal_stretches)
    from matrix_pdvci.vp2td_input import save_reference, load_reference
    zero = BosonPolynomial.zero(1)
    ref = algebraic_vp2td_reference((3000.,),
        coordinate_terms(1, ((-100., ((0, 'q_q_q'),)),)),
        coordinate_terms(1, ((12., ((0, 'q_q_q_q'),)),)),
        properties={'mu': GradedBosonOperator(coordinate_terms(1, ((1., ((0, 'q'),)),)), zero, zero)},
        compact_preparation=False)
    protected = protect_diagonal_stretches(ref, (0,))
    assert protected.transformed is ref.transformed
    assert not protected.generator_first.coefficients
    assert not protected.generator_second.coefficients
    solver = PDVCI(protected, ((0,), (1,)))
    before = solver.solve(roots=2, matrix_free=False)
    # Independent oscillator perturbation result for a*q^3+b*q^4:
    # nu = w + 3*b - 15*a^2/(2*w), with q=(a+a^dagger)/sqrt(2).
    assert before.energies_cm[1]-before.energies_cm[0] == pytest.approx(3011., abs=1e-9)
    solver.promote(tuple((i,) for i in range(2, 9)))
    after = solver.solve(roots=2, matrix_free=False)
    np.testing.assert_allclose(after.energies_cm, before.energies_cm, atol=1e-10)
    np.testing.assert_allclose(abs(after.transition_moments('mu'))**2,
                               abs(before.transition_moments('mu'))**2, atol=1e-12)
    save_reference(tmp_path/'protected.npz', protected)
    loaded, _ = load_reference(tmp_path/'protected.npz', use_native=False)
    assert loaded.protected_stretch_modes == (0,)
    np.testing.assert_allclose(PDVCI(loaded, solver.states).solve(roots=2, matrix_free=False).energies_cm,
                               before.energies_cm, atol=1e-10)
    assert protect_diagonal_stretches(protected, (0,)) is protected


def test_stretch_protection_keeps_mixed_couplings_promotable():
    from matrix_pdvci.algebraic import algebraic_vp2td_reference, coordinate_terms, protect_diagonal_stretches
    ref = algebraic_vp2td_reference((3000., 900.),
        coordinate_terms(2, ((-100., ((0, 'q_q_q'),)), (20., ((0, 'q_q'), (1, 'q'))))),
        coordinate_terms(2, ((12., ((0, 'q_q_q_q'),)),)), compact_preparation=False)
    protected = protect_diagonal_stretches(ref, (0,))
    assert protected.transformed is ref.transformed
    assert protected.generator_first.coefficients
    for a,b in protected.generator_first.coefficients:
        assert {i for i in range(2) if a[i] or b[i]} != {0}
    solver = PDVCI(protected, ((0,0), (1,0)))
    solver.promote(((0,1), (1,1)))
    assert solver.solve(roots=2, matrix_free=False).diagnostics['bulk_external_state_sums'] == 0


def test_mixed_lam_stretch_protection_is_not_a_lam_coupling_filter(tmp_path):
    from matrix_pdvci.mixed_algebraic import matrix_coordinate_terms, mixed_vp2td_reference
    from matrix_pdvci.algebraic import GradedBosonOperator, protect_diagonal_stretches, _forward
    from matrix_pdvci.vp2td_input import save_reference, load_reference
    eye=np.eye(2);off=np.array([[0.,1.],[1.,0.]])
    first=matrix_coordinate_terms(1,2,((-100.*eye+np.diag([1.,-1.]),((0,'q_q_q'),)),(2.*off,((0,'q'),))))
    second=matrix_coordinate_terms(1,2,((12.*eye,((0,'q_q_q_q'),)),))
    zero=matrix_coordinate_terms(1,2,())
    mu=matrix_coordinate_terms(1,2,((eye,((0,'q'),)),(.1*off,())))
    ref=mixed_vp2td_reference((3000.,),(0.,400.),first,second,
        properties={'mu':GradedBosonOperator(mu,zero,zero)})
    protected=protect_diagonal_stretches(ref,(0,))
    assert protected.transformed is ref.transformed
    # Pure stretching generators vanish, but LAM-changing couplings survive.
    assert any(abs(v[0,1])>0 for v in protected.generator_first.coefficients.values())
    for poly in (protected.generator_first,protected.generator_second):
        for value in poly.coefficients.values():
            assert abs(np.trace(value)) < 1e-10
    # The partially dressed frame and retained generators reconstruct the
    # ORIGINAL complete normal form through the same perturbative grades.
    roundtrip=_forward(protected.bare,protected.generator_first,protected.generator_second)
    for actual,expected in zip(roundtrip.components,ref.transformed.components):
        difference=actual-expected
        assert max((np.max(abs(v)) for v in difference.coefficients.values()),default=0.)<1e-9
    moment_roundtrip=_forward(protected.bare_properties['mu'],protected.generator_first,protected.generator_second)
    for actual,expected in zip(moment_roundtrip.components,ref.properties['mu'].components):
        difference=actual-expected
        assert max((np.max(abs(v)) for v in difference.coefficients.values()),default=0.)<1e-9
    solver=PDVCI(ref,((0,0),(0,1)),protected_stretch_modes=(0,))
    solver.promote(((1,0),(1,1)))
    result=solver.solve(roots=2,matrix_free=False)
    assert result.diagnostics['protected_stretch_modes']==(0,)
    save_reference(tmp_path/'mixed.npz',solver.reference)
    loaded,_=load_reference(tmp_path/'mixed.npz',use_native=False)
    replay=PDVCI(loaded,solver.states).solve(roots=2,matrix_free=False)
    np.testing.assert_allclose(replay.energies_cm,result.energies_cm,atol=1e-9)
    np.testing.assert_allclose(abs(replay.transition_moments('mu'))**2,
                               abs(result.transition_moments('mu'))**2,atol=1e-12)


def test_product_dvr_powers_reuse_primitive_integrals():
    from matrix_pdvci.product_algebraic import product_coordinate_terms
    reference,mode,h,mu=reference_problem()
    from dataclasses import replace
    q=np.array([[0.,1.,0.,0.],[1.,0.,2.,0.],[0.,2.,0.,3.],[0.,0.,3.,0.]])
    cubic=q@q@q+np.eye(4)
    mode=replace(mode,operators={**mode.operators,'q':q,'q3':cubic})
    poly=product_coordinate_terms((),(mode,),((1.,((0,'q_q_q'),),()),))
    np.testing.assert_array_equal(next(iter(poly.coefficients.values())),cubic)


def test_factorized_lam_reference_protects_pure_stretch_generators(tmp_path):
    from matrix_pdvci.algebraic import protect_diagonal_stretches,_forward
    from matrix_pdvci.vp2td_input import save_reference,load_reference
    _,mode,_,_=reference_problem()
    reference=product_reference_with_accurate_modes((3000.,),(mode,),
        ((-100.,(),((0,'q_q_q'),)),(2.,((0,'mu'),),((0,'q'),))),
        ((12.,(),((0,'q_q_q_q'),)),),properties={'mu':(((1.,(),((0,'q'),)),),(),())})
    protected=protect_diagonal_stretches(reference,(0,))
    assert protected.transformed is reference.transformed
    for poly in (protected.generator_first,protected.generator_second):
        for (a,b,axes),value in poly.coefficients.items():
            if any(a) or any(b):assert abs(np.trace(value))<1e-9
    restored=_forward(protected.bare,protected.generator_first,protected.generator_second)
    states=((0,0),(0,1),(1,0),(1,1))
    for actual,expected in zip(restored.components,reference.transformed.components):
        np.testing.assert_allclose(actual.matrix(states).toarray(),expected.matrix(states).toarray(),atol=1e-8)
    save_reference(tmp_path/'factorized.npz',protected)
    loaded,_=load_reference(tmp_path/'factorized.npz',use_native=False)
    assert loaded.protected_stretch_modes==(0,)
