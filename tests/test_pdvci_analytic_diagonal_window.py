"""A broad intermode resonance window must not variationalize a 1D diagonal."""
import numpy as np
from matrix_pdvci.algebraic import (algebraic_vp2td_reference,coordinate_terms,
    protect_diagonal_stretches,PDVCI)


def test_soft_isolated_diagonal_reproduces_analytic_vpt2_under_promotion():
    w,cubic,quartic=100.,3.,.4
    first=coordinate_terms(1,[(cubic,((0,'q_q_q'),))])
    second=coordinate_terms(1,[(quartic,((0,'q_q_q_q'),))])
    ref=algebraic_vp2td_reference((w,),first,second,resonance_window_cm=200.,
        diagonal_resonance_window_cm=1e-8)
    ref=protect_diagonal_stretches(ref,(0,))
    expected=w+3*quartic-7.5*cubic*cubic/w
    for states in (((0,),(1,)),((0,),(1,),(2,),(3,))):
        result=PDVCI(ref,states,max_states=10).solve(roots=len(states))
        np.testing.assert_allclose(result.energies_cm[1]-result.energies_cm[0],expected,atol=1e-10)
    assert not ref.transformed.first.coefficients


def test_roundoff_coupling_does_not_force_polyad_expansion():
    from matrix_pdvci.algebraic import BosonPolynomial
    first=coordinate_terms(2,[(1e-12,((0,'q'),(1,'q')))])
    ref=algebraic_vp2td_reference((1000.,1000.),first,BosonPolynomial.zero(2),resonance_window_cm=200.)
    states=((0,0),(1,0))
    legacy=PDVCI(ref,states,max_states=10)
    clean=PDVCI(ref,states,max_states=10,resonance_coupling_tolerance_cm=1e-8)
    assert len(legacy.states)==3 and clean.states==states
    np.testing.assert_allclose(clean.solve(roots=2).energies_cm,[1000.,2000.],atol=1e-10)
    # Screening changes mandatory membership, never the saved physical operator.
    assert clean.reference is ref and ref.bare.first.coefficients


def test_weak_near_window_contact_remains_in_analytic_dressing():
    from matrix_pdvci.algebraic import BosonPolynomial
    w=np.array([1000.,1100.]);coupling=1.
    first=coordinate_terms(2,[(coupling,((0,'q'),(1,'q')))])
    ref=algebraic_vp2td_reference(w,first,BosonPolynomial.zero(2),resonance_window_cm=200.,
        resonance_mixing_threshold=.1,resonance_occupation_bound=3)
    assert ref.generator_first.coefficients
    assert not ref.transformed.first.coefficients
    solver=PDVCI(ref,((0,0),(1,0)),max_states=3)
    r=solver.solve(roots=2)
    expected=w[0]+coupling**2*w[1]/(2*(w[0]**2-w[1]**2))
    np.testing.assert_allclose(r.energies_cm[1]-r.energies_cm[0],expected,atol=1e-9)
    assert r.diagnostics['external_state_sums']==0


def test_contact_screen_uses_one_symmetric_bound_for_adjoint_pairs():
    from matrix_pdvci.algebraic import BosonPolynomial,_split_liouvillian
    poly=BosonPolynomial(2,{((2,0),(0,1)):1.,((0,1),(2,0)):1.})
    retained,generator=_split_liouvillian(poly,np.array([500.,900.]),200.,mixing_threshold=.06)
    retained._assert_adjoint();generator._assert_adjoint(-1)
    assert len(retained.coefficients)==2 and not generator.coefficients


def test_unpromoted_reference_ground_and_moments_are_common_across_excited_blocks():
    from matrix_pdvci.algebraic import BosonPolynomial,GradedBosonOperator
    zero=BosonPolynomial.zero(2)
    first=coordinate_terms(2,[(40.,((0,'q'),(1,'q')))])
    mu=GradedBosonOperator(coordinate_terms(2,[(1.,((0,'q'),))]),zero,zero)
    ref=algebraic_vp2td_reference((1000.,1200.),first,zero,properties={'mu':mu},resonance_window_cm=200.)
    saved=[]
    for states in (((0,0),(1,0),(0,1)),((0,0),(1,0),(0,1),(1,1))):
        solver=PDVCI(ref,states,max_states=10,resonance_domain=states,fixed_normal_form_states=((0,0),))
        r=solver.solve(roots=len(states),matrix_free=False)
        e0=sum(p.matrix(((0,0),))[0,0]for p in ref.transformed.components)
        np.testing.assert_allclose(r.energies_cm[0],e0,atol=1e-10)
        saved.append(r.transition_moments('mu',bra_roots=(0,),ket_roots=(1,2)))
    np.testing.assert_allclose(*saved,atol=1e-10)


def test_state_specific_membership_keeps_weak_contacts_in_the_saved_operator():
    from matrix_pdvci.algebraic import BosonPolynomial
    weak=coordinate_terms(2,[(1.,((0,'q'),(1,'q')))])
    ref=algebraic_vp2td_reference((1000.,1100.),weak,BosonPolynomial.zero(2),resonance_window_cm=200.)
    initial=((0,0),(1,0));domain=(*initial,(0,1))
    full=PDVCI(ref,initial,max_states=3,resonance_domain=domain)
    selected=PDVCI(ref,initial,max_states=3,resonance_domain=domain,resonance_membership_threshold=.1)
    assert len(full.states)==3 and selected.states==initial
    assert selected.reference is ref
    # Explicit promotion restores the same finite problem, without new X.
    selected.promote(((0,1),))
    a=selected.solve(roots=3,matrix_free=False);b=full.solve(roots=3,matrix_free=False)
    np.testing.assert_allclose(a.energies_cm,b.energies_cm,atol=1e-10)
    assert a.diagnostics['external_state_sums']==0


def test_same_membership_rule_uses_actual_DVR_level_gaps():
    from matrix_pdvci import harmonic_mode
    from matrix_pdvci.product_algebraic import product_reference_with_accurate_modes
    from matrix_pdvci.mixed_algebraic import mixed_vp2td_reference,MatrixBosonPolynomial
    mode=harmonic_mode(1000.,label='finite',active_size=2,virtual_size=2)
    product=product_reference_with_accurate_modes((1100.,),(mode,),
        ((1.,((0,'q'),),((0,'q'),)),),(),resonance_window_cm=200.)
    matrix=np.array([[0.,1/np.sqrt(2)],[1/np.sqrt(2),0.]])
    first=MatrixBosonPolynomial(1,2,{((1,),(0,)):matrix/np.sqrt(2),((0,),(1,)):matrix/np.sqrt(2)})
    zero=MatrixBosonPolynomial.zero(1,2)
    mixed=mixed_vp2td_reference((1100.,),(0.,1000.),first,zero,resonance_window_cm=200.)
    for ref in (product,mixed):
        states=((0,0),(0,1));domain=(*states,(1,0))
        assert len(ref.resonance_closure(states,allowed_states=domain))==3
        assert ref.resonance_closure(states,allowed_states=domain,mixing_threshold=.1)==states


def test_selection_sees_induced_resonant_coupling_absent_from_bare_field():
    from matrix_pdvci.algebraic import BosonPolynomial
    from matrix_pdvci.algebraic_selection import rank_promotions
    first=coordinate_terms(3,[(10.,((0,'q'),(2,'q'))),(10.,((1,'q'),(2,'q')))])
    ref=algebraic_vp2td_reference((1000.,1100.,2000.),first,BosonPolynomial.zero(3),resonance_window_cm=200.)
    a=(1,0,0);b=(0,1,0)
    assert abs(ref.bare.first.matrix((b,a))[0,1])<1e-12
    assert abs(ref.transformed.second.matrix((b,a))[0,1])>1e-4
    _,diagnostics=rank_promotions(ref,(a,),np.ones((1,1)),ref.energy_values((a,)),(b,),1)
    assert diagnostics['largest_retained_residual_score']>1e-6


def test_targeted_seed_defers_transitive_chains_to_residual_selection():
    from matrix_pdvci.algebraic import BosonPolynomial
    terms={}
    for i,j in ((0,1),(1,2)):
        a=tuple(int(k==i)for k in range(3));b=tuple(int(k==j)for k in range(3))
        terms[a,b]=10.;terms[b,a]=10.
    ref=algebraic_vp2td_reference((1000.,)*3,BosonPolynomial(3,terms),BosonPolynomial.zero(3),resonance_window_cm=200.)
    initial=((0,0,0),(1,0,0));domain=(*initial,(0,1,0),(0,0,1))
    selected=PDVCI(ref,initial,max_states=4,resonance_domain=domain,
        resonance_membership_threshold=.1,resonance_expansion='targeted')
    assert selected.states==(*initial,(0,1,0))
    resumed=PDVCI(ref,selected.states,max_states=4,resonance_domain=domain,
        resonance_membership_threshold=.1,resonance_expansion='targeted',resonance_seed_states=initial)
    assert resumed.states==selected.states
    selected.promote(((0,0,1),))
    full=PDVCI(ref,initial,max_states=4,resonance_domain=domain)
    np.testing.assert_allclose(selected.solve(roots=4,matrix_free=False).energies_cm,
                               full.solve(roots=4,matrix_free=False).energies_cm,atol=1e-10)
