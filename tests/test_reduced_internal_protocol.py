"""Reduced native catalog and one-mode perturbative invariants."""
import numpy as np
import pytest
from matrix_zaff.incremental import InternalCoordinate, IncrementalPotential, IncrementalTerm
from matrix_zaff.reduced_internal import reduced_internal_catalog,plan_reduced_acquisition,fit_reduced_internal
from matrix_pdvci.reduced_internal import perturbative_stretch_mode,solve_reduced_pdvci
from matrix_pdvci import ProductOperator,ProductTerm


def axes():
    return tuple(InternalCoordinate(str(i),'inverse_distance',1.,(.7,1.4),4,switch=(1.5,2.5)) for i in range(2))+(InternalCoordinate('a','cosine_angle',2.,(1.4,2.6),4),)


def test_catalog_is_chemical_and_excludes_three_index_quartics():
    c=reduced_internal_catalog(axes(),['bond','bond','angle'],[(0,1),(0,2),(1,0,2)],permutation_generators=((1,0,2),))
    assert c.geminal_triples==((0,1,2),)
    assert all(len(t)<=2 or t==((0,0),(1,0),(2,0)) for t in c.terms)
    assert ((0,0),(1,0)) in c.terms
    remote=reduced_internal_catalog(axes(),['bond','bond','angle'],[(0,1),(3,4),(5,6,7)])
    assert not remote.near_pairs and not remote.geminal_triples
    assert ((0,0),(1,0)) in remote.terms
    assert ((0,1),(1,0)) not in remote.terms


def test_harmonically_coupled_baseline_retains_only_diagonals_and_all_quadratic_pairs():
    full=reduced_internal_catalog(axes(),['bond','bond','angle'],[(0,1),(0,2),(1,0,2)])
    baseline=reduced_internal_catalog(axes(),['bond','bond','angle'],[(0,1),(0,2),(1,0,2)],coupling_level='harmonic')
    assert set(baseline.terms)<set(full.terms)
    assert all(len(t)==1 or (len(t)==2 and all(k==0 for i,k in t)) for t in baseline.terms)
    for pair in (((0,0),(1,0)),((0,0),(2,0)),((1,0),(2,0))):assert pair in baseline.terms
    assert len(baseline.equivalence_keys)<len(full.equivalence_keys)


def test_energy_gradient_rank_plan_recovers_independent_field_and_shared_coefficients():
    c=reduced_internal_catalog(axes(),['bond','bond','angle'],[(0,1),(0,2),(1,0,2)],permutation_generators=((1,0,2),))
    p=plan_reduced_acquisition(c,[.02,.02,.025])
    coefficients={key:(i+1)*.001 for i,key in enumerate(c.equivalence_keys)}
    from matrix_zaff.incremental import _canonical
    truth=IncrementalPotential(c.coordinates,3.,[IncrementalTerm(w,coefficients[_canonical(w,c.permutations)]) for w in c.terms],permutations=c.permutations)
    fit,report=fit_reduced_internal(c,p,[truth.energy(q) for q in p['points']],
        [truth.gradient(q) for q in p['points']],energy_reference=3.,source_sha256='a'*64)
    assert report['rank']==len(coefficients)
    for q in [[1.012,.986,2.012],[.98,1.022,1.98]]:
        assert fit.energy(q)==pytest.approx(truth.energy(q),abs=2e-12)
        np.testing.assert_allclose(fit.gradient(q),truth.gradient(q),atol=2e-10)


def test_morse_diagonal_vpt2_levels_and_operator_hermiticity():
    de=.2;alpha=1.2;mass=1700.;k=1/mass
    mode=perturbative_stretch_mode(2*de*alpha**2,-6*de*alpha**3,14*de*alpha**4,k,label='R',retained=6)
    omega=np.sqrt(2*de*alpha**2/mass)
    n=np.arange(6)+.5
    # Constant ground correction is physically irrelevant; Morse spacings exact through VPT2.
    expected=(omega*n-alpha**2/(2*mass)*n*n)*219474.6313705
    np.testing.assert_allclose(mode.energies_cm-mode.energies_cm[0],expected-expected[0],atol=2e-10)
    assert mode.metadata['diagonal_promotion_permitted'] is False
    for name,o in mode.operators.items():
        if name in {'q','q2','q3','q4','p','p_q_p','p_q1_p'}:
            np.testing.assert_allclose(o,o.conj().T,atol=2e-10)
    illegal=ProductOperator((mode,),(ProductTerm(1.,((0,'q3'),)),))
    with pytest.raises(ValueError,match='cannot be promoted'):
        solve_reduced_pdvci(illegal,((0,),(1,)),((0,),(1,)))


def test_operator_products_collect_only_declared_perturbative_orders():
    from matrix_pdvci.reduced_internal import graded_product_terms
    m=perturbative_stretch_mode(.5,-1.,3.,1/1700,label='R',retained=4)
    modes=(m,m)
    terms=graded_product_terms(1.,((0,'q2'),(1,'q2')),modes,0)
    assert len(terms)==1
    assert terms[0].factors==((0,'q2_order0'),(1,'q2_order0'))
    terms=graded_product_terms(1.,((0,'q'),(1,'q')),modes,2)
    assert len(terms)==6
    assert all(sum(int(name[-1]) for _,name in t.factors)<=2 for t in terms)


def test_diagonal_curvilinear_kinetic_quartic_stays_first_order():
    # <1|p q^2 p|1>-<0|p q^2 p|0>=1 for unit oscillator coordinates.
    # The second derivative of G enters as G'' p q^2 p / 4.
    k2=1.e-5
    mode=perturbative_stretch_mode(.5,0.,0.,1/1700.,label='local',retained=4,
        kinetic_second_hartree=k2)
    expected=np.sqrt(.5/1700.)*219474.6313705+.25*k2*219474.6313705
    assert mode.energies_cm[1]-mode.energies_cm[0]==pytest.approx(expected,abs=1e-9)


def test_pruned_dvr_preserves_primitive_vectors_and_ordered_integrals():
    from matrix_pdvci import contracted_dvr_mode
    q=np.linspace(-2,2,21);dx=q[1]-q[0]
    kinetic=(np.diag(np.full(21,2.))-np.diag(np.ones(20),1)-np.diag(np.ones(20),-1))/dx**2
    m=contracted_dvr_mode(q,kinetic,q*q,label='bend',active_size=2,virtual_size=4,store_primitive_vectors=True)
    u=np.array(m.metadata['primitive_vectors'])
    np.testing.assert_allclose(u.T@u,np.eye(4),atol=1e-12)
    np.testing.assert_allclose((kinetic+np.diag(q*q))@u,u*m.energies_cm,atol=1e-11)
    np.testing.assert_allclose(m.operators['q2'],u.T@((q*q)[:,None]*u),atol=1e-12)


def test_versioned_keymaker_reduced_protocol_is_registered_and_plans_without_source_calls():
    from dataclasses import asdict
    from matrix_architect.reduced_internal_protocol import run_reduced_internal_protocol
    from matrix_core.protocol_library import load_keymaker_protocol_library
    protocol=load_keymaker_protocol_library().resolve_action('prediction_assignment','architect.reduced_internal_zaff')
    assert protocol.protocol_id=='zaff-reduced-internal-pdvci.v1'
    r=run_reduced_internal_protocol(dict(schema='matrix.architect.reduced_internal_request.v1',
        coordinates=[asdict(c) for c in axes()],primitive_kinds=['bond','bond','angle'],
        primitive_atoms=[(0,1),(0,2),(1,0,2)],steps=[.01,.01,.01],maximum_points=48,
        permutation_generators=[(1,0,2)]))
    assert r['status']=='planned'
    assert r['diagonal_stretch_treatment']=='one-dimensional VPT2; no variational promotion'
    assert r['harmonic_anharmonic_baseline']['required']
    assert r['harmonic_anharmonic_baseline']['kinetic_quadratic_couplings']
    assert not r['harmonic_anharmonic_baseline']['fitted_or_solved']
    inventory=r['potential_coefficient_inventory']
    assert inventory['coefficients']==len(reduced_internal_catalog(
        axes(),['bond','bond','angle'],[(0,1),(0,2),(1,0,2)],
        permutation_generators=((1,0,2),)).equivalence_keys)
    assert not inventory['product_count_used_for_field_selection']
    assert 'no chemical potential filter' in r['required_kinetic_policy']


def test_sparse_bridge_keeps_far_harmonic_terms_without_spurious_anharmonicity():
    from matrix_pdvci.reduced_internal import reduced_potential_terms
    a=axes()[:2]
    model=IncrementalPotential(a,0.,[IncrementalTerm(((0,0),(1,0)),.1)],
        provenance=dict(near_pairs=[],geminal_triples=[]))
    mode=perturbative_stretch_mode(.5,-1.,3.,1/1700,label='R',retained=4)
    terms=reduced_potential_terms(model,(mode,mode))
    assert terms
    assert all(all(name.startswith('q1_') for _,name in t.factors) for t in terms)
    assert all(len(t.factors)==2 for t in terms)
