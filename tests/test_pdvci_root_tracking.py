"""Physical labels follow vectors through crossings, not energy order."""
import numpy as np
import pytest
from matrix_pdvci.recycled_roots import (
    assign_roots_by_overlap_and_character, embedded_root_overlaps,
)


def test_character_cannot_hijack_a_continuous_root():
    roots, audit = assign_roots_by_overlap_and_character(
        [[1., 100.]], [[.97, .03]])
    assert roots.tolist() == [0]
    assert audit['squared_overlaps'] == [.97]


def test_character_resolves_split_overlap_with_unique_labels():
    roots, audit = assign_roots_by_overlap_and_character(
        [[1., 10.], [10., 1.]], [[.49, .51], [.51, .49]])
    assert roots.tolist() == [1, 0]
    assert not audit['unresolved_overlap_labels']


def test_physical_band_cannot_follow_a_root_that_loses_its_character():
    roots,audit=assign_roots_by_overlap_and_character([[.01,1.,.1]],[[.9,.01,.09]],minimum_relative_character=.5)
    assert roots.tolist()==[1]
    assert audit['character_reinitialized_labels']==[0]
    assert audit['unresolved_overlap_labels']==[0]


def test_embedded_overlap_preserves_lost_norm_and_complex_phases():
    old = np.array([[1j, 0.], [0., 1.]])
    new = np.eye(2)
    overlaps = embedded_root_overlaps([(0,), (1,)], old, [(2,), (0,)], new)
    np.testing.assert_array_equal(overlaps, [[0., 1.], [0., 0.]])
    _, audit = assign_roots_by_overlap_and_character([[1., 0.]], overlaps[1:])
    assert audit['unresolved_overlap_labels'] == [0]


def test_without_previous_frame_initialize_by_character():
    roots, audit = assign_roots_by_overlap_and_character([[1., 20., 0.], [10., 1., 0.]])
    assert roots.tolist() == [1, 0]
    assert audit['squared_overlaps'] is None
    _, missing = assign_roots_by_overlap_and_character([[0., 0.]])
    assert missing['missing_character_labels'] == [0]
    with pytest.raises(ValueError):
        assign_roots_by_overlap_and_character([[1., 2.]], [[2., 0.]])


def test_saved_generator_closure_cures_strong_two_level_resonance_without_rebuilding_X():
    from matrix_pdvci.mixed_algebraic import MatrixBosonPolynomial,mixed_vp2td_reference
    from matrix_pdvci.algebraic import PDVCI
    key=((0,),(0,))
    first=MatrixBosonPolynomial(1,2,{key:np.array([[0.,80.],[80.,0.]])})
    second=MatrixBosonPolynomial.zero(1,2)
    ref=mixed_vp2td_reference((1000.,),(0.,3.),first,second)
    original_X=ref.transformed
    initial=((0,0),)
    assert ref.resonance_closure(initial)==initial
    closed=ref.resonance_closure(initial,first_order_mixing_threshold=1.,max_states=2)
    assert closed==((0,0),(1,0))
    solver=PDVCI(ref,initial,max_states=2);solver.promote(closed)
    result=solver.solve(roots=2,matrix_free=False)
    expected=500.+np.linalg.eigvalsh([[0.,80.],[80.,3.]])
    np.testing.assert_allclose(result.energies_cm,expected,atol=1e-10)
    assert ref.transformed is original_X
    assert result.diagnostics['external_state_sums']==0
    assert ref.resonance_closure(initial,first_order_mixing_threshold=1.,allowed_states=lambda s:s==(0,0))==initial
    with pytest.raises(ValueError):
        ref.resonance_closure(initial,first_order_mixing_threshold=0.)


def test_transition_subsets_preserve_complex_bilinear_moments():
    from scipy.sparse import csr_matrix
    from matrix_pdvci.algebraic import AlgebraicSelectedResult
    rng=np.random.default_rng(91)
    u=np.linalg.qr(rng.normal(size=(7,7))+1j*rng.normal(size=(7,7)))[0]
    a=rng.normal(size=(7,7))+1j*rng.normal(size=(7,7));a=a+a.conj().T
    z=csr_matrix((7,7));op=csr_matrix(a)
    result=AlgebraicSelectedResult(tuple((i,)for i in range(7)),np.arange(7.),u,(z,z,z),{'mu':(op,z,z)},{})
    full=u.conj().T@a@u
    np.testing.assert_allclose(result.transition_moments('mu',bra_roots=(3,),ket_roots=(6,1,0)),full[np.ix_((3,),(6,1,0))],atol=1e-12)
    np.testing.assert_allclose(result.transition_moments('mu',bra_roots=(6,1,0),ket_roots=(3,)),full[np.ix_((6,1,0),(3,))],atol=1e-12)


def test_selected_property_actions_equal_full_counterterms_and_keep_complex_phases():
    from scipy.sparse import csr_matrix
    from matrix_pdvci.algebraic import SelectedPropertyActions,_reverse
    rng=np.random.default_rng(162)
    matrices=[rng.normal(size=(9,9))+1j*rng.normal(size=(9,9))for _ in range(5)]
    a1,a2=[csr_matrix(x-x.conj().T)for x in matrices[:2]]
    components=tuple(csr_matrix(x+x.conj().T)for x in matrices[2:])
    lazy=SelectedPropertyActions({'mu':components},a1,a2)
    left=rng.normal(size=(9,2))+1j*rng.normal(size=(9,2));right=rng.normal(size=(9,5))+1j*rng.normal(size=(9,5))
    expected=sum(_reverse(components,a1,a2))
    np.testing.assert_allclose(lazy.transition('mu',left,right),left.conj().T@(expected@right),atol=1e-10)
    np.testing.assert_allclose(lazy.transition('mu',right,left),right.conj().T@(expected@left),atol=1e-10)
    assert not lazy._ready
    np.testing.assert_allclose(sum(lazy['mu']).toarray(),expected.toarray(),atol=1e-10)


def test_incremental_projections_reuse_blocks_with_both_adjoint_signs():
    from matrix_pdvci.mixed_algebraic import MatrixBosonPolynomial,mixed_vp2td_reference
    from matrix_pdvci.algebraic import PDVCI
    key=((0,),(0,));m=np.array([[0.,2j,1.],[-2j,0.,3.],[1.,3.,0.]])
    h=MatrixBosonPolynomial(1,3,{key:m});z=MatrixBosonPolynomial.zero(1,3)
    ref=mixed_vp2td_reference((1000.,),(0.,700.,1700.),h,z)
    solver=PDVCI(ref,((0,0),),max_states=3);solver.projected_operator_cache_bytes=1024**2
    for n in range(3):
        if n:solver.promote(((n,0),))
        for poly in (ref.bare.first,ref.generator_first):
            actual=solver._project(poly);expected=poly.matrix(solver.states)
            np.testing.assert_allclose(actual.toarray(),expected.toarray(),atol=1e-12)
    assert solver._incremental_projected_bytes<=solver.projected_operator_cache_bytes


def test_bounded_native_candidates_equal_complete_columns_filtered_afterwards():
    from matrix_pdvci.mixed_algebraic import MatrixBosonPolynomial,mixed_vp2td_reference
    from matrix_pdvci.algebraic import PDVCI
    rng=np.random.default_rng(126);m=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8));m=m+m.conj().T
    first=MatrixBosonPolynomial(1,8,{((1,),(0,)):m,((0,),(1,)):m})
    ref=mixed_vp2td_reference((1000.,),tuple(430.*np.arange(8)),first,MatrixBosonPolynomial.zero(1,8))
    solver=PDVCI(ref,((0,0),(1,1)),max_states=10)
    for limits,ceiling in (((1,),2000.),((2,),4000.),((0,),1000.)):
        full=solver.connected_candidates();e0=ref.energy_values(((0,0),))[0]
        expected=tuple(s for s in full if s[1]<=limits[0]and ref.energy_values((s,))[0]-e0<ceiling)
        assert solver.connected_candidates(energy_ceiling_cm=ceiling,sam_occupation_limits=limits)==expected
