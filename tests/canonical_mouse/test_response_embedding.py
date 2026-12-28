"""Physical invariants of operator-level TDA response embedding."""
import numpy as np
import pytest
from matrix_gfn2.response_embedding import (
    TDAResponseModel, TransitionIsometry, ResponseInstabilityError,
    transition_isometry, project_tda_response, embed_tda_response,
)


def test_local_replacement_keeps_environment_couplings_and_phases():
    parent=TDAResponseModel([[2.,.3,.1],[.3,3.,.2],[.1,.2,4.]],np.eye(3))
    low=TDAResponseModel([[2.]],[[1.,0.,0.]])
    high=TDAResponseModel([[1.5]],[[.8,.1,0.]])
    mapping=TransitionIsometry([[1.],[0.],[0.]],[1.])
    result=embed_tda_response(parent,low,high,mapping)
    np.testing.assert_allclose(result.matrix_hartree,[[1.5,.3,.1],[.3,3.,.2],[.1,.2,4.]])
    np.testing.assert_allclose(result.dipole_vertices_au,[[.8,.1,0.],[0.,1.,0.],[0.,0.,1.]])
    reverse=TransitionIsometry(-mapping.matrix,[1.])
    rlow=TDAResponseModel(low.matrix_hartree,-low.dipole_vertices_au)
    rhigh=TDAResponseModel(high.matrix_hartree,-high.dipole_vertices_au)
    other=embed_tda_response(parent,rlow,rhigh,reverse)
    np.testing.assert_allclose(result.solve().polarizability(.5,.02),other.solve().polarizability(.5,.02))


def test_equal_level_recovery_after_nontrivial_local_basis_rotation():
    parent=TDAResponseModel([[2.,.2,0.],[.2,3.,.3],[0.,.3,4.]],np.eye(3))
    local=TDAResponseModel([[1.,.1],[.1,2.]],[[1.,.2,0.],[0.,.1,1.]])
    angle=.37;q=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    rotated=TDAResponseModel(q@local.matrix_hartree@q.T,q@local.dipole_vertices_au)
    transform=TransitionIsometry(q,np.ones(2))
    restored=project_tda_response(rotated,transform)
    outer=TransitionIsometry([[1.,0.],[0.,0.],[0.,1.]],np.ones(2))
    result=embed_tda_response(parent,local,restored,outer)
    np.testing.assert_allclose(result.solve().energies_hartree,parent.solve().energies_hartree,atol=2e-14)
    np.testing.assert_allclose(result.solve().polarizability(np.array([.1,1.,2.]),.02),parent.solve().polarizability(np.array([.1,1.,2.]),.02),atol=2e-12)


def test_positive_poles_produce_positive_tensor_for_every_polarization():
    model=TDAResponseModel([[.3,.02],[.02,.7]],[[1.,2.,.1],[.4,-.3,1.]])
    response=model.solve();grid=np.linspace(.01,2.,301)
    assert np.linalg.eigvalsh(response.polarizability(grid,.01).imag).min()>-1e-12
    assert np.linalg.eigvalsh(response.gaussian_tensor(grid,.03)).min()>-1e-12
    # Zero-frequency limit of the two-pole sum agrees with the direct inverse.
    alpha0=2*model.dipole_vertices_au.T@np.linalg.solve(model.matrix_hartree,model.dipole_vertices_au)
    np.testing.assert_allclose(response.polarizability(0.,1e-7).real,alpha0,rtol=1e-12,atol=1e-12)


def test_instability_and_rank_loss_are_rejected_without_adjustment():
    with pytest.raises(ResponseInstabilityError):
        TDAResponseModel([[-.1]],[[1.,0.,0.]]).solve()
    with pytest.raises(ValueError,match='rank'):
        transition_isometry(np.ones((2,2)),np.ones((2,2)),[0,1],[0,1],[0,1],[0,1])


def test_transition_overlap_recovers_a_rotated_complete_product_space():
    theta=.2;r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    o=np.repeat(np.arange(2),2);v=np.tile(np.arange(2),2)
    mapping=transition_isometry(r,r,o,v,o,v)
    np.testing.assert_allclose(mapping.matrix,np.kron(r,r),atol=2e-14)
    np.testing.assert_allclose(mapping.overlap_singular_values,1.,atol=2e-14)


def test_expanded_embedding_preserves_parent_and_full_high_limits():
    from matrix_gfn2.response_embedding import expand_tda_response
    parent=TDAResponseModel([[2.,.3,.1],[.3,3.,.2],[.1,.2,4.]],np.eye(3))
    low=TDAResponseModel([[1.]],[[.8,0.,0.]])
    u=TransitionIsometry([[1.],[0.],[0.]],[1.])
    w=TransitionIsometry([[1.]],[1.])
    result=expand_tda_response(parent,low,low,u,w)
    np.testing.assert_allclose(result.model.solve().polarizability([.1,.8],.02),parent.solve().polarizability([.1,.8],.02),atol=2e-12)
    # Full-system high-level limit retains its extra radial excitation.
    high=TDAResponseModel([[1.,.1],[.1,2.]],[[.8,0.,.1],[.2,.3,.4]])
    entire=TransitionIsometry([[1.]],[1.]);extra=TransitionIsometry([[1.],[0.]],[1.])
    full=expand_tda_response(low,low,high,entire,extra)
    np.testing.assert_allclose(full.model.matrix_hartree,high.matrix_hartree)
    np.testing.assert_allclose(full.model.dipole_vertices_au,high.dipole_vertices_au)
    np.testing.assert_allclose(full.model.solve().polarizability(.5,.02),high.solve().polarizability(.5,.02))


def test_normalized_embedding_preserves_coupling_without_spectral_clipping():
    from matrix_gfn2.response_embedding import normalized_tda_response_embedding
    parent=TDAResponseModel([[1.,.8],[.8,1.]],[[1.,0.,0.],[0.,1.,0.]])
    low=TDAResponseModel([[1.]],[[1.,0.,0.]])
    high=TDAResponseModel([[.01]],[[.1,.2,.3]])
    u=TransitionIsometry([[1.],[0.]],[1.]);w=TransitionIsometry([[1.]],[1.])
    result=normalized_tda_response_embedding(parent,low,high,u,w)
    # The normalized coupling remains 0.8; retaining the raw 0.8 coupling
    # with a 0.01 local energy would instead give a negative determinant.
    np.testing.assert_allclose(result.model.matrix_hartree,[[.01,.08],[.08,1.]],atol=2e-15)
    assert np.linalg.det(result.model.matrix_hartree)>0
    assert result.model.solve().oscillator_strengths.min()>=0
    same=normalized_tda_response_embedding(parent,low,low,u,w)
    np.testing.assert_allclose(same.model.solve().polarizability([.01,.5,1.],.02),parent.solve().polarizability([.01,.5,1.],.02),atol=2e-12)
    # A full-system replacement retains the complete two-dimensional high model.
    high2=TDAResponseModel([[.1,.02],[.02,.4]],[[.1,.2,.3],[.3,.4,.5]])
    entire=TransitionIsometry([[1.]],[1.]);extra=TransitionIsometry([[1.],[0.]],[1.])
    full=normalized_tda_response_embedding(low,low,high2,entire,extra)
    np.testing.assert_allclose(full.model.matrix_hartree,high2.matrix_hartree)
    np.testing.assert_allclose(full.model.dipole_vertices_au,high2.dipole_vertices_au)


def test_coupled_replacement_uses_parent_local_block():
    from matrix_gfn2.response_embedding import coupled_tda_response_embedding
    parent=TDAResponseModel([[2.,.4],[.4,3.]],[[1.,.1,0.],[0.,1.,.2]])
    u=TransitionIsometry([[1.],[0.]],[1.]);w=TransitionIsometry([[1.]],[1.])
    embedded_low=project_tda_response(parent,u)
    same=coupled_tda_response_embedding(parent,embedded_low,u,w)
    np.testing.assert_allclose(same.model.solve().polarizability([.1,.9],.03),parent.solve().polarizability([.1,.9],.03),atol=2e-12)
    high=TDAResponseModel([[.5]],[[.3,.1,0.]])
    changed=coupled_tda_response_embedding(parent,high,u,w)
    np.testing.assert_allclose(changed.model.matrix_hartree,[[.5,.2],[.2,3.]])


def test_common_subspace_keeps_high_states_outside_selected_parent():
    from matrix_gfn2.response_embedding import common_response_subspace,coupled_tda_response_embedding,polar_response_isometry
    overlap=np.diag([.8,.4,0.])
    mapping,rotation=common_response_subspace(overlap)
    assert mapping.matrix.shape==(3,2) and rotation.shape==(3,2)
    highmap=polar_response_isometry(rotation)
    parent=TDAResponseModel(np.diag([1.,2.,3.]),np.eye(3))
    high=TDAResponseModel(np.diag([1.2,2.2,4.]),np.eye(3))
    result=coupled_tda_response_embedding(parent,high,mapping,highmap)
    response=result.model.solve()
    # The third high-level transition is retained even though its overlap
    # with the selected low-level parent is zero.
    assert len(response.energies_hartree)==4
    assert np.any(abs(response.energies_hartree-4.)<1e-12)
    assert abs(response.oscillator_strengths.sum()-(2/3)*(1.2+2.2+4.+3.))<1e-12


def test_paired_common_space_qualifies_both_overlaps():
    from matrix_gfn2.response_embedding import paired_response_subspaces
    parent=np.eye(3);high=np.diag([.8,.4,0.])
    a,b,rotation=paired_response_subspaces(parent,high)
    assert a.matrix.shape==b.matrix.shape==(3,2)
    np.testing.assert_allclose(rotation.T@rotation,np.eye(2),atol=2e-15)
    np.testing.assert_allclose(a.matrix.T@a.matrix,np.eye(2),atol=2e-15)
    np.testing.assert_allclose(b.matrix.T@b.matrix,np.eye(2),atol=2e-15)


def test_weak_physical_overlap_is_not_promoted_to_unit_coupling():
    from matrix_gfn2.response_embedding import ResponseTransferMap,coupled_tda_response_embedding
    parent=TDAResponseModel([[1.,.4],[.4,2.]],[[1.,0.,0.],[0.,1.,0.]])
    high=TDAResponseModel([[.5]],[[.3,.1,0.]])
    local=TransitionIsometry([[1.],[0.]],[1.])
    transfer=ResponseTransferMap([[.1]])
    coupled=coupled_tda_response_embedding(parent,high,local,transfer)
    np.testing.assert_allclose(coupled.model.matrix_hartree[0,1],np.sqrt(.5)*.1*.4,atol=2e-15)
    assert coupled.model.solve().oscillator_strengths.min()>=0
    with pytest.raises(ValueError,match='contractive'):ResponseTransferMap([[1.1]])


def test_complex_orbital_gauge_preserves_the_physical_response():
    model=TDAResponseModel([[1.,.2],[.2,2.]],[[1.,.3,0.],[.2,1.,.1]])
    q=np.array([[1.,1j],[1j,1.]])/np.sqrt(2)
    changed=TDAResponseModel(q.conj().T@model.matrix_hartree@q,
                             q.conj().T@model.dipole_vertices_au)
    original=model.solve();rotated=changed.solve()
    np.testing.assert_allclose(rotated.polarizability([.1,.7,1.3],.02),
                               original.polarizability([.1,.7,1.3],.02),atol=2e-12)
    np.testing.assert_allclose(rotated.gaussian_tensor([.2,.8,1.5],.1),
                               original.gaussian_tensor([.2,.8,1.5],.1),atol=2e-12)


def test_complex_transition_moments_have_the_correct_static_limit():
    model=TDAResponseModel([[1.,.2j],[-.2j,2.]],[[1.,1j,0.],[.2j,.5,1.]])
    resonant=model.dipole_vertices_au.conj().T@np.linalg.solve(model.matrix_hartree,model.dipole_vertices_au)
    alpha=model.solve().polarizability(0.,1e-12)
    np.testing.assert_allclose(alpha.real,2*resonant.real,atol=3e-12)
    np.testing.assert_allclose(alpha.imag,0.,atol=1e-7)
    reverse=TDAResponseModel(model.matrix_hartree.conj(),model.dipole_vertices_au.conj())
    np.testing.assert_allclose(reverse.solve().polarizability(.5,.02),
                               model.solve().polarizability(.5,.02).T,atol=2e-12)
    assert np.linalg.eigvalsh(model.solve().gaussian_tensor([.2,1.,2.],.2)).min()>-1e-12


def test_complex_coupled_high_basis_change_keeps_spectrum_and_all_low_limit():
    from matrix_gfn2.response_embedding import ResponseTransferMap,coupled_tda_response_embedding
    parent=TDAResponseModel([[1.,.2],[.2,2.]],[[1.,.3,0.],[.2,1.,.1]])
    local=TransitionIsometry([[1.],[0.]],[1.])
    high=TDAResponseModel([[.8,.1],[.1,1.4]],[[.5,.1,0.],[0.,.3,1.]])
    mapping=ResponseTransferMap([[.8],[0.]])
    coupled=coupled_tda_response_embedding(parent,high,local,mapping)
    q=np.array([[1.,1j],[1j,1.]])/np.sqrt(2)
    changed=TDAResponseModel(q.conj().T@high.matrix_hartree@q,q.conj().T@high.dipole_vertices_au)
    rotated=coupled_tda_response_embedding(parent,changed,local,ResponseTransferMap(q.conj().T@mapping.matrix))
    np.testing.assert_allclose(coupled.model.solve().polarizability([.3,.7],.02),
                               rotated.model.solve().polarizability([.3,.7],.02),atol=2e-11)
    phase=np.exp(.4j)
    low=project_tda_response(parent,local)
    same=coupled_tda_response_embedding(parent,TDAResponseModel(low.matrix_hartree,low.dipole_vertices_au/phase),
        local,ResponseTransferMap([[1/phase]]))
    np.testing.assert_allclose(same.model.solve().polarizability(.4,.02),parent.solve().polarizability(.4,.02),atol=2e-12)
