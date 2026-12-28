"""An active-space extension preserves all old orbitals and adds no redundancy."""
import numpy as np
import pytest
from matrix_apoc.multiconfigurational_embedding import extend_active_subspace


def test_augmented_active_space_preserves_metric_span_and_rejects_redundancy():
    rng=np.random.default_rng(42);a=rng.normal(size=(8,8));s=a.T@a+np.eye(8)
    old=rng.normal(size=(8,3));candidate=rng.normal(size=(8,1))
    enlarged,audit=extend_active_subspace(s,old,candidate)
    np.testing.assert_allclose(enlarged.T@s@enlarged,np.eye(4),atol=2e-14)
    np.testing.assert_allclose(enlarged@(enlarged.T@s@old),old,atol=2e-14)
    np.testing.assert_allclose(enlarged@(enlarged.T@s@candidate),candidate,atol=2e-14)
    assert audit['reference_active_span_preserved']
    with pytest.raises(ValueError,match='not independent'):
        extend_active_subspace(s,old,old[:,0:1])


def test_augmented_state_assignment_uses_character_not_energy_order():
    from pyscf import gto
    from scipy.linalg import fractional_matrix_power
    from matrix_apoc.multiconfigurational_embedding import match_extended_reference_states
    mol=gto.M(atom='O 0 0 0',basis='sto-3g',spin=2,unit='Bohr',verbose=0)
    s=mol.intor_symmetric('int1e_ovlp');c=fractional_matrix_power(s,-.5)
    first=np.zeros((3,3));first[1,0]=1.
    old=dict(molecule=mol,active=c[:,:3],transitions=[first])
    sigma=np.zeros((4,4));sigma[3,0]=1.;retained=np.zeros((4,4));retained[:3,:3]=first
    new=dict(molecule=mol,active=c[:,:4],transitions=[sigma,retained])
    result=match_extended_reference_states(old,new,solute_indices=[0],reference_labels=['retained'],
        orbital_reference_coefficients=c,additional_transitions=[dict(label='added',occupied_mo_index_zero_based=0,virtual_mo_index_zero_based=3)],
        minimum_overlap=.7,minimum_margin=.05)
    assert result['accepted']
    assert result['native_root_by_label']=={'retained':3,'added':2}


def test_extra_computed_roots_remain_unlabelled_without_stealing_reference_states():
    from pyscf import gto
    from scipy.linalg import fractional_matrix_power
    from matrix_apoc.multiconfigurational_embedding import match_extended_reference_states
    mol=gto.M(atom='O 0 0 0',basis='sto-3g',spin=2,unit='Bohr',verbose=0)
    s=mol.intor_symmetric('int1e_ovlp');c=fractional_matrix_power(s,-.5)
    first=np.zeros((3,3));first[1,0]=1.
    old=dict(molecule=mol,active=c[:,:3],transitions=[first])
    sigma=np.zeros((4,4));sigma[3,0]=1.
    extra=np.zeros((4,4));extra[2,0]=1.
    retained=np.zeros((4,4));retained[:3,:3]=first
    new=dict(molecule=mol,active=c[:,:4],transitions=[sigma,extra,retained])
    result=match_extended_reference_states(old,new,solute_indices=[0],reference_labels=['retained'],
        orbital_reference_coefficients=c,additional_transitions=[dict(label='added',occupied_mo_index_zero_based=0,virtual_mo_index_zero_based=3)],
        minimum_overlap=.7,minimum_margin=.05)
    assert result['accepted']
    assert result['native_root_by_label']=={'retained':4,'added':2}
    assert result['unassigned_native_roots']==[3]
