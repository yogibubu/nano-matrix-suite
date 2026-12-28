import numpy as np
import pytest
from matrix_gfn2.frozen_fock_embedding import (
    partition_occupied_orbitals,project_occupied_to_local,
    project_fock_difference,frozen_occupied_complement,
)


def test_occupied_partition_is_invariant_to_canonical_rotations():
    occupied=np.eye(4)[:,:3]
    result=partition_occupied_orbitals(occupied,np.eye(4),np.array([0]),1)
    t=.23;r=np.array([[np.cos(t),-np.sin(t),0.],[np.sin(t),np.cos(t),0.],[0.,0.,1.]])
    other=partition_occupied_orbitals(occupied@r,np.eye(4),np.array([0]),1)
    np.testing.assert_allclose(result.active_coefficients@result.active_coefficients.T,other.active_coefficients@other.active_coefficients.T,atol=2e-15)
    np.testing.assert_allclose(result.environment_coefficients.T@result.active_coefficients,0.,atol=2e-15)
    with pytest.raises(ValueError,match='multiplet'):
        partition_occupied_orbitals(occupied,np.eye(4),np.array([0,1]),1)


def test_local_projection_conserves_occupied_population():
    c=np.array([[.9,0.],[0.,.8],[.1,0.]])
    local,values=project_occupied_to_local(c,np.eye(3)[:2],np.eye(2))
    np.testing.assert_allclose(local.T@local,np.eye(2),atol=2e-15)
    assert values.min()>0
    assert abs(np.trace(2*local@local.T)-4)<1e-14


def test_pauli_complement_is_metric_orthogonal_without_level_shift():
    s=np.array([[1.,.2,0.],[.2,1.3,.1],[0.,.1,.8]])
    frozen=np.array([[.4],[.2],[.6]])
    basis,singular,rank=frozen_occupied_complement(s,frozen)
    assert rank==1
    np.testing.assert_allclose(basis.T@s@basis,np.eye(2),atol=2e-14)
    np.testing.assert_allclose(frozen.T@basis,0.,atol=2e-14)


def test_fock_projection_recovers_identical_ao_basis():
    s=np.array([[1.,.2],[.2,1.1]])
    delta=np.array([[.1,.03],[.03,-.2]])
    np.testing.assert_allclose(project_fock_difference(delta,s,s),delta,atol=2e-15)


def test_common_basis_preserves_active_rank_with_environment_tails():
    from matrix_gfn2.frozen_fock_embedding import orthogonalized_active_basis
    s=np.eye(3);active=np.eye(3)[:,:2]
    frozen=np.array([[.2],[.1],[1.]]);frozen/=np.linalg.norm(frozen)
    basis,values=orthogonalized_active_basis(s,active,frozen)
    assert basis.shape==(3,2) and values.min()>0
    np.testing.assert_allclose(frozen.T@basis,0.,atol=2e-15)
    np.testing.assert_allclose(basis.T@basis,np.eye(2),atol=2e-15)
    assert np.linalg.norm(basis[2])>0


def test_fock_transfer_is_covariant_under_nonorthogonal_ao_change():
    # The common basis and the fragment Gaussian basis use different AO
    # normalizations. A covariant operator must not depend on either choice.
    s=np.array([[1.1,.2],[.2,.9]])
    delta=np.array([[.2,-.04],[-.04,-.1]])
    cross=np.array([[.7,.1],[.2,.6],[-.1,.3]])
    transform=np.array([[1.3,.2],[-.1,.7]])
    result=project_fock_difference(delta,s,cross)
    changed=project_fock_difference(transform.T@delta@transform,
                                    transform.T@s@transform,cross@transform)
    np.testing.assert_allclose(changed,result,atol=2e-15,rtol=2e-15)


def test_effective_potential_extension_has_only_one_kinetic_operator():
    from matrix_gfn2.frozen_fock_embedding import frozen_environment_potential
    s=np.array([[1.,.1,.05],[.1,1.1,.02],[.05,.02,.9]])
    f=np.array([[-.7,.02,.03],[.02,-.5,.04],[.03,.04,-.3]])
    t=np.array([[1.,.2,.1],[.2,1.2,.15],[.1,.15,.8]])
    fa=np.array([[-.6,.01],[.01,-.4]]);ta=t[:2,:2];sa=s[:2,:2];cross=s[:,:2]
    potential=frozen_environment_potential(f,t,fa,ta,sa,cross)
    low_extension=t+project_fock_difference(fa-ta,sa,cross)
    np.testing.assert_allclose(low_extension+potential,f,atol=2e-15)
    np.testing.assert_allclose(potential[:2,:2],f[:2,:2]-fa,atol=2e-15)
    old_potential=f-project_fock_difference(fa,sa,cross)
    assert np.max(abs(low_extension+old_potential-f))>.1


def test_no_environment_effective_potential_is_zero():
    from matrix_gfn2.frozen_fock_embedding import frozen_environment_potential
    s=np.array([[1.,.1],[.1,1.2]])
    f=np.array([[-.5,.1],[.1,-.3]]);t=np.array([[1.,.02],[.02,.8]])
    np.testing.assert_allclose(frozen_environment_potential(f,t,f,t,s,s),0.,atol=2e-15)


def test_density_kernel_transfer_preserves_adjoint_response():
    from matrix_gfn2.frozen_fock_embedding import project_density_response_kernel
    s=np.array([[1.,.1],[.1,1.2]]);cross=np.array([[.8,.1,.2],[.1,.7,-.1]])
    operator=np.array([[.2,.03],[.03,.4]])
    def kernel(density):return operator*np.sum(operator*density)
    transferred=project_density_response_kernel(kernel,s,cross)
    p=np.array([[.2,.01,.03],[.01,-.1,.02],[.03,.02,.4]])
    q=np.array([[.1,.02,0.],[.02,.3,.04],[0.,.04,-.2]])
    np.testing.assert_allclose(np.sum(p*transferred(q)),np.sum(q*transferred(p)),atol=2e-15)
    mapping=np.linalg.solve(s,cross);effective=mapping.T@operator@mapping
    np.testing.assert_allclose(transferred(p),effective*np.sum(effective*p),atol=2e-15)


def test_density_kernel_transfer_recovers_identical_basis():
    from matrix_gfn2.frozen_fock_embedding import project_density_response_kernel
    s=np.array([[1.,.2],[.2,1.1]])
    kernel=lambda p:2*p+np.trace(p)*np.eye(2)
    p=np.array([[.3,.04],[.04,-.1]])
    np.testing.assert_allclose(project_density_response_kernel(kernel,s,s)(p),kernel(p),atol=2e-15)
