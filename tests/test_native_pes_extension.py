"""Small numerical contracts for the direct native mode-extension owner."""
import numpy as np
import pytest
from scipy.special import roots_hermite

from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
from matrix_trinity.native_pes_extension import (build_native_mode_extension,
    native_core_quadrature_coordinates,acquire_harmonic_extension_spectrum)
from matrix_trinity.vibronic_spectral_cache import acquire_gaussian_spectrum


def test_saved_native_projection_recovers_identical_harmonic_reference(tmp_path):
    from dataclasses import replace
    from matrix_trinity.native_pes_extension import harmonic_reference_for_native_extension
    parent,potential,args=_case(tmp_path)
    reference,native=build_native_mode_extension(parent,1400.,potential,**args)
    recovered=harmonic_reference_for_native_extension(parent,native)
    np.testing.assert_array_equal(recovered.matrix_cm.toarray(),reference.matrix_cm.toarray())
    assert recovered.fingerprint==reference.fingerprint
    wrong=replace(native,diagnostics=dict(native.diagnostics,parent_sha256='different'))
    with pytest.raises(ValueError,match='identical parent'):
        harmonic_reference_for_native_extension(parent,wrong)
    wrong=replace(native,basis=native.basis[::-1])
    with pytest.raises(ValueError,match='basis differs'):
        harmonic_reference_for_native_extension(parent,wrong)


def _case(tmp_path):
    frequencies=np.array([900.,1400.])
    def potential(q):
        return .5*(q*q)@frequencies+3*q[:,0]**4+12*q[:,0]**2*q[:,1]**2+7*np.sin(q[:,0])*np.sin(q[:,1])
    def parent_potential(q):return potential(np.column_stack([q[:,0],np.zeros(len(q))]))
    parent=build_native_modal_hamiltonian(frequencies[:1],parent_potential,potential_identifier='unchanged',
        maximum_total_quanta=4,maximum_harmonic_energy_cm=50000.,quadrature_points=12)
    arguments=dict(core_potential_cm=parent_potential(native_core_quadrature_coordinates(parent)),
        maximum_extra_quanta=2,extra_quadrature_points=12,maximum_harmonic_energy_cm=50000.,
        potential_identifier='unchanged',extra_coordinate_identifier='second physical coordinate',
        residual_cache_directory=tmp_path/'cache')
    return parent,potential,arguments


def _direct_matrix(basis,frequencies,potential,count=12):
    axis,weights=roots_hermite(count)
    indices=np.array(np.unravel_index(np.arange(count**2),(count,count))).T
    q=axis[indices];p=np.empty((int(basis.max())+1,count));p[0]=np.pi**(-.25)
    p[1]=np.sqrt(2)*axis*p[0]
    for n in range(2,len(p)):p[n]=np.sqrt(2/n)*axis*p[n-1]-np.sqrt((n-1)/n)*p[n-2]
    f=p*np.sqrt(weights)
    projection=f[basis[:,0][None,:],indices[:,0,None]]*f[basis[:,1][None,:],indices[:,1,None]]
    residual=potential(q)-.5*np.sum(frequencies*q*q,axis=1)
    return np.diag((basis+.5)@frequencies)+projection.T@(residual[:,None]*projection)


def test_full_tensor_and_collapsed_projection_agree(tmp_path):
    parent,potential,args=_case(tmp_path)
    reference,native=build_native_mode_extension(parent,1400.,potential,**args)
    expected=_direct_matrix(native.basis,native.frequencies_cm,potential)
    np.testing.assert_allclose(native.matrix_cm.toarray(),expected,rtol=1e-12,atol=1e-9)
    assert native.diagnostics['rank_update_check_maximum_cm']<1e-9
    last=native.basis[:,-1];matrix=reference.matrix_cm.toarray()
    assert np.count_nonzero(matrix[last[:,None]!=last[None,:]])==0


def test_completed_residual_checkpoint_never_reacquires_potential(tmp_path):
    parent,potential,args=_case(tmp_path)
    _,first=build_native_mode_extension(parent,1400.,potential,**args)
    def forbidden(_):raise AssertionError('PES must not be reacquired')
    _,second=build_native_mode_extension(parent,1400.,forbidden,**args)
    np.testing.assert_array_equal(first.matrix_cm.toarray(),second.matrix_cm.toarray())


def test_budget_and_cache_identity_guards(tmp_path):
    parent,potential,args=_case(tmp_path)
    with pytest.raises(MemoryError):build_native_mode_extension(parent,1400.,potential,maximum_states=1,**args)
    build_native_mode_extension(parent,1400.,potential,**args)
    args['extra_coordinate_identifier']='different coordinate'
    with pytest.raises(ValueError,match='cached PES residual'):
        build_native_mode_extension(parent,1400.,potential,**args)


def test_projection_reblocking_respects_budget_and_reuses_acquisition(tmp_path):
    _,potential,args=_case(tmp_path)
    def parent_potential(q):return potential(np.column_stack([q[:,0],np.zeros(len(q))]))
    parent=build_native_modal_hamiltonian(np.array([900.]),parent_potential,
        potential_identifier='unchanged',maximum_total_quanta=4,
        maximum_harmonic_energy_cm=50000.,quadrature_points=192)
    args['core_potential_cm']=parent_potential(native_core_quadrature_coordinates(parent))
    size=15;points=192*12
    budget=64*size**2+48*128*size+32*points
    _,small=build_native_mode_extension(parent,1400.,potential,
        maximum_workspace_bytes=budget,**args)
    def forbidden(_):raise AssertionError('reblocking must reuse the acquired residual')
    _,large=build_native_mode_extension(parent,1400.,forbidden,**args)
    assert small.diagnostics['projection_core_batch_size']==128
    assert small.diagnostics['projection_workspace_guard_bytes']<=budget
    assert large.diagnostics['projection_core_batch_size']==512
    np.testing.assert_allclose(small.matrix_cm.toarray(),large.matrix_cm.toarray(),rtol=1e-12,atol=1e-9)


def test_larger_basis_reuses_identical_prepared_potential(tmp_path):
    parent,potential,args=_case(tmp_path)
    _,source=build_native_mode_extension(parent,1400.,potential,**args)
    checkpoint=(args['residual_cache_directory'],source.diagnostics)
    args.update(maximum_extra_quanta=3,residual_cache_directory=tmp_path/'larger')
    def forbidden(_):raise AssertionError('basis refinement must not reacquire the PES')
    _,refined=build_native_mode_extension(parent,1400.,forbidden,
        prepared_residual_checkpoint=checkpoint,**args)
    expected=_direct_matrix(refined.basis,refined.frequencies_cm,potential)
    np.testing.assert_allclose(refined.matrix_cm.toarray(),expected,rtol=1e-12,atol=1e-9)
    np.testing.assert_array_equal(np.load(checkpoint[0]/'residual.npy'),
                                 np.load(args['residual_cache_directory']/'residual.npy'))


@pytest.mark.parametrize('mismatch',['coordinate','parent_values','source_identity'])
def test_prepared_checkpoint_rejects_unverified_physical_identity(tmp_path,mismatch):
    parent,potential,args=_case(tmp_path)
    _,source=build_native_mode_extension(parent,1400.,potential,**args)
    diagnostics=dict(source.diagnostics)
    checkpoint=(args['residual_cache_directory'],diagnostics)
    args.update(maximum_extra_quanta=3,residual_cache_directory=tmp_path/'rejected')
    if mismatch=='coordinate':args['extra_coordinate_identifier']='another coordinate'
    elif mismatch=='parent_values':args['core_potential_cm']=args['core_potential_cm']+1.
    else:diagnostics['residual_cache_key']='wrong'
    with pytest.raises(ValueError,match='checkpoint'):
        build_native_mode_extension(parent,1400.,potential,prepared_residual_checkpoint=checkpoint,**args)


@pytest.mark.parametrize('target',[1500.,30000.])
def test_reused_harmonic_parent_window_matches_direct_eigenvalues(tmp_path,target):
    parent,potential,args=_case(tmp_path)
    reference,_=build_native_mode_extension(parent,1400.,potential,**args)
    spectrum=acquire_gaussian_spectrum(parent,target_max_cm=30000.,gaussian_sigma_cm=20.)
    reused=acquire_harmonic_extension_spectrum(reference,target_max_cm=target,gaussian_sigma_cm=20.,
        parent=parent,parent_spectrum=spectrum)
    direct=acquire_gaussian_spectrum(reference,target_max_cm=target,gaussian_sigma_cm=20.,tolerance_per_strength=1e-18)
    np.testing.assert_allclose(reused.energies_cm,direct.energies_cm,atol=1e-9,rtol=1e-12)
    dense=reused.to_dense()
    np.testing.assert_allclose(dense.eigenvectors.T@dense.eigenvectors,np.eye(len(reused.energies_cm)),atol=1e-12)
