"""Independent checks for a core coupled to a multivariate added block."""
import numpy as np
import pytest

from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct


@pytest.mark.parametrize('complex_vectors',[False,True])
def test_joint_projection_and_doorway_match_explicit_embedding(complex_vectors):
    rng=np.random.default_rng(102526)
    def unitary(n):
        a=rng.normal(size=(n,n))
        if complex_vectors:a=a+1j*rng.normal(size=a.shape)
        return np.linalg.qr(a)[0]
    u=unitary(5);v=unitary(4)
    ce=np.arange(5)*100.+50.;pe=np.arange(4)*170.+80.
    # Two independent coordinate quadrature tables, then coupled eigenvectors.
    f0=np.linalg.qr(rng.normal(size=(3,2)))[0].T
    f1=np.linalg.qr(rng.normal(size=(3,2)))[0].T
    pair_functions=np.kron(f0,f1)
    core_functions=np.linalg.qr(rng.normal(size=(7,5)))[0].T
    c=u.T@core_functions
    x=v[:,:3].T@pair_functions
    residual=rng.normal(size=(7,9))
    basis=ContractedModeProduct(ce,u,pe[:3],650.)
    hcore=(u*ce)@u.conj().T;hpair=(v*pe)@v.conj().T
    full=np.kron(np.eye(4),hcore)+np.kron(hpair,np.eye(5))
    functions=np.column_stack([
        (core_functions[i,:,None]*pair_functions[j,None,:]).ravel()
        for j in range(4) for i in range(5)])
    full+=functions.conj().T@(residual.ravel()[:,None]*functions)
    embedding=np.column_stack([
        np.kron(v[:,j],u[:,i]) for j,count in enumerate(basis.counts) for i in range(count)])
    actual=basis.project_quadrature(c,x,residual)
    np.testing.assert_allclose(actual,embedding.conj().T@full@embedding,atol=5e-13)
    np.testing.assert_allclose(actual,actual.conj().T,atol=5e-13)
    packet=rng.normal(size=(20,1))+1j*rng.normal(size=(20,1))
    # First contract the two-mode added eigenvectors, then the saved core.
    partial=v[:,:3].conj().T@packet.reshape(4,5)
    np.testing.assert_allclose(basis.project(partial.reshape(-1,1)),
                               embedding.conj().T@packet,atol=2e-15)


def test_shared_td_engine_accepts_connected_block_and_matches_ti():
    from matrix_trinity.vibronic_spectral_cache import PreparedGaussianSpectrum
    from matrix_trinity.vibronic_td_rates import (
        prepared_spectator_correlation,nonradiative_rate_from_correlation,prepared_spectator_filtered_rate,
    )
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    q=np.diag(np.sqrt(np.arange(1,3)/2),1);q=q+q.T
    x=np.array([[0.,1.],[1.,0.]])/np.sqrt(2)
    h=np.diag(np.repeat([70.,210.],3)+np.tile([50.,150.,250.],2))+17*np.kron(x,q)
    e,u=np.linalg.eigh(h)
    spectrum=PreparedGaussianSpectrum(e,u,None,'small-connected-core-added-block',{})
    source=(np.arange(1,7)+1j*np.arange(6,0,-1))[:,None]*1e-6
    target=250.;sigma=40.
    expected=GOLDEN_RULE_FACTOR*spectrum.evaluate(source,np.array([target]),
        sigma_cm=sigma,tolerance_per_strength=1e-18)['densities_per_cm'][0]
    for step in (.5,1.):
        times=np.arange(round(2048/step)+1)*step
        correlation=prepared_spectator_correlation(spectrum,source,times,
            spectator_energies_cm=np.array([0.]),initial_energy_cm=target,
            source_coordinate_id=spectrum.hamiltonian_sha256)
        result=nonradiative_rate_from_correlation(correlation,gaussian_sigma_cm=sigma)
        np.testing.assert_allclose(result['rate_s_1'],expected,rtol=2e-11)
    filtered=prepared_spectator_filtered_rate(spectrum,source,np.arange(8193)*.25,
        target_energies_cm=np.array([target]),source_coordinate_id=spectrum.hamiltonian_sha256,
        gaussian_sigma_cm=sigma)
    for key in ('rate_s_1','coarse_grid_rate_s_1','shorter_window_rate_s_1'):
        np.testing.assert_allclose(filtered[key],expected,rtol=2e-11)
    with pytest.raises(MemoryError):
        prepared_spectator_filtered_rate(spectrum,source,np.arange(8193)*.25,
            target_energies_cm=np.array([target]),source_coordinate_id=spectrum.hamiltonian_sha256,
            gaussian_sigma_cm=sigma,maximum_workspace_bytes=1)


def test_positive_prepared_filter_complex_columns_and_raw_weights():
    from matrix_trinity.vibronic_spectral_cache import PreparedGaussianSpectrum
    from matrix_trinity.vibronic_td_rates import prepared_spectator_filtered_rate
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    rng=np.random.default_rng(733)
    vectors=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))[0][:,:3]
    spectrum=PreparedGaussianSpectrum(np.array([0.,100.,200.]),vectors,300.,'complex-packets',{})
    source=(rng.normal(size=(4,2))+1j*rng.normal(size=(4,2)))*1e-6
    targets=np.array([100.,150.]);weights=np.array([.5,2.])
    sigma=20.;times=np.arange(4097)*.5
    result=prepared_spectator_filtered_rate(spectrum,source,times,target_energies_cm=targets,
        source_coordinate_id='complex-packets',gaussian_sigma_cm=sigma,spectator_weights=weights)
    projected=vectors.conj().T@source
    profile=np.exp(-.5*((spectrum.energies_cm[:,None]-targets)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    expected=GOLDEN_RULE_FACTOR*np.sum(abs(projected)**2*profile,axis=0)
    np.testing.assert_allclose(result['rates_by_source_s_1'],expected,rtol=1e-10)
    np.testing.assert_allclose(result['rate_s_1'],expected@weights,rtol=1e-10)
    assert result['diagnostics']['omitted_spectral_gaussian_tail_bound_s_1']>0
    assert not result['diagnostics']['weights_renormalized']
    with pytest.raises(ValueError):
        prepared_spectator_filtered_rate(spectrum,source,times,target_energies_cm=targets,
            source_coordinate_id='wrong chart',gaussian_sigma_cm=sigma)
