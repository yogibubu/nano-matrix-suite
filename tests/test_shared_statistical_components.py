"""The existing tools delegate to one shared implementation."""
import numpy as np
import pytest
from matrix_trinity import matched_occupation_partition
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy


def test_kinetics_mixed_counting_is_the_shared_trinity_owner():
    import matrix_kinetics as old
    import matrix_trinity as shared
    from matrix_kinetics import mixed_transverse as compatibility
    assert old.MixedTransverseModel is shared.MixedTransverseModel
    assert old.mixed_transverse_partition is shared.mixed_transverse_partition
    assert compatibility.mixed_from_gvpt2 is shared.mixed_from_gvpt2
    assert compatibility.mixed_transverse_partition.__module__=='matrix_trinity.mixed_statistical'


def test_shared_matched_partition_uses_the_last_included_gap():
    model=HDCPolynomialEnergy(321.,np.array([100.]),np.array([[-2.]]))
    beta=np.array([.002,.01]);n=np.arange(4,dtype=int)[:,None];energies=model.energies(n)
    result=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=3)
    gap=energies[-1]-energies[-2]
    expected=np.exp(-beta[:,None]*energies).sum(axis=1)+np.exp(-beta*energies[-1])/np.expm1(beta*gap)
    np.testing.assert_allclose(result['log_partition'],np.log(expected),atol=2e-14)
    np.testing.assert_allclose(result['tail_frequencies_cm'],[[gap]])


def test_shared_harmonic_limit_is_independent_of_matching_shell():
    model=HDCPolynomialEnergy(300.,np.array([100.,173.]),np.zeros((2,2)))
    beta=np.array([.002,.01])
    expected=-300*beta-np.log1p(-np.exp(-beta[:,None]*[100.,173.])).sum(axis=1)
    for cutoff in [0,1,2,4]:
        result=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=cutoff)
        np.testing.assert_allclose(result['log_partition'],expected,atol=2e-14)


def test_shared_tail_is_usable_at_fixed_reaction_action_and_with_cubic_occupations():
    beta=np.array([.004]);y=np.array([[[.3]]]);values=[]
    for I in [-.1,0.,.1]:
        model=HDCPolynomialEnergy(1000+120*I,np.array([200-2*I]),np.array([[-1.]]),y)
        result=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=3)
        states=np.arange(4,dtype=int)[:,None];E=model.energies(states);gap=E[-1]-E[-2]
        expected=np.exp(-beta[:,None]*E).sum(axis=1)+np.exp(-beta*E[-1])/np.expm1(beta*gap)
        np.testing.assert_allclose(result['log_partition'],np.log(expected),atol=1e-13)
        values.append(result['log_partition'][0])
    assert values[0]>values[1]>values[2]


def test_shared_tail_records_state_budget_instead_of_partial_shells():
    model=HDCPolynomialEnergy(0.,np.array([100.,200.]),np.zeros((2,2)))
    result=matched_occupation_partition(model,inverse_temperatures=[.01],max_total_quanta=8,max_partition_states=6)
    assert result['maximum_explicit_quanta']==2
    assert result['explicit_state_count']==6 and result['explicit_budget_limited']


def test_missing_or_nonpositive_tail_cannot_be_silently_harmonic():
    model=HDCPolynomialEnergy(0.,np.array([100.]),np.array([[-30.]]))
    with pytest.raises(ValueError,match='positive boundary'):
        matched_occupation_partition(model,inverse_temperatures=[.01],max_total_quanta=3)


def test_dvr_and_kinetics_regularized_modes_use_identical_kernel():
    from matrix_dvr import regularized_mode_levels as shared
    from matrix_kinetics import regularized_mode_levels as compatibility
    controls=dict(max_quanta=2,grid_points=60,half_width=7.,model='protected-gaussian',damping_radius=3.)
    a=shared(100.,-4.,-10.,**controls);b=compatibility(100.,-4.,-10.,**controls)
    np.testing.assert_array_equal(a['excitation_levels_cm'],b['excitation_levels_cm'])
    assert a['potential_model']==b['potential_model']
    assert shared.__module__=='matrix_dvr.regularized_modes'


def test_trinity_rotation_convolution_delegates_to_shared_discrete_convolution():
    from types import SimpleNamespace
    from matrix_chem import Phy,get_physical_constants
    from matrix_trinity import convolve_hdc_rotational_levels
    from matrix_rovib import convolve_discrete_levels
    t=np.array([300.]);c=get_physical_constants();beta=c[Phy.PLANCK]*c[Phy.C_LIGHT]/(c[Phy.BOLTZMANN]*t)
    v=SimpleNamespace(energy_bin_edges_cm=np.array([0.,100.,200.]),density_of_states=np.array([1.,2.]),
        temperatures_K=t,log_partition_vibrational=np.array([.1]),internal_energy_kj_mol=np.zeros(1),
        entropy_j_mol_K=np.zeros(1),heat_capacity_j_mol_K=np.zeros(1))
    old=convolve_hdc_rotational_levels(v,[0.,20.],[1.,3.])
    shared=convolve_discrete_levels(v,[0.,20.],[1.,3.],sector='rotation')
    np.testing.assert_array_equal(old['density_of_states'],shared['density_of_states'])
    lam=convolve_discrete_levels(v,[0.,20.],[1.,3.],sector='LAM',zero_point_cm=0.)
    np.testing.assert_allclose(lam['log_partition_rovibrational'],.1+np.log(1+3*np.exp(-beta*20.)))
    assert lam['convolution_sector']=='LAM'
    assert lam['cumulative_number_of_states'][-1]==pytest.approx(12.)
    assert not lam['extra_symmetry_division_applied']


def test_sam_lam_rotation_chain_and_thermo_consumer_preserve_weights_and_ZPE():
    from types import SimpleNamespace
    from matrix_rovib import convolve_discrete_levels
    from matrix_thermo import statistical_thermo
    from matrix_chem import Phy,get_physical_constants
    c=get_physical_constants();beta=c[Phy.PLANCK]*c[Phy.C_LIGHT]/(c[Phy.BOLTZMANN]*300.)
    sam=SimpleNamespace(energy_bin_edges_cm=np.array([0.,10.,20.]),density_of_states=np.array([1.,1.]),
        temperatures_K=np.array([300.]),log_partition_vibrational=np.array([.3]),internal_energy_kj_mol=np.zeros(1),
        entropy_j_mol_K=np.zeros(1),heat_capacity_j_mol_K=np.zeros(1))
    lam=convolve_discrete_levels(sam,[0.,30.],[1.,2.],sector='LAM',zero_point_cm=15.)
    combined=convolve_discrete_levels(lam,[0.,20.],[1.,3.],sector='rotation')
    expected=.3-beta*15+np.log(1+2*np.exp(-beta*30))+np.log(1+3*np.exp(-beta*20))
    np.testing.assert_allclose(combined['log_partition_statistical'],[expected])
    assert combined['included_sectors']==['SAM','LAM','rotation']
    assert combined['cumulative_number_of_states'][-1]==pytest.approx(24.)
    contribution=statistical_thermo(combined,T_K=300.)
    assert contribution.Q_dimless==pytest.approx(np.exp(expected))
    assert contribution.diagnostics['includes_rotation']
    with pytest.raises(ValueError,match='double counting'):
        convolve_discrete_levels(combined,[0.,20.],[1.,3.],sector='rotation')
    with pytest.raises(ValueError,match='requested temperature'):
        statistical_thermo(combined,T_K=400.)


def test_thermo_pipeline_consumes_shared_states_without_double_rotations(tmp_path):
    from matrix_thermo import run_thermo_on_xyzin
    xyzin=tmp_path/'h2.xyzin'
    xyzin.write_text('2\nH2\nH 0 0 0\nH 0 0 .74\n\n#BASIC\nT_K=300\nP_ATM=1\n')
    states=dict(temperatures_K=[300.],log_partition_statistical=[.2],internal_energy_kj_mol=[1.],
        entropy_j_mol_K=[2.],heat_capacity_j_mol_K=[3.],included_sectors=['SAM','LAM','rotation'])
    result=run_thermo_on_xyzin(xyzin,report=False,write_section=False,statistical_states=states)
    assert result.rotational is None
    assert result.vibrational.Q_dimless==pytest.approx(np.exp(.2))
    assert result.total.Q_dimless==pytest.approx(result.translational.Q_dimless*np.exp(.2))
    assert result.total.U_kJmol==pytest.approx(result.translational.U_kJmol+1.)
