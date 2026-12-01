import numpy as np
import pytest
from matrix_dvr.asymptotic_surface import AsymptoticBarrierSurface
from matrix_dvr.asymptotic_channels import AsymptoticChannelSurface
from matrix_kinetics.coupled_workflow import qualify_coupled_surface,convolve_coupled_sectors


def test_shared_automatic_numerical_controls():
    chart=AsymptoticBarrierSurface(np.zeros(2),0.,1.,0.,1.,(-8.,8.))
    left=np.diag([0.,300.,12000.]);right=left.copy()
    c=np.zeros((2,3,3));c[0,:2,:2]=[[1200.,100.],[100.,1000.]]
    surface=AsymptoticChannelSurface(chart,c,left,right,'fixed complete finite test basis')
    result=qualify_coupled_surface(surface,domain=[-12.,12.],spatial_steps=[.08,.04],
        energies_cm=np.linspace(0.,4000.,401),temperatures_K=[100.,200.],basis_sizes=[2,3],domain_expansion=2.,relative_tolerance=.01)
    assert result['numerical_operator_qualified']
    assert max(result['high_energy_relative_unitarity_bound'])<.01
    assert result['basis_convergence_tested']
    assert not result['molecular_rate_qualified']
    assert result['new_electronic_calls']==0


def test_shared_convolution_preserves_ZPE_and_prohibits_overlap():
    E=np.arange(11.)*10;N=np.r_[np.zeros(3),np.ones(8)]
    sector=dict(name='LAM',mode_ids=['torsion'],independence_certified=True,
        zero_point_cm=15.,excitation_energies_cm=[0.,20.],state_count_weights=[1.,3.])
    out=convolve_coupled_sectors(E,N,included_mode_ids=['stretch'],sectors=[sector])
    np.testing.assert_array_equal(out['energies_cm'],E+15.)
    expected=N.copy();expected[2:]+=3*N[:-2]
    np.testing.assert_array_equal(out['cumulative_reaction_probability'],expected)
    with pytest.raises(ValueError,match='double counting'):
        convolve_coupled_sectors(E,N,included_mode_ids=['torsion'],sectors=[sector])
    sector['independence_certified']=False
    with pytest.raises(ValueError,match='nonseparable'):
        convolve_coupled_sectors(E,N,included_mode_ids=['stretch'],sectors=[sector])
