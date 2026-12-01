import numpy as np
import pytest
from matrix_kinetics.master_equation.convergence import qualify_energy_grids


def request(n):
    return dict(schema='matrix.kinetics.master_equation.network_request.v1',mode='numerical_diagnostic',
        energy_reference='zero',temperatures_K=[200,300],pressures_Pa=[0],
        wells=[dict(well='A',energy_cm=(np.arange(n)+.5).tolist(),width_cm=[1]*n,log_counts=[0]*n,included_sectors=['SAM'])],
        product_channels=[dict(well='A',name='P',rates_s1=[2]*n)],source=[1/n]*n,
        analysis=dict(kind='stationary'),execution=dict(workers=1),provenance=dict(physical_model_sha256='a'*64))


def test_predeclared_grid_convergence_requires_successive_comparisons():
    result=qualify_energy_grids([request(n) for n in (2,4,8,16)],observable='sink_flux.P')
    assert result.qualified and result.evaluated_candidates==3
    assert max(result.comparison_relative_errors)<1e-14


def test_negligible_channel_absolute_tolerance_is_only_explicit():
    requests=[request(n) for n in (2,4,8)]
    for r,n in zip(requests,(1,2,3)):
        r['source']=[v*n*1e-25 for v in r['source']]
    result=qualify_energy_grids(requests,observable='sink_flux.P')
    assert not result.qualified
    result=qualify_energy_grids(requests,observable='sink_flux.P',absolute_tolerance=1e-22)
    assert result.qualified


def test_grid_comparison_does_not_mix_physics_or_conditions():
    a=request(2);b=request(4);c=request(8)
    b['provenance']['physical_model_sha256']='b'*64
    with pytest.raises(ValueError,match='same physical'):
        qualify_energy_grids([a,b,c],observable='sink_flux.P')
    b['provenance']['physical_model_sha256']='a'*64;b['temperatures_K']=[400]
    with pytest.raises(ValueError,match='retain conditions'):
        qualify_energy_grids([a,b,c],observable='sink_flux.P')
