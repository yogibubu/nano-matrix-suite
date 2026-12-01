"""Valence chart regularity, gradient-curvature terms and molecular symmetries."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest

DIRECTORY=Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'
# The benchmark helpers are standalone scripts, not production packages.
for name in ['qualify_public_pes','h_ch4_internal_path']:
    spec=importlib.util.spec_from_file_location(name,DIRECTORY/(name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
from h_ch4_internal_path import HCH4ValenceChart, valence_transverse_modes, rigid_basis
from qualify_public_pes import methane_xyz, MASS_H, hessian

M=np.array([MASS_H,12.,MASS_H,MASS_H,MASS_H,MASS_H])
X=methane_xyz([1.39,.873,1.09,1.865])


def test_roundtrip_and_full_rank_at_collinear_reactive_axis():
    chart=HCH4ValenceChart.from_geometry(X)
    np.testing.assert_allclose(chart.reconstruct(chart.q),X,atol=2e-15)
    assert np.linalg.matrix_rank(chart.jacobian())==12
    assert chart.q[9]==pytest.approx(.873)
    assert chart.q[3]==pytest.approx(1.39)


def test_breaking_and_forming_stretches_remain_independent():
    chart=HCH4ValenceChart.from_geometry(X)
    q=chart.q.copy();q[3]+=.2
    y=chart.reconstruct(q)
    assert np.linalg.norm(y[0]-y[1])==pytest.approx(1.59)
    assert np.linalg.norm(y[5]-y[0])==pytest.approx(.873)
    q[9]+=.1;y=chart.reconstruct(q)
    assert np.linalg.norm(y[0]-y[1])==pytest.approx(1.59)
    assert np.linalg.norm(y[5]-y[0])==pytest.approx(.973)


def test_gradient_times_coordinate_curvature_is_required():
    chart=HCH4ValenceChart.from_geometry(X)
    # A linear radial potential has exactly zero internal partial Hessian.
    # Its Cartesian Hessian is nonzero: the coordinate-curvature term cancels it.
    def radial(x):return np.linalg.norm(x[5]-x[0])
    hq=hessian(lambda q:radial(chart.reconstruct(q)),chart.q,1e-4)
    np.testing.assert_allclose(hq,0.,atol=2e-7)
    hcart=hessian(radial,X,1e-4)
    bare=chart.jacobian().T@hcart@chart.jacobian()
    assert np.linalg.norm(bare)>1.


def pair_potential(x):
    # Rotationally invariant potential with nonzero gradient at X.
    return sum((np.linalg.norm(x[i]-x[j])-(.9+.1*(i+j)))**2
               for i in range(6) for j in range(i))


def test_rigid_invariance_and_horizontal_orthonormality():
    original=valence_transverse_modes(pair_potential,X,M)
    rng=np.random.default_rng(745);rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
    rotated=valence_transverse_modes(pair_potential,X@rotation+[.4,-.3,.8],M)
    np.testing.assert_allclose(original['frequencies_cm'],rotated['frequencies_cm'],atol=.01,rtol=2e-6)
    vec=original['mass_weighted_vectors']
    np.testing.assert_allclose(vec.T@vec,np.eye(11),atol=1e-10)
    np.testing.assert_allclose(rigid_basis(X,M).T@vec,0.,atol=1e-10)


def test_negative_curvatures_are_preserved():
    result=valence_transverse_modes(lambda x:-pair_potential(x),X,M)
    assert result['negative_mode_count']>0
    assert min(result['frequencies_cm'])<0


@pytest.mark.parametrize('bad', [np.ones((5,3)),np.full((6,3),np.nan)])
def test_invalid_chart_geometry(bad):
    with pytest.raises(ValueError):HCH4ValenceChart.from_geometry(bad)


def test_ethane_chart_is_regular_and_keeps_forming_bond_independent():
    from h_ch4_internal_path import EthaneValenceChart
    from qualify_public_pes import ethane_seed
    x=ethane_seed();chart=EthaneValenceChart.from_geometry(x)
    np.testing.assert_allclose(chart.reconstruct(chart.q),x,atol=2e-15)
    assert np.linalg.matrix_rank(chart.jacobian())==21
    q=chart.q.copy();q[3]+=.1
    y=chart.reconstruct(q)
    assert np.linalg.norm(y[8]-y[2])==pytest.approx(np.linalg.norm(x[8]-x[2]))
    assert np.linalg.norm(y[2]-y[0])==pytest.approx(np.linalg.norm(x[2]-x[0])+.1)
