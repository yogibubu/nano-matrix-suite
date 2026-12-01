"""Coordinate controls independent of the native PES/backend."""
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from hch4_published_primary import PublishedPrimary, FragmentGeometry, MASSES
from hch4_primary_surface import prepare_geometry


@pytest.fixture(scope='module')
def model():
    source = object.__new__(PublishedPrimary)
    base,q,_,values,_ = prepare_geometry(return_observations=True)
    source.geometry = FragmentGeometry(q,values,base.left,base.right)
    source.fleft = -.75
    source.fright = (1+MASSES[1:5].sum()/MASSES[:5].sum())/2
    source.mu_left = MASSES[1:5].sum()*(MASSES[0]+MASSES[5])/MASSES.sum()
    source.mu_right = MASSES[-1]*MASSES[:5].sum()/MASSES.sum()
    return source


def test_signed_transverse_coordinate_round_trip(model):
    q,v = np.meshgrid(np.linspace(-35,35,301),np.linspace(-.5,5.5,21),indexing='ij')
    s = q+model.mixing(q)*v
    np.testing.assert_allclose(model.q_of(s,v),q,atol=3e-14)


def test_geometry_is_bounded_and_has_exact_fragment_limits(model):
    q = np.linspace(-40,40,16001)
    values = model.geometry.parameters(q)
    assert np.all(values >= model.geometry.values.min(axis=0)-1e-14)
    assert np.all(values <= model.geometry.values.max(axis=0)+1e-14)
    np.testing.assert_allclose(model.geometry.parameters([-40,40],True),0.,atol=0.)


@pytest.mark.parametrize('s,v',[(-.7,-.2),(.2,1.1),(-32.,2.),(36.,2.)])
def test_native_metric_matches_embedding_derivatives(model,s,v):
    h=1e-5
    j=np.stack([(model.xyz(s+h,v)-model.xyz(s-h,v))/(2*h),
                (model.xyz(s,v+h)-model.xyz(s,v-h))/(2*h)],axis=-1)
    j-=np.einsum('iaj,i->aj',j,MASSES)[None,:,:]/MASSES.sum()
    expected=np.einsum('iaj,i,iak->jk',j,MASSES,j)
    np.testing.assert_allclose(model.metric(s,v),expected,atol=2e-8,rtol=2e-8)


def test_asymptotic_jacobi_metric_is_diagonal(model):
    for s,mu in [(-32.,model.mu_left),(36.,model.mu_right)]:
        for v in [-.5,2.,5.5]:
            metric=model.metric(s,v)
            assert abs(metric[0,1])<1e-14
            assert metric[0,0]==pytest.approx(mu,abs=1e-14)


def test_primary_partition_removes_rigid_motion_with_an_orthonormal_projector(model):
    from qualify_hch4_primary_partition import active_tangents
    from qualify_pas_hch4 import REPORT, ARCHIVE
    from h_ch4_internal_path import rigid_basis
    from matrix_trinity.active_bath_partition import complete_active_frame
    xyz = np.load(REPORT/'complete_hch4_fields/node_+0.000000000.npz')['xyz']
    tangent, error = active_tangents(model, xyz)
    rigid = rigid_basis(xyz, MASSES)
    np.testing.assert_allclose(rigid.T @ tangent, 0., atol=1e-12)
    modes = np.load(ARCHIVE)['internal_0_vectors']
    part = complete_active_frame(modes, tangent)
    np.testing.assert_allclose(part.active.T @ part.bath, 0., atol=1e-14)
    assert error < 1e-12
    weights = np.sum((modes.T @ part.active)**2, axis=1)
    assert weights[8] == pytest.approx(.9172316555, abs=1e-8)
    assert weights[5] == pytest.approx(.0828821123, abs=1e-8)
