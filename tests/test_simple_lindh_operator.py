import numpy as np
import pytest
from matrix_chem.lindh_operator import simple_lindh_operator
from matrix_chem.lindh_hessian import _raw_lindh_hessian
from matrix_chem.structural_corrections import BOHR_TO_ANGSTROM
from matrix_chem.topology.elements import atomic_number


@pytest.mark.parametrize('s6',[0.,20.])
@pytest.mark.parametrize('atoms,xyz',[
    (('O','H','H'),[[0,0,0],[.95,0,0],[-.24,.93,0]]),
    (('C','C','H','H'),[[0,0,0],[1.2,0,0],[-1.06,0,0],[2.26,0,0]]),
    (('C','C','C','C'),[[0,0,0],[1.5,0,0],[2.1,1.3,0],[3.5,1.5,.8]])])
def test_simple_lindh_factorization_matches_dense_reference(atoms,xyz,s6):
    xyz=np.asarray(xyz)
    op=simple_lindh_operator(atoms,xyz,s6=s6)
    expected=_raw_lindh_hessian(tuple(atomic_number(a) for a in atoms),xyz*(1./0.52917721092),s6=s6)
    j=np.random.default_rng(2).normal(size=(xyz.size,4))
    np.testing.assert_allclose(op.dense(j),j.T@expected@j/BOHR_TO_ANGSTROM**2,atol=2.e-10,rtol=1.e-10)
    v=np.arange(4.)
    np.testing.assert_allclose(op.realize(lambda x:j@x,lambda x:j.T@x)(v),op.dense(j)@v,atol=1.e-10)
    assert set(op.families)<=set(('R','A','L','D'))


def test_all_pairs_are_retained_and_rigid_translation_is_null():
    xyz=np.array([[0.,0,0],[1.,0,0],[12.,0,0],[13.,0,0]])
    local=simple_lindh_operator(('H',)*4,xyz)
    assert local.audit['pair_count']==6
    assert local.audit['exact_all_pair_reference']
    np.testing.assert_allclose(local.cartesian_action(np.tile([1.,2.,3.],4)),0,atol=1.e-12)
    with pytest.raises(ValueError):simple_lindh_operator(('H',)*2,np.zeros((2,3)))


def test_nearly_coincident_angle_rays_follow_xtb_exclusion():
    # At atom 0 the rays towards atoms 1 and 2 differ by only 1e-7 rad.
    # ddvopt excludes this non-coordinate with cos(theta) >= 1-1e-14.
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [2., 2.e-7, 0.]])
    op = simple_lindh_operator(('H',) * 3, xyz, s6=0.)
    rows = set(zip(op.families, op.primitive_supports, strict=True))
    assert ('A', (1, 0, 2)) not in rows


@pytest.mark.parametrize('tolerance', [1.e-3, 1.e-4, 1.e-5])
def test_local_pair_error_bound(tolerance):
    xyz = np.random.default_rng(45).uniform(0., 30., size=(24,3))
    exact = simple_lindh_operator(('C',)*len(xyz), xyz)
    local = simple_lindh_operator(('C',)*len(xyz), xyz, pair_error_tolerance=tolerance)
    delta = np.column_stack([local.cartesian_action(v)-exact.cartesian_action(v) for v in np.eye(xyz.size)])
    assert np.linalg.norm(delta, 2)*BOHR_TO_ANGSTROM**2 <= tolerance
    assert np.linalg.norm(delta, 2)*BOHR_TO_ANGSTROM**2 <= local.audit['raw_pair_error_bound_hartree_per_bohr2'] <= tolerance
    assert local.audit['pair_count'] < exact.audit['pair_count']
    assert not local.audit['exact_all_pair_reference']
