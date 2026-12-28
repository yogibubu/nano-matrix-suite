"""Automatic site closure preserves actual molecular symmetries."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from matrix_architect.capture_pair_seed import automatic_pair_seed


def build(x, directions):
    topology=SimpleNamespace(atomic_numbers=(8,1,1,8,1),bonds=((1,2),(1,3),(4,5)))
    return automatic_pair_seed(('O','H','H','O','H'),x,((0,1,2),(3,4)),topology,
        [dict(atom=1,directions=[directions[0]]),dict(atom=4,directions=[directions[1]])],(0.,0.))


def test_automatic_sites_and_feature_permutations_preserve_symmetry():
    x=np.array([[0.,0.,0.],[.76,.58,0.],[-.76,.58,0.],[3.1,.2,.4],[3.1,.2,1.37]])
    field,parameters,pairs,permutations=build(x,[[0.,0.,1.],[0.,0.,-1.]])
    assert len(field.recipes)==3  # mirror-related pair plus one axial site
    assert len(permutations)==2  # actual equivalent H pair, not all H atoms
    assert len(pairs)==6
    for f in (0,1):
        assert abs(field.model.charges_e[field.model.fragment_ids==f].sum())<1.e-12
    swapped=x[[0,2,1,3,4]]
    np.testing.assert_allclose(field(x[None]),field(swapped[None]),atol=1.e-12)
    # No numerical parameter or electronic observation is needed to place sites.
    assert parameters.seed.potential_id==field.model.potential_id


def test_automatic_site_construction_is_rigidly_covariant():
    x=np.array([[0.,0.,0.],[.76,.58,0.],[-.76,.58,0.],[3.1,.2,.4],[3.1,.2,1.37]])
    directions=np.array([[0.,0.,1.],[0.,0.,-1.]])
    field,_,_,_=build(x,directions)
    rotation=Rotation.from_rotvec([.2,-.4,.1]).as_matrix()
    moved=x@rotation.T+[1.,2.,3.]
    other,_,_,_=build(moved,directions@rotation.T)
    np.testing.assert_allclose(field(x[None]),other(moved[None]),atol=1.e-12)


import pytest


@pytest.mark.parametrize('radial_form',('exppe','double-exponential'))
def test_pivot_radial_centers_preserve_parent_strength_and_use_shared_maps(radial_form):
    from matrix_architect.capture_pair_seed import pair_seed_with_pivot_radial_centers
    from matrix_kinetics.capture_pair_fit import PairFitParameterization
    from matrix_engines.exppe_gaussian import BOHR_ANGSTROM
    x=np.array([[0.,0.,0.],[.76,.58,0.],[-.76,.58,0.],[3.1,.2,.4],[3.1,.2,1.37]])
    atom,p,_,_=build(x,[[0.,0.,1.],[0.,0.,-1.]])
    if radial_form=='double-exponential':
        from matrix_engines.exppe_gaussian import ExpPEGaussianModel
        from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
        record=atom.model.to_dict();record.update(radial_form=radial_form,beta=(atom.model.alpha*.5).tolist())
        atom=MappedExpPEGaussianModel(atom.atoms,atom.recipes,ExpPEGaussianModel.from_dict(record))
    pivot=pair_seed_with_pivot_radial_centers(atom,p.charge_groups)
    m=pivot.model
    assert any(i>=len(x) or j>=len(x) for i,j,_ in m.exppe_pairs)
    parents=np.array(m.metadata['radial_parent_atoms'])
    for a,b,k in atom.model.exppe_pairs:
        selected=[group for i,j,group in m.exppe_pairs if parents[i]==a and parents[j]==b]
        np.testing.assert_allclose(m.epsilon_hartree[selected].sum(),atom.model.epsilon_hartree[k])
    origins=np.eye(len(m.atoms))
    for i,r in enumerate(pivot.recipes):origins[len(x)+i]=origins[r['origin']]
    parameters=PairFitParameterization(m,p.charge_groups,independent_groups=True,pivot_origin_weights=origins)
    vector=parameters.initial.copy();start=2*parameters._ng+parameters._na+parameters._nbeta+2*parameters._nw
    vector[start:start+parameters._npivot]=np.log(1.7)
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    fitted=MappedExpPEGaussianModel(pivot.atoms,pivot.recipes,parameters.build(vector))
    np.testing.assert_array_equal(fitted.model.radial_site_weights,fitted.model.site_atom_weights)
    e,g=fitted.cartesian_energy_gradient(x)
    direction=np.random.default_rng(814).normal(size=x.shape);direction/=np.linalg.norm(direction)
    step=1.e-5
    fd=(fitted((x+step*direction)[None])[0]-fitted((x-step*direction)[None])[0])/(2*step)*BOHR_ANGSTROM
    np.testing.assert_allclose(fd,np.sum(g*direction),atol=1.e-8,rtol=0)
    np.testing.assert_allclose(fitted((-x)[None]),[e],atol=1.e-12,rtol=0)
    np.testing.assert_allclose(fitted.evaluate_arrays((-x)[None])[1][0],-g,atol=1.e-11,rtol=0)
    rotation=Rotation.from_rotvec([.2,-.4,.1]).as_matrix()
    moved=x@rotation.T+[1.,2.,3.]
    em,gm=fitted.cartesian_energy_gradient(moved)
    np.testing.assert_allclose(em,e,atol=1.e-12,rtol=0)
    np.testing.assert_allclose(gm,g@rotation.T,atol=1.e-11,rtol=0)
    replay=MappedExpPEGaussianModel.from_dict(fitted.to_dict())
    assert replay.potential_id==fitted.potential_id
    np.testing.assert_array_equal(replay(x[None]),fitted(x[None]))


def test_radial_center_policy_is_explicit_and_legacy_serialization_unchanged():
    x=np.array([[0.,0.,0.],[.76,.58,0.],[-.76,.58,0.],[3.1,.2,.4],[3.1,.2,1.37]])
    old,_,_,_=build(x,[[0.,0.,1.],[0.,0.,-1.]])
    assert 'radial_site_weights' not in old.model.to_dict()
    import pytest
    with pytest.raises(ValueError,match='unknown radial-center policy'):
        automatic_pair_seed(('O','H','H','O','H'),x,((0,1,2),(3,4)),
            SimpleNamespace(atomic_numbers=(8,1,1,8,1),bonds=((1,2),(1,3),(4,5))),
            [dict(atom=1,directions=[[0.,0.,1.]])],(0.,0.),radial_centers='guess')
