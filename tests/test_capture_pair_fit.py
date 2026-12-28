"""Training-role isolation, charge constraints and explicit pivot-refit control."""
import numpy as np
import pytest
from matrix_engines.exppe_gaussian import ExpPEGaussianModel
from matrix_kinetics.capture_pair_fit import (
    PairFitParameterization, fit_pair_observations, pair_parameterization_at_pivots,
)


def parameterization():
    field = ExpPEGaussianModel(('O', 'H', 'O', 'H'), [0, 0, 1, 1], [-.3, .3, -.4, .4],
        [.4]*4, [[0, 2, 0]], [.0003], [3.], [12.], hardness_hartree=[.3]*4)
    return PairFitParameterization(field, np.arange(4), independent_groups=True)


def test_grouped_fit_parameters_preserve_fragment_charge_exactly():
    p = parameterization(); v = p.initial.copy(); v[-2:] = [.12, -.17]
    f = p.build(v)
    for fragment in (0, 1):
        ix = f._site_fragment_ids == fragment
        assert f.charges_e[ix].sum() == pytest.approx(0., abs=1e-14)
    assert np.all(f.hardness_hartree > 0) and np.all(f.gaussian_sigma_angstrom > 0)


def test_validation_records_rejected_before_optimizer():
    p = parameterization()
    with pytest.raises(ValueError, match='QM training'):
        fit_pair_observations(p, np.zeros((2, 4, 3)), np.zeros((2, 1, 12)), np.zeros((2, 2)),
            source_ids=['a', 'b'], source_roles=['qm_training', 'qm_validation'])


def test_optional_pivot_relocation_is_new_model_and_requires_refit():
    p = parameterization(); x = np.array([[0., 0, 0], [1, 0, 0], [3, 0, 0], [4, 0, 0]])
    before = p.seed.potential_id
    moved = pair_parameterization_at_pivots(p, x, [0], [[-.2, 0, 0]], [0])
    assert p.seed.potential_id == before
    assert moved.seed.potential_id != before
    assert moved.seed.metadata['previous_qualification_invalidated']
    np.testing.assert_allclose((moved.seed.site_atom_weights@x)[0], [-.2, 0, 0], atol=1e-14)
    assert moved.pivot_origin_weights is None
    with pytest.raises(ValueError, match='matching pivot fragments'):
        pair_parameterization_at_pivots(p, x, [0], [[-.2, 0, 0]], [1])


def test_double_exponential_fit_preserves_ordered_exponents_and_charges():
    field = parameterization().seed.to_dict()
    field.update(radial_form='double-exponential', beta=[5.3])
    p = PairFitParameterization(ExpPEGaussianModel.from_dict(field), np.arange(4), independent_groups=True)
    for vector in (p.initial, p.lower+1e-8, p.upper-1e-8):
        f = p.build(vector)
        assert np.all(f.alpha > f.beta) and np.all(f.beta > 0)
        assert abs(f.charges_e[:2].sum()) < 1e-14


def test_explicit_relocation_keeps_shared_radial_and_charge_centers_together():
    record=parameterization().seed.to_dict()
    record['radial_site_weights']=record['site_atom_weights']
    record['metadata']['radial_centers_follow_charge_sites']=True
    p=PairFitParameterization(ExpPEGaussianModel.from_dict(record),np.arange(4),independent_groups=True)
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[3.,0.,0.],[4.,0.,0.]])
    moved=pair_parameterization_at_pivots(p,xyz,[0],[[-.2,0.,0.]],[0])
    np.testing.assert_array_equal(moved.seed.radial_site_weights,moved.seed.site_atom_weights)
    np.testing.assert_array_equal(p.seed.radial_site_weights,p.seed.site_atom_weights)
    assert moved.seed.potential_id!=p.seed.potential_id


def test_joint_residual_transform_preserves_observation_units_and_native_field():
    p=parameterization()
    xyz=np.array([[[0.,0.,0.],[.9,0.,0.],[3.,.4,.2],[3.5,.9,.3]],
                  [[0.,0.,0.],[.9,0.,0.],[3.4,.3,.1],[3.7,1.,.2]]])
    frames=np.random.default_rng(814).normal(size=(2,1,12))
    e,g,_,_=p.seed.evaluate_arrays(xyz)
    prediction=np.column_stack((e,np.einsum('nka,na->nk',frames,g.reshape(2,-1))))
    offset=np.array([[.0002,-.0003],[.0004,.0001]])
    transform=np.array([[1.,.2,0.,0.],[0.,1.,.3,0.],[.1,0.,1.,0.],[0.,0.,.2,1.]])
    model,_,report=fit_pair_observations(p,xyz,frames,prediction+offset,
        source_ids=['a','b'],source_roles=['qm_training']*2,max_nfev=1,
        prior_weight=0.,observation_transform=transform)
    assert report['objective']==pytest.approx(np.sum((transform@offset.ravel()/1.e-4)**2)/2,rel=1.e-9)
    np.testing.assert_allclose(model(xyz),e,atol=1.e-14)
    assert report['training_observation_transform_used']
