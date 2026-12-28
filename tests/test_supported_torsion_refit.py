from copy import deepcopy

import numpy as np
import pytest

from matrix_architect.supported_torsion_refit import (
    BOHR, relaxed_gradient_projection, supported_torsion_response,
    refit_relaxed_reference_centers)
from matrix_chem import Primitive, eval_primitives, primitive_b_matrix
from matrix_zaff.bonded import BondOrderDampedTorsionPotential, UFFFourierTerm
from matrix_zaff.seed_runtime import _bond_support_from_record


def example():
    xyz = np.array([[0.,0.,0.], [1.4,0.,0.], [2.,1.3,0.], [3.2,1.5,.8]])
    supports = [dict(reference_distance_angstrom=float(np.linalg.norm(xyz[i+1]-xyz[i])),
                     covalent_radius_sum_angstrom=1.5, taper_start_angstrom=2.,
                     taper_cutoff_angstrom=3., support_mode='COMPACT_C4_PLATEAU') for i in range(3)]
    model = dict(atom_types=['c3']*4, torsions=[dict(atoms=[0,1,2,3],
        radial_factors=supports, torsion_chemical_rule=dict(owner='ORACLE'),
        terms=[dict(amplitude_hartree=.003, periodicity=3, phase_radian=.27),
               dict(amplitude_hartree=1.e-18, periodicity=2, phase_radian=.4)])])
    return model, xyz


def direct(model, xyz):
    record = model['torsions'][0]
    primitives = (Primitive('bond',(0,1)),Primitive('bond',(1,2)),
                  Primitive('bond',(2,3)),Primitive('dihedral',(0,1,2,3)))
    potential = BondOrderDampedTorsionPotential(
        *(_bond_support_from_record(r) for r in record['radial_factors']),
        tuple(UFFFourierTerm(t['amplitude_hartree'],t['periodicity'],t['phase_radian'])
              for t in record['terms']))
    value = potential.derivatives(*eval_primitives(primitives,xyz))
    return value.energy, primitive_b_matrix(primitives,xyz).T@value.gradient*BOHR


def test_supported_response_matches_installed_energy_and_cartesian_gradient():
    model, xyz = example(); original = deepcopy(model)
    response = supported_torsion_response(model, [(1,2)])
    coefficients = np.array([.002,-.001,.0004,.003])
    e, g = response.evaluate(model,xyz)
    installed = response.apply(model,coefficients)
    e0,g0 = direct(model,xyz);e1,g1 = direct(installed,xyz)
    np.testing.assert_allclose(e1-e0,e@coefficients,atol=1.e-15)
    np.testing.assert_allclose(g1-g0,g@coefficients,atol=1.e-15)
    assert model == original
    # A tiny initial pi amplitude must not produce tiny design columns.
    assert np.linalg.norm(g[:,0]) > .1


def test_response_gradient_contains_the_radial_switch_derivatives():
    model,xyz = example();response = supported_torsion_response(model,[(1,2)])
    xyz[0, 0] = -.8  # Exercise the taper, beyond the exact covalent plateau.
    e,g = response.evaluate(model,xyz)
    h = 1.e-5
    for index in range(xyz.size):
        delta=np.zeros_like(xyz);delta.flat[index]=h
        ep,_=response.evaluate(model,xyz+delta);em,_=response.evaluate(model,xyz-delta)
        np.testing.assert_allclose((ep-em)/(2*h)*BOHR,g[index],rtol=2.e-7,atol=2.e-8)
    separated=xyz.copy();separated[3]=[7.,2.,1.]
    es,gs=response.evaluate(model,separated)
    np.testing.assert_allclose(es,0.,atol=1.e-15)
    np.testing.assert_allclose(gs,0.,atol=1.e-15)


def test_sam_projection_preserves_fixed_dihedral_and_removes_its_force():
    model,xyz=example();p=relaxed_gradient_projection(model,xyz)
    b=primitive_b_matrix([Primitive('dihedral',(0,1,2,3))],xyz)
    np.testing.assert_allclose(b@p,0.,atol=1.e-14)
    np.testing.assert_allclose(p@p,p,atol=1.e-14)
    np.testing.assert_allclose(p,p.T,atol=1.e-14)


def test_missing_owner_record_is_not_reperceived():
    model,_=example();model['torsions'][0]['torsion_chemical_rule']={}
    with pytest.raises(ValueError,match='ORACLE'):
        supported_torsion_response(model,[(1,2)])


def test_reference_compensation_preserves_nonbonded_field_and_functional_forms():
    from matrix_architect import build_zaff_seed_force_field
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
    theta=np.radians(104.5)
    xyz=np.array([[0.,0.,0.],[.96,0.,0.],[.96*np.cos(theta),.96*np.sin(theta),0.]])
    field=build_zaff_seed_force_field(('O','H','H'),xyz,[-.8,.4,.4],
        mayer_bond_orders={(0,1):1.,(0,2):1.},
        charge_source='test fixed charges',bond_order_source='test frozen orders')
    model=field.metadata['diagonal_seed_model'];original=deepcopy(model)
    fitted,report=refit_relaxed_reference_centers(model,xyz,np.zeros_like(xyz),source='test reference')
    gradient=ZaffSeedDynamicsRuntime(fitted).evaluate(xyz).gradient_hartree_per_bohr
    assert np.max(np.abs(gradient)) < 1.e-7
    assert report['gradient_condition']=='SUPPLIED_PROJECTED_SUBSPACE'
    assert report['parameter_grouping']=='DECLARED_LOCAL_PRIMITIVES'
    assert model==original
    for key in ('nonbonded','nonbonded_atoms','torsions'):
        assert fitted[key]==model[key]
    for before,after in zip(model['bonds'],fitted['bonds'],strict=True):
        assert before.get('functional_form')==after.get('functional_form')


def test_projected_gradient_refit_rejects_a_nonprojector():
    from matrix_architect.seed_compiler import _refit_periodic_reference_stationarity
    model,xyz=example()
    with pytest.raises(ValueError,match='projector'):
        _refit_periodic_reference_stationarity(model,xyz,source='test',
            gradient_projector=np.eye(xyz.size)*.5)
