"""La--Lu source transfer must preserve ZAFF's independent model contract."""
from dataclasses import FrozenInstanceError, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_zaff.lanthanides import (
    BOHR_TO_ANGSTROM, frozen_lanthanide_bond_reference, lanthanide_eeq_parameters,
)
from matrix_zaff.radial import InversePowerStretchPotential


@pytest.mark.parametrize('z,chi,alp,radius', [
    (57, .993208, .695335, 3.39),
    (64, .681858, .536199, 3.08),
    (71, 1.038252, .696377, 2.76),
])
def test_source_coefficients_have_lanthanide_reparameterization(z, chi, alp, radius):
    parameters = lanthanide_eeq_parameters(z)
    assert parameters.chi == chi
    assert parameters.alp == alp
    assert parameters.source_version == 'xTB-6.8.0-GFN-FF'
    with pytest.raises(FrozenInstanceError):
        parameters.chi = 1.
    # Equal endpoints cancel the source electronegativity polynomial.
    ref = frozen_lanthanide_bond_reference(z, z, 0., 0.)
    assert ref.r0_angstrom == pytest.approx(2*radius*BOHR_TO_ANGSTROM, abs=1e-14)


@pytest.mark.parametrize('z', range(57, 72))
@pytest.mark.parametrize('partner,scale', [(1, 1.), (8, 1.), (9, .93533568),
    (17, 1.0190114), (35, 1.0425532), (53, 1.0551948)])
def test_lanthanide_partner_reference_is_symmetric_frozen_and_explicit(z, partner, scale):
    reference = frozen_lanthanide_bond_reference(z, partner, 8., 1.)
    reversed_pair = frozen_lanthanide_bond_reference(partner, z, 1., 8.)
    assert reference.r0_angstrom == reversed_pair.r0_angstrom
    assert reference.halide_pair_scale == scale
    assert reference.r0_angstrom > 0.
    record = reference.to_dict()
    assert record['radial_policy'] == 'ZAFF_INVERSE_POWER_STRETCH'
    assert record['charge_policy'] == 'PRESERVE_ZAFF_CM5'
    assert record['electronic_qualification'] == 'NOT_QUALIFIED'
    assert len(record['source_data_sha256']) == 64
    json.dumps(record)


@pytest.mark.parametrize('arguments', [(56, 9, 1., 1.), (89, 9, 1., 1.),
    (57, 89, 1., 1.), (57, 9, -1., 1.), (57, 9, np.nan, 1.)])
def test_lanthanide_prior_rejects_out_of_scope_and_unphysical_inputs(arguments):
    with pytest.raises(ValueError):
        frozen_lanthanide_bond_reference(*arguments)


@pytest.mark.parametrize('z', range(57, 72))
def test_seed_translation_preserves_cm5_topology_and_inverse_power_contract(z):
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_chem.topology.elements import atomic_symbol
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_model
    xyz = np.array(((0., 0., 0.), (2.05, .02, .01)))
    seed = compile_zaff_seed_model((atomic_symbol(z), 'F'), xyz,
        cm5_charges=(.8, -.8), mayer_bond_orders={(0, 1): .7}, periodic_bond_prior="gfnff680")
    assert seed['topology_bonds'] == [[0, 1]]
    bond = seed['bonds'][0]
    assert bond['source'] == 'ZAFF_GFNFF_680_BONDED_CM5_TRANSFER.v1'
    assert bond['functional_form'] == 'INVERSE_POWER_STRETCH'
    from matrix_zaff.gfnff_bonded_parameters import bonded_bond_parameters
    reference = bonded_bond_parameters(z, 9, 1., 1., bond_order=.7, charge_i=.8, charge_j=-.8)
    assert bond['r0_angstrom'] == reference['r0_angstrom']
    assert bond['input_geometry_distance_angstrom'] == pytest.approx(np.linalg.norm(xyz[1]))
    radial = InversePowerStretchPotential(bond['depth_hartree'], bond['r0_angstrom'], bond['exponent'])
    jet = radial.derivatives(radial.r0)
    assert jet.energy == 0.
    assert jet.first == 0.
    assert jet.second == pytest.approx(bond['initial_curvature_hartree_per_angstrom2'], rel=1e-14)
    assert 'gfnff_eeq' not in seed
    assert [a['atomic_charge'] for a in seed['nonbonded_atoms']] == [.8, -.8]
    retained = json.dumps(seed, sort_keys=True)
    result = evaluate_zaff_seed_model(seed, xyz)
    assert np.isfinite(result.energy_hartree)
    assert json.dumps(seed, sort_keys=True) == retained


def test_lanthanide_hydrogen_bond_is_not_filtered_by_cm5_sign():
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    xyz = np.array(((0., 0., 0.), (1.9, 0., 0.)))
    model = compile_zaff_seed_model(('La', 'H'), xyz,
        cm5_charges=(-.1, .1), mayer_bond_orders={(0, 1): 1.}, periodic_bond_prior="gfnff680")
    assert model['topology_bonds'] == [[0, 1]]
    assert model['bonds'][0]['transfer']['electrostatics_12_13'] == 'RETAINED_GAUSSIAN'
    assert model['nonbonded_atoms'][1]['atomic_charge'] == .1


@pytest.mark.parametrize('z', [57, 64, 71])
def test_translated_seed_analytic_gradient_and_hessian(z):
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_chem.topology.elements import atomic_symbol
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_model
    xyz = np.array(((0., 0., 0.), (2.15, .12, -.08)))
    model = compile_zaff_seed_model((atomic_symbol(z), 'F'), xyz,
        cm5_charges=(.8, -.8), mayer_bond_orders={(0, 1): .7})
    direction = np.array(((.2, -.1, .3), (-.4, .3, -.1)))
    result = evaluate_zaff_seed_model(model, xyz, hessian=True)
    step = 1e-5
    plus = evaluate_zaff_seed_model(model, xyz+step*direction*BOHR_TO_ANGSTROM)
    minus = evaluate_zaff_seed_model(model, xyz-step*direction*BOHR_TO_ANGSTROM)
    assert result.gradient_hartree_per_bohr @ direction.ravel() == pytest.approx(
        (plus.energy_hartree-minus.energy_hartree)/(2*step), abs=3e-9, rel=3e-6)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2 @ direction.ravel(),
        (plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step),
        atol=3e-8, rtol=3e-6)


def _reference_eeq_layer():
    from matrix_architect.gfnff_compiler import GfnffPreparedEEQLayer
    old = lanthanide_eeq_parameters(57, version='v6.7.1')
    return GfnffPreparedEEQLayer(
        electronegativities_hartree=np.array((-old.chi+.02, -1.456784)),
        cn_coefficients_hartree=np.array((old.cnf, .05)),
        gaussian_alpha_bohr2=np.array(((old.alp+.03)**2, 1.067014**2)),
        hardness_hartree=np.array((old.gam+.04, .1)),
        fragment_ids=np.zeros(2, dtype=int), fragment_charges=np.zeros(1))


def test_explicit_eeq_update_preserves_frozen_molecular_shifts_and_ligands():
    from matrix_architect.gfnff_compiler import update_gfnff_lanthanide_eeq_layer
    reference = _reference_eeq_layer()
    old_record = reference.record(2)
    updated = update_gfnff_lanthanide_eeq_layer((57, 9), reference)
    new = lanthanide_eeq_parameters(57)
    assert updated.electronegativities_hartree[0] == pytest.approx(-new.chi+.02)
    assert updated.cn_coefficients_hartree[0] == pytest.approx(new.cnf)
    assert updated.hardness_hartree[0] == pytest.approx(new.gam+.04)
    assert updated.gaussian_alpha_bohr2[0] == pytest.approx((new.alp+.03)**2)
    for key in ('electronegativities_hartree','cn_coefficients_hartree','hardness_hartree','gaussian_alpha_bohr2'):
        assert getattr(updated,key)[1] == getattr(reference,key)[1]
        assert not getattr(updated,key).flags.writeable
    assert reference.record(2) == old_record
    assert 'parameter_source' in updated.record(2)
    with pytest.raises(ValueError, match='source layer'):
        update_gfnff_lanthanide_eeq_layer((57, 9), updated)
    assert update_gfnff_lanthanide_eeq_layer((8, 9), reference) is reference


def test_general_periodic_fallback_uses_source_parameters():
    from matrix_architect.seed_compiler import _gfnff_periodic_bond_record
    synthons = SimpleNamespace(bond_order=lambda a,b: 1., neighbors=((1,), (0,)), charge=lambda i: 0.)
    for numbers in [(56, 9), (72, 9), (89, 9), (57, 89)]:
        record = _gfnff_periodic_bond_record(numbers, synthons, 0, 1, 2.75)
        assert record['r0_angstrom'] > 0.
        assert record['r0_angstrom'] != 2.75
        assert record['source'] == 'ZAFF_GFNFF_680_BONDED_CM5_TRANSFER.v1'
        assert 'lanthanide_reference' not in record


def test_explicit_lanthanide_eeq_hybrid_has_no_electrostatic_double_counting():
    from matrix_architect.gfnff_compiler import (
        GfnffPreparedCoordinationLayer, attach_gfnff_components_to_zaff,
        update_gfnff_lanthanide_eeq_layer,
    )
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_zaff.seed_runtime import ZaffSeedDynamicsRuntime
    xyz = np.array(((0., 0., 0.), (2.1, .1, -.02)))
    seed = compile_zaff_seed_model(('La', 'F'), xyz, cm5_charges=(.8, -.8),
        mayer_bond_orders={(0, 1): .7})
    updated = update_gfnff_lanthanide_eeq_layer((57, 9), _reference_eeq_layer())
    model = attach_gfnff_components_to_zaff(seed, components=('eeq',),
        coordination=GfnffPreparedCoordinationLayer(np.array((2.5, 1.2))), eeq=updated)
    assert model['gfnff_eeq']['parameter_source'] == updated.parameter_source
    runtime = ZaffSeedDynamicsRuntime(model)
    result = runtime.evaluate(xyz)
    assert result.execution['electrostatic_evaluation_count'] == 0
    assert result.execution['gfnff_eeq_evaluation_count'] == 1
    assert model['synthon_type_keys'] == seed['synthon_type_keys']
    assert model['bonds'] == seed['bonds']
    assert model['nonbonded_atoms'] == seed['nonbonded_atoms']
    assert runtime.electrostatic_excluded_pairs == ()
    eeq_result = runtime.gfnff_eeq.evaluate(xyz/BOHR_TO_ANGSTROM)
    assert np.sum(eeq_result.charges) == pytest.approx(0., abs=1.e-12)
    direction = np.array(((.2, -.1, .3), (-.4, .3, -.1)))
    step = 1e-5
    plus = runtime.evaluate(xyz+step*direction*BOHR_TO_ANGSTROM)
    minus = runtime.evaluate(xyz-step*direction*BOHR_TO_ANGSTROM)
    assert result.gradient_hartree_per_bohr @ direction.ravel() == pytest.approx(
        (plus.energy_hartree-minus.energy_hartree)/(2*step), abs=3e-9, rel=3e-6)
    np.testing.assert_allclose(runtime.hessian_vector_product(xyz,direction),
        (plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step),
        atol=3e-8, rtol=3e-6)


def test_lanthanide_eeq_delta_rejects_invalid_width_and_source():
    from matrix_architect.gfnff_compiler import update_gfnff_lanthanide_eeq_layer
    reference = _reference_eeq_layer()
    with pytest.raises(ValueError, match='Gaussian width'):
        update_gfnff_lanthanide_eeq_layer((57, 9), replace(reference,
            gaussian_alpha_bohr2=np.array((.001, 1.067014**2))))
    with pytest.raises(ValueError, match='source layer'):
        update_gfnff_lanthanide_eeq_layer((57, 9), replace(reference, parameter_source='unknown'))


def test_periodic_donor_selection_is_explicit_and_never_implicit_fallback():
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    xyz=np.array(((0.,0.,0.),(2.1,0.,0.)))
    canonical=compile_zaff_seed_model(('La','F'),xyz,cm5_charges=(.8,-.8),mayer_bond_orders={(0,1):.7})
    transferred=compile_zaff_seed_model(('La','F'),xyz,cm5_charges=(.8,-.8),mayer_bond_orders={(0,1):.7},periodic_bond_prior='gfnff680')
    assert canonical['bonds'][0]['source'] != transferred['bonds'][0]['source']
    assert transferred['bonds'][0]['source']=='ZAFF_GFNFF_680_BONDED_CM5_TRANSFER.v1'
    with pytest.raises(ValueError,match='periodic bond prior'):
        compile_zaff_seed_model(('La','F'),xyz,periodic_bond_prior='unknown')
    with pytest.raises(ValueError,match='one periodic reference source'):
        compile_zaff_seed_model(('La','F'),xyz,periodic_bond_prior='gfnff680',periodic_local_reference_angstrom=xyz)
