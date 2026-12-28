"""Fitting cannot inspect held-out observations or change CM5/graph contracts."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from matrix_architect.lanthanide_refinement import refine_lanthanide_seed_parameters
from matrix_architect.lanthanide_qualification import BOHR_TO_ANGSTROM as B, model_fingerprint


def _prior():
    return dict(charge_model='CM5',topology_bonds=[[0,1],[0,2],[0,3]],charge_response={'frozen':'CM5'},
        bonds=[dict(atoms=[0,i],depth_hartree=.1,d_e_hartree=.1,exponent=2.,r0_angstrom=2.2,
            functional_form='INVERSE_POWER_STRETCH',lanthanide_reference={'source':'synthetic-test'}) for i in [1,2,3]],
        angles=[dict(atoms=[1,0,2],k_hartree_per_radian2=.02,theta0_radian=2.)],
        nonbonded_atoms=[dict(atomic_charge=q,epsilon_hartree=.0001,rmin_half_angstrom=1.5) for q in [1.5,-.5,-.5,-.5]])


def _evaluate(model,xyz,*,hessian=False):
    r=xyz[1,0]/B;b=model['bonds'][0];a=model['angles'][0]
    coefficients=[b['depth_hartree'],.02*b['exponent'],.03*b['r0_angstrom'],a['k_hartree_per_radian2']]
    energy=sum(c*r**n for n,c in enumerate(coefficients,1))
    first=sum(n*c*r**(n-1) for n,c in enumerate(coefficients,1))
    gradient=np.zeros(12);gradient[3]=first
    return SimpleNamespace(energy_hartree=energy,gradient_hartree_per_bohr=gradient)


def _reference(prior):
    offsets=np.array([0.,-.005,.005,-.12,.12,-.09,-.06,-.03,.03,.06,.09])
    xyz=np.zeros((len(offsets),4,3));xyz[:,1,0]=2.2+offsets
    values=[_evaluate(prior,x) for x in xyz]
    return dict(coordinates_angstrom=xyz.tolist(),energies_hartree=[v.energy_hartree for v in values],
        gradients_hartree_per_bohr=[v.gradient_hartree_per_bohr.reshape(4,3).tolist() for v in values],
        direction_dxyz_bohr_dR_bohr=[[0.,0.,0.],[1.,0.,0.],[0.,0.,0.],[0.,0.,0.]],
        center_index=0,selection_policy='FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION')


def test_held_out_values_are_never_used_for_fitting_or_candidate_selection():
    prior=_prior();original=deepcopy(prior);reference=_reference(prior)
    indices=[0,1,2,5,6,9,10]
    a,qa=refine_lanthanide_seed_parameters(prior,reference,training_indices=indices,evaluator=_evaluate)
    poisoned=deepcopy(reference)
    for i in [3,4,7,8]:
        poisoned['energies_hartree'][i]=float('nan')
        poisoned['gradients_hartree_per_bohr'][i]=[[float('nan')]*3]*4
    b,qb=refine_lanthanide_seed_parameters(prior,poisoned,training_indices=indices,evaluator=_evaluate)
    assert qa['training_sha256']==qb['training_sha256']
    assert model_fingerprint(a)==model_fingerprint(b)
    assert qa['validation_observations_used']==qb['validation_observations_used']==0
    assert prior==original
    assert a['nonbonded_atoms']==prior['nonbonded_atoms']
    assert a['charge_response']==prior['charge_response']
    assert a['topology_bonds']==prior['topology_bonds']
    assert a['angles'][0]['theta0_radian']==prior['angles'][0]['theta0_radian']


@pytest.mark.parametrize('bad',['hybrid','topology','source','data','indices'])
def test_refinement_rejects_out_of_contract_inputs(bad):
    prior=_prior();reference=_reference(prior);indices=[0,1,2,5,6,9,10]
    if bad=='hybrid':prior['zaff_gfnff_components']={'enabled':['eeq']}
    elif bad=='topology':prior['topology_bonds']=[]
    elif bad=='source':prior['bonds'][0].pop('lanthanide_reference')
    elif bad=='data':reference['energies_hartree'][0]=float('nan')
    else:indices=[1,2,3,4,5]
    with pytest.raises(ValueError):refine_lanthanide_seed_parameters(prior,reference,training_indices=indices,evaluator=_evaluate)


def test_spf_refinement_uses_existing_native_radial_form_and_held_out_data_stays_unread():
    from matrix_architect.seed_compiler import compile_zaff_seed_model
    from matrix_architect.lanthanide_refinement import refine_lanthanide_spf_parameters
    from matrix_zaff.seed_runtime import evaluate_zaff_seed_model
    offsets=np.array([0.,-.005,.005,-.12,.12,-.09,-.06,-.03,.03,.06,.09])
    direction=np.array([[0.,0.,0.],[1.,0.,0.],[-.5,np.sqrt(3)/2,0.],[-.5,-np.sqrt(3)/2,0.]])
    xyz=(2.2+offsets)[:,None,None]*direction
    parent=compile_zaff_seed_model(('La','F','F','F'),xyz[0],cm5_charges=(1.5,-.5,-.5,-.5),
        mayer_bond_orders={(0,i):.76 for i in [1,2,3]})
    for angle in parent['angles']:angle['k_hartree_per_radian2']=1e-10
    target=deepcopy(parent)
    for bond in target['bonds']:bond.update(functional_form='SPF_INVERSE_DISTANCE',r0_angstrom=2.1,coefficients_hartree=[.2,-.05,.12])
    values=[evaluate_zaff_seed_model(target,x) for x in xyz]
    reference=dict(coordinates_angstrom=xyz.tolist(),energies_hartree=[v.energy_hartree for v in values],
        gradients_hartree_per_bohr=[v.gradient_hartree_per_bohr.reshape(4,3).tolist() for v in values],
        direction_dxyz_bohr_dR_bohr=direction.tolist(),center_index=0,minus_step_index=1,plus_step_index=2,
        offsets_angstrom=offsets.tolist(),selection_policy='FIXED_GEOMETRIC_DESIGN_NO_ZAFF_SELECTION')
    for i in [3,4,7,8]:reference['energies_hartree'][i]=float('nan')
    original=model_fingerprint(parent)
    model,report=refine_lanthanide_spf_parameters(parent,reference,training_indices=[0,1,2,5,6,9,10])
    assert model_fingerprint(parent)==original
    assert report['final_control_observations_used']==0
    assert report['candidate_model_sha256']==model_fingerprint(model)
    assert model['nonbonded_atoms']==parent['nonbonded_atoms']
    assert model['charge_response']==parent['charge_response']
    assert all(b['functional_form']=='SPF_INVERSE_DISTANCE' for b in model['bonds'])
    for r in [2.125,2.245,2.305]:
        actual=evaluate_zaff_seed_model(model,r*direction,hessian=True)
        expected=evaluate_zaff_seed_model(target,r*direction,hessian=True)
        np.testing.assert_allclose(actual.gradient_hartree_per_bohr,expected.gradient_hartree_per_bohr,atol=1e-5,rtol=0)
        assert abs(direction.ravel()@(actual.hessian_hartree_per_bohr2-expected.hessian_hartree_per_bohr2)@direction.ravel())<1e-4
