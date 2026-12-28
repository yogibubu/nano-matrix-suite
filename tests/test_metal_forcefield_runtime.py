"""Verify native nano-MATRIX consumers against the independently fitted fields."""
from copy import deepcopy
import hashlib,json
from pathlib import Path
import numpy as np
import pytest
from matrix_zaff.metal_contact import metal_contact_contribution
from matrix_zaff.seed_runtime import (ZaffSeedDynamicsRuntime,evaluate_zaff_seed_energy,
 evaluate_zaff_fast_rigid_torsional_batch_energies,ZAFF_FAST_RIGID_TORSIONAL_ZOOM)
from matrix_architect.metal_protocol import prepare_metal_cluster_adsorption
from matrix_core.calculation_protocols import load_calculation_protocol_atlas
from matrix_core.zaff_field_contract import ZaffOperationalFieldContract,require_zaff_consumer

ROOT=Path(__file__).parent/'fixtures/metal_forcefield'
BOHR=.529177210903


def fixture(element):
    data=json.loads((ROOT/(element+'.json')).read_text())
    return data,np.array(data['coordinates_angstrom'])


@pytest.mark.parametrize('element',['Ag','Au'])
def test_fitted_energy_native_gradient_hvp_and_batch(element):
    data,xyz=fixture(element);model=data['model']
    energy,gradient=metal_contact_contribution(model,xyz,gradient=True)
    assert energy==pytest.approx(data['expected_contact_hartree'],abs=2e-8)
    runtime=ZaffSeedDynamicsRuntime(model,zoom_level=ZAFF_FAST_RIGID_TORSIONAL_ZOOM)
    result=runtime.evaluate(xyz)
    background=deepcopy(model);background.pop('metal_ligand_contacts')
    plain=evaluate_zaff_seed_energy(background,xyz,zoom_level=ZAFF_FAST_RIGID_TORSIONAL_ZOOM)[0]
    assert result.energy_hartree-plain==pytest.approx(energy,abs=2e-10)
    assert evaluate_zaff_seed_energy(model,xyz,zoom_level=ZAFF_FAST_RIGID_TORSIONAL_ZOOM)[0]==pytest.approx(result.energy_hartree,abs=2e-10)
    v=np.random.default_rng(42).normal(size=xyz.shape);h=1e-5
    plus=runtime.evaluate(xyz+h*BOHR*v);minus=runtime.evaluate(xyz-h*BOHR*v)
    derivative=(plus.energy_hartree-minus.energy_hartree)/(2*h)
    assert derivative==pytest.approx(float(result.gradient_hartree_per_bohr@v.ravel()),abs=2e-7)
    numeric=(plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*h)
    hv=runtime.hessian_vector_product(xyz,v)
    np.testing.assert_allclose(hv.ravel(),numeric.ravel(),atol=2e-6,rtol=2e-6)
    batch=evaluate_zaff_fast_rigid_torsional_batch_energies(model,np.array([xyz,xyz+.1]))
    np.testing.assert_allclose(batch,[result.energy_hartree]*2,atol=2e-10)
    np.testing.assert_allclose(gradient.reshape(-1,3).sum(0),0.,atol=2e-10)


def test_dense_hessian_on_single_metal_matches_Hv():
    data,xyz=fixture('Ag');model=data['model'];keep=12
    model['atoms']=model['atoms'][:keep];model['nonbonded_atoms']=model['nonbonded_atoms'][:keep]
    model['metallic_clusters'][0]['atoms']=[11];model['metal_ligand_contacts'][0]['metal_atoms']=[11]
    xyz=xyz[:keep];runtime=ZaffSeedDynamicsRuntime(model)
    result=runtime.energy_gradient_hessian(xyz)
    vector=np.random.default_rng(9).normal(size=xyz.shape)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2@vector.ravel(),runtime.hessian_vector_product(xyz,vector),atol=2e-8)
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2,result.hessian_hartree_per_bohr2.T,atol=1e-10)


def test_keymaker_registered_rigid_plan_does_not_authorize_electronic_jobs():
    data,xyz=fixture('Ag');model=data['model']
    atlas=load_calculation_protocol_atlas()
    route=atlas.resolve_keymaker_action('prediction_assignment','architect.metal_cluster_adsorption')
    assert route.protocol_id=='field.metal_cluster_adsorption.v1'
    plan=prepare_metal_cluster_adsorption(model,xyz)
    assert plan['runtime_model']==model
    assert plan['electronic_refinement']['launch'] is False
    assert plan['electronic_refinement']['authorized'] is False
    assert plan['coordinate_policy']['metal']=='RIGID_CORE'
    assert len(plan['model_sha256'])==64


@pytest.mark.parametrize('element', ['Ag', 'Au'])
def test_one_immutable_field_survives_all_native_consumer_boundaries(element):
    data,xyz=fixture(element);model=data['model'];digest=hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest()
    field=ZaffOperationalFieldContract(field_id='test-gupta-cappelli',level='ZAFF0',atoms=tuple(model['atoms']),
        reference_geometry_angstrom=tuple(map(tuple,xyz)),esalci_definition_sha256=digest,esalci_basis_sha256=digest,
        gaussian_charges=tuple(dict(atom=i,charge=p['atomic_charge']) for i,p in enumerate(model['nonbonded_atoms'])),
        bond_orders=(),bonded_terms=({'family':'RIGID_LIGAND_CONSTRAINT'},),
        nonbonded_terms=({'family':'GUPTA_CAPPELLI_CONTACT','units':'atomic'},),switch_functions=(),
        electronic_provenance={'source':'existing_saved_references'},fit_policy={'kind':'residual_above_fixed_host'},
        pruning_policy={'kind':'retain_all_fitted_terms'},certificates=({'passed':True,'scope':'test_boundary_fixture'},),
        runtime_payload={'seed_model':model})
    energies=[]
    for consumer in ['LINK','TRINITY','SENTINEL','KINETICS']:
        verified=require_zaff_consumer(field,consumer)
        energies.append(evaluate_zaff_seed_energy(verified.runtime_payload['seed_model'],xyz)[0])
    np.testing.assert_allclose(energies,[energies[0]]*4,atol=0.)


def test_rejects_double_polarization_or_charge_mismatch():
    data,xyz=fixture('Ag');bad=deepcopy(data['model']);bad['charge_response']['default_model']='variational_qeq_sqe'
    with pytest.raises(ValueError,match='frozen Gaussian'):ZaffSeedDynamicsRuntime(bad)
    bad=deepcopy(data['model']);bad['nonbonded_atoms'][0]['atomic_charge']+=.1
    with pytest.raises(ValueError,match='charges differ'):ZaffSeedDynamicsRuntime(bad)


def test_nitrogen_lone_pair_angle_sets_the_bond_direction():
    from matrix_zaff.metal_contact import _energy
    data,xyz=fixture('Au');record=deepcopy(data['model']['metal_ligand_contacts'][0])
    record['metal_atoms']=[11];record['ligand_charges_e']=[0.]*11
    record['parameters']['eps']=0.;record['parameters']['pi_C6']=0.
    mol=xyz[:11];ni,c1,c2=record['lone_pair_indices']
    v1=mol[c1]-mol[ni];v2=mol[c2]-mol[ni]
    u=-(v1/np.linalg.norm(v1)+v2/np.linalg.norm(v2));u/=np.linalg.norm(u)
    normal=np.cross(v1,v2);normal/=np.linalg.norm(normal)
    p=record['parameters'];re=1.5*p['Re3']-.5*p['Re9'];depth=1.5*p['D3']-.5*p['D9']
    for theta,weight in [(0.,1.),(np.pi/4,.25),(np.pi/2,0.),(np.pi,0.)]:
        core=mol[ni]+re*(np.cos(theta)*u+np.sin(theta)*normal)
        energy=float(_energy(record,np.vstack([mol,core])))*627.5094740631
        assert energy==pytest.approx(-depth*weight,abs=1e-10)
