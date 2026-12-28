"""Compiled physical qualifications are artifact-specific and fail closed."""
from copy import deepcopy
import json
from importlib.resources import files

import pytest
from matrix_zaff.lanthanides import (available_qualified_lanthanide_radial_cases,
    load_qualified_lanthanide_radial_model, QualifiedLanthanideRadialModel)


CASES=('LaF3','LaCl3','GdF3','GdCl3','LuF3','LuCl3')


def test_compiled_library_contains_all_six_finitely_qualified_artifacts():
    assert set(available_qualified_lanthanide_radial_cases())==set(CASES)


@pytest.mark.parametrize('case',CASES)
def test_compiled_model_binding_and_independent_gates(case):
    runtime=load_qualified_lanthanide_radial_model(case);q=runtime.qualification
    assert q['passed'] and all(q['checks'].values())
    assert q['maximum_relative_energy_error_hartree']<=1e-4
    assert q['maximum_projected_gradient_error_hartree_per_bohr']<=1e-4
    assert q['radial_curvature_error_hartree_per_bohr2']<=1e-4
    assert not q['global_lanthanide_qualification']
    assert q['profile']=='ZAFF_CM5'
    model=runtime.model
    assert all(b['functional_form']=='SPF_INVERSE_DISTANCE' for b in model['bonds'])
    assert not set(model['lanthanide_parameter_refinement']['training_indices']) & set(q['validation_indices'])
    saved=json.dumps(model,sort_keys=True)
    center=q['reference_radius_angstrom'];value=runtime.evaluate(center)
    assert value['energy_relative_to_reference_hartree']==0.
    assert value['radial_curvature_hartree_per_bohr2']>0.
    assert json.dumps(runtime.model,sort_keys=True)==saved
    # Public snapshots cannot mutate the resident artifact.
    model['bonds'][0]['coefficients_hartree'][0]+=1.
    assert runtime.evaluate(center)==value


@pytest.mark.parametrize('case',CASES)
def test_radial_api_derivatives_and_domain(case):
    runtime=load_qualified_lanthanide_radial_model(case);q=runtime.qualification
    r=q['reference_radius_angstrom'];step=1e-5;bohr=.529177210903
    a=runtime.evaluate(r);plus=runtime.evaluate(r+step);minus=runtime.evaluate(r-step)
    assert a['radial_gradient_hartree_per_bohr']==pytest.approx(
        (plus['energy_relative_to_reference_hartree']-minus['energy_relative_to_reference_hartree'])/(2*step/bohr),abs=2e-8,rel=1e-6)
    assert a['radial_curvature_hartree_per_bohr2']==pytest.approx(
        (plus['radial_gradient_hartree_per_bohr']-minus['radial_gradient_hartree_per_bohr'])/(2*step/bohr),abs=2e-8,rel=1e-6)
    low,high=q['qualified_radius_interval_angstrom']
    for invalid in [low-1e-5,high+1e-5,float('nan'),float('inf'),True]:
        with pytest.raises(ValueError):runtime.evaluate(invalid)


@pytest.mark.parametrize('damage',['model','reference','gate'])
def test_stale_or_failed_evidence_cannot_be_loaded(damage):
    data=json.loads(files('matrix_zaff').joinpath('data/lanthanide_qualified_radial.json').read_text())
    record=deepcopy(data['cases']['LaF3'])
    if damage=='model':record['model']['bonds'][0]['coefficients_hartree'][0]+=.001
    elif damage=='reference':record['reference']['energies_hartree'][0]+=.001
    else:record['qualification']['checks']['projected_gradient']=False
    with pytest.raises(ValueError):QualifiedLanthanideRadialModel(record)
