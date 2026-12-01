import json
from pathlib import Path
import pytest
from matrix_trinity.vibronic_convergence import (validate_convergence_protocol,
    assess_paired_convergence,aggregate_convergence_status,reserve_convergence_comparison,COMPONENTS)

@pytest.fixture
def protocol():
    candidates=[Path(__file__).parents[1]/"docs/protocols/native-vibronic-convergence.v1.json",
                Path(__file__).with_name("convergence-protocol.json")]
    return json.loads(next(p for p in candidates if p.exists()).read_text())

def assess(protocol,**updates):
    args=dict(protocol=protocol,component="basis",replicas=16,independent_validation=True,
              absolute_change_ess=1000,maximum_change_fraction=.001)
    mean=updates.pop("mean",0.);se=updates.pop("se",1.)
    args.update(updates)
    return assess_paired_convergence(mean,se,**args)

def test_invalid_budget(protocol):
    protocol["budgets_s_1"]["basis"]+=1
    with pytest.raises(ValueError):validate_convergence_protocol(protocol)

@pytest.mark.parametrize("updates,decision",[
    ({},"local_pass"),({"independent_validation":False},"pilot_only"),
    ({"se":1000},"sampling_unresolved"),({"mean":5000},"enlarge_model"),
    ({"absolute_change_ess":1},"sampling_unresolved"),
    ({"maximum_change_fraction":.2},"sampling_unresolved"),
    ({"replicas":8},"sampling_unresolved")])
def test_decisions(protocol,updates,decision):
    result=assess(protocol,**updates)
    assert result["decision"]==decision
    assert not result["interval_is_distribution_free"]
    assert not result["local_pass_is_global_convergence"]

def test_aggregate_requires_all_and_joint(protocol):
    assert len(aggregate_convergence_status(protocol,{})["missing_components"])==6
    evidence={c:dict(aggregate=True,independent_validation=True,successive_passes=2,
                    error_upper_s_1=1.,bound_kind="estimated") for c in COMPONENTS}
    result=aggregate_convergence_status(protocol,evidence)
    assert result["numerical_convergence_observed"] and not result["global_error_certified"]
    for item in evidence.values():item.update(bound_kind="analytic",successive_passes=0)
    assert aggregate_convergence_status(protocol,evidence)["global_error_certified"]
    evidence["mode_hierarchy"]["aggregate"]=False
    assert not aggregate_convergence_status(protocol,evidence)["numerical_convergence_observed"]

def test_ledger(protocol,tmp_path):
    path=tmp_path/"ledger.json"
    assert reserve_convergence_comparison(path,"first",protocol)==1
    assert reserve_convergence_comparison(path,"first",protocol)==1
    assert reserve_convergence_comparison(path,"second",protocol)==2
    protocol["maximum_comparisons"]=2
    with pytest.raises(ValueError):reserve_convergence_comparison(path,"third",protocol)
    path=tmp_path/"small.json"
    reserve_convergence_comparison(path,"first",protocol)
    reserve_convergence_comparison(path,"second",protocol)
    with pytest.raises(RuntimeError):reserve_convergence_comparison(path,"third",protocol)
