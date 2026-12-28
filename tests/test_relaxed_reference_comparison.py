"""A fair comparison must retain identical controls for the three references."""
import importlib.util
from pathlib import Path
import pytest

path = Path(__file__).parents[1]/'examples/indole_explicit_solvent/compare_relaxed_pmm_references.py'
if not path.exists():
    path = Path(__file__).parents[1]/'code/compare_relaxed_pmm_references.py'
spec = importlib.util.spec_from_file_location('relaxed_comparison_test',path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


def test_common_support_does_not_compare_different_subsets_or_fill_missing_densities():
    rows = [dict(id='A',La=dict(direct_tda_ev=1.,VAC=1.1,PCM=1.2,local=None)),
            dict(id='B',La=dict(direct_tda_ev=2.,VAC=1.8,PCM=2.3,local=2.4))]
    available = module.metrics(rows,'La','VAC')
    assert available['controls'] == 2
    assert available['MAE_ev'] == pytest.approx(.15)
    for model,error in [('VAC',.2),('PCM',.3),('local',.4)]:
        common = module.metrics(rows,'La',model,common=True)
        assert common['ids'] == ['B']
        assert common['MAE_ev'] == pytest.approx(error)
    assert module.metrics(rows[:1],'La','local')['MAE_ev'] is None
