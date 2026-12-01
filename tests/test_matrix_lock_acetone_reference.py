"""Primary-data regression: acetone uses the general native ERHAM backend."""
from pathlib import Path
import runpy
import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from matrix_rovib.erham_fit import evaluate_erham_observations


@pytest.fixture(scope='module')
def primary():
    script=Path(__file__).resolve().parents[1]/'examples/lock/acetone_qm_blind/verify_erham_reference.py'
    module=runpy.run_path(str(script))
    return module,module['load_fixture'](script.with_name('erham_reference.json'))


def test_offline_source_retains_weights_blends_and_excited_state(primary):
    _,(_,_,rows,names,lines,blend,_) = primary
    assert len(rows)==876 and len(names)==38
    active=[row for row in rows if row.role=='training']
    assert len(active)==671 and len({row.feature_id for row in active})==621
    assert max(max(row.upper[0],row.lower[0]) for row in rows)==38
    assert len(lines)==len(blend)==876


def test_complete_native_spectrum_and_reference_objective(primary):
    module,(_,model,rows,_,_,blend,printed)=primary
    with threadpool_limits(limits=1):
        calculated,_=evaluate_erham_observations(model,rows)
        expected=np.array([row.frequency_MHz+printed[k]['residual'] for k,row in enumerate(rows)])
        # Four decimal places in the published transition table, not a fitted
        # tolerance or a molecule-dependent change to the Hamiltonian.
        np.testing.assert_allclose(calculated[blend==0],expected[blend==0],rtol=0,atol=5.1e-5)
        metrics,_=module['summarize'](model,tuple(r for r in rows if r.role=='training'))
    sd=np.sqrt(metrics['chi_square']/(metrics['feature_count']-40))
    assert sd==pytest.approx(2.4172771,abs=2.e-7)
