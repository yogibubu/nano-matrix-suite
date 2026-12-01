from pathlib import Path
import runpy
import pytest
from matrix_rovib.fit_benchmark import benchmark_lam_fit


def test_complete_fit_benchmark_includes_convergence_memory_and_restart():
    surface,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    request['options']['method']='trust_region'
    report=benchmark_lam_fit(surface,request,worker_counts=(1,2),repeats=1)
    assert report['qualified']
    assert len(report['runs'])==4
    for row in report['runs']:
        assert row['traced_peak_bytes'] > 0 and row['seconds'] > 0
        if row['phase']=='accepted-restart':
            assert row['workspace_reused'] and row['hamiltonian_solves']==0
    assert all(r['speedup_vs_first_complete_fit'] is None for r in report['summaries'] if r['phase']=='accepted-restart')
    assert 'workspace_checkpoint_path' not in request['options']


@pytest.mark.parametrize('kwargs',[dict(repeats=0),dict(worker_counts=(1,1)),dict(frequency_tolerance_MHz=-1)])
def test_invalid_benchmark_budgets_rejected(kwargs):
    with pytest.raises(ValueError):benchmark_lam_fit(None,{},**kwargs)
