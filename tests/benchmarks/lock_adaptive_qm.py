"""Reproduce synthetic n-mode selection and a native correlated-QM refinement."""
from pathlib import Path
import json
import runpy
import matrix_rovib
from matrix_rovib.adaptive_couplings import select_nmode_couplings


def main():
    out=Path('build/lock_adaptive_qm');out.mkdir(parents=True,exist_ok=True)
    surface,spec,blocks,request=runpy.run_path('tests/test_matrix_lock_adaptive_couplings.py')['problem']()
    selected=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01)
    original=matrix_rovib.fit_lam_assigned_spectrum;captured=[]
    def record(*args,**kwargs):
        result=original(*args,**kwargs);captured.append(result.payload);return result
    matrix_rovib.fit_lam_assigned_spectrum=record
    try:
        runpy.run_path('tests/test_matrix_lock_qm_subspace_fit.py')['test_native_weak_qm_direction_is_fitted_as_a_combination']()
    finally:
        matrix_rovib.fit_lam_assigned_spectrum=original
    result=captured[-1]
    qm=dict(success=result['success'],metrics=result['metrics'],variables=result['variables'],
        convergence=result['convergence'],subspaces=result['optimizer']['identifiable_subspaces'])
    report=dict(schema='matrix.lock.adaptive_qm_examples.v1',date='2026-10-19',
        coupling_selection=dict(selected.report),qm_refinement=qm,
        scope='synthetic VSCF coupling and correlated native LAM fixtures; no new experimental accuracy claim')
    (out/'adaptive_qm_examples.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(selected=selected.report['selected_blocks'],
        frequency_error_ratio=selected.report['maximum_error_ratio'],
        qm_success=qm['success'],qm_hamiltonian_solves=qm['metrics']['hamiltonian_solves'],
        experimental_rank=qm['metrics']['data_rank'],augmented_rank=qm['metrics']['augmented_rank'])))


if __name__=='__main__':main()
