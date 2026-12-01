"""Symbolic and indexed selectors must follow the same native eigenspaces."""
from copy import deepcopy
from pathlib import Path
from runpy import run_path
import numpy as np
import pytest
from matrix_rovib import fit_lam_assigned_spectrum
from matrix_rovib.lam_global_fit import _backend


@pytest.mark.parametrize('tracking',['overlap','labels'])
def test_symbolic_selectors_equal_initial_native_indices(tracking):
    surface,request=run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    request['options']['tracking']=tracking
    context=_backend(surface,request)
    _,_,solved,_=context['predict'](context['x0'])
    symbolic=deepcopy(request)
    for row in symbolic['observations']:
        for side in ('lower','upper'):
            old=row[side];level=solved.blocks[old['J']].levels[old['reference_index']]
            row[side]=dict(J=old['J'],Ka=level.Ka,Kc=level.Kc,
                torsional_state=level.torsional_state,lam_symmetry=level.lam_symmetry)
    indexed=fit_lam_assigned_spectrum(surface,request).payload
    labelled=fit_lam_assigned_spectrum(surface,symbolic).payload
    assert indexed['success'] and labelled['success']
    np.testing.assert_allclose([r['value'] for r in indexed['variables']],
        [r['value'] for r in labelled['variables']],atol=1e-10)
    np.testing.assert_allclose([r['calculated_MHz'] for r in indexed['comparisons']],
        [r['calculated_MHz'] for r in labelled['comparisons']],atol=1e-9)


def test_fixed_symbolic_request_can_be_evaluated_without_fitted_variables():
    surface,request=run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    context=_backend(surface,request);_,_,solved,_=context['predict'](context['x0'])
    request['variables']=[]
    for row in request['observations']:
        for side in ('lower','upper'):
            old=row[side];level=solved.blocks[old['J']].levels[old['reference_index']]
            row[side]=dict(J=old['J'],Ka=level.Ka,Kc=level.Kc,
                torsional_state=level.torsional_state,lam_symmetry=level.lam_symmetry)
    from matrix_rovib.lam_qualification import _evaluate
    value=_evaluate(surface,request)
    assert all(o[s].reference_index is not None for o in value['context']['observations'] for s in ('lower','upper'))
