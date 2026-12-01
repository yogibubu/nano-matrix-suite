"""Saved-fit diagnostics depend on records, without molecular assumptions."""
from pathlib import Path
import runpy
import numpy as np
import pytest

analyze=runpy.run_path(str(Path(__file__).resolve().parents[1]/'examples/lock/analyze_lam_fit.py'))['analyze']


def problem():
    request=dict(observations=[dict(label=str(i),role='training' if i<2 else 'validation',frequency_MHz=float(i),
        lower=dict(J=i),upper=dict(J=i+1)) for i in range(4)])
    result=dict(status='converged',comparisons=[dict(label=str(i),role=o['role'],observed_MHz=float(i),
        calculated_minus_observed_MHz=(-1.)**i*.001,standardized_residual=(-1.)**i*.1)
        for i,o in enumerate(request['observations'])],variables=[dict(name='a',path='a',value=1.,standard_error=.2),
        dict(name='b',path='b',value=2.,standard_error=.3)],covariance=np.diag([.04,.09]).tolist(),
        correlation=np.eye(2).tolist(),predicates=[])
    linearization=dict(jacobian=np.array([[1.,0.],[0.,1.]]),data_count=np.array(2))
    return request,result,linearization


def test_group_summaries_and_weak_modes_use_saved_records():
    report=analyze(*problem())
    assert report['overall']['rms_kHz']==pytest.approx(1.)
    assert report['groups']['role']['validation']['count']==2
    assert report['overall']['mean_kHz']==0.
    assert report['weak_modes']['training']['condition_number']==1.
    assert report['count_correlations_above_095']==0


def test_incompatible_observations_are_rejected():
    request,result,linearization=problem();request['observations'][0]['frequency_MHz']=42.
    with pytest.raises(ValueError,match='values or roles differ'):analyze(request,result,linearization)
