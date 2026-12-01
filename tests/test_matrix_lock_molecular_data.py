"""Frozen real QC data and experimental blind rows, with explicit limits."""
from pathlib import Path
from runpy import run_path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'examples/lock/molecular_tensor_validation'


def test_real_tensor_data_preserves_audited_model_failures(tmp_path):
    report=run_path(str(HERE/'tensors.py'))['qualify'](tmp_path/'tensor.json')
    stable=[r for r in report['modes'] if r['qualified']]
    rejected=[r for r in report['modes'] if not r['qualified']]
    assert len(stable)==1 and len(rejected)==2
    assert not report['complete_nmode_qualified'] and not report['covariance_available']
    assert stable[0]['basis_checks'][-1]['maximum_tensor_change_MHz']<1e-4
    assert stable[0]['maximum_averaging_correction_MHz']>1
    assert all(r['negative_leading_coefficient_path_indices'] for r in rejected)
    assert stable[0]['maximum_property_fit_error_MHz']<1e-3


def test_real_fit_sensitivity_uses_one_qm_source_and_excludes_blind_rows(tmp_path):
    report=run_path(str(HERE/'refine.py'))['run'](tmp_path/'fit.json')
    assert report['training_count']==34 and report['validation_count']==19
    assert len(report['scenarios'])==4
    for case in report['scenarios']:
        assert case['fit']['success'] and case['fit']['convergence']['converged']
        assert case['fit']['metrics']['prior_count']==0
        assert case['fit']['metrics']['predicate_count']==7
        assert len(case['bound_contacts'])==2
        assert not any(v.get('prior') for v in case['request']['variables'])
        assert case['validation_rms_MHz']<report['initial_qm_validation_rms_MHz']
        # Model inadequacy is an output, not a reason to tune the priors.
        assert case['validation_rms_MHz']>1.
    rms=np.array([case['validation_rms_MHz'] for case in report['scenarios']])
    assert np.ptp(rms)<.01


def test_molecular_confinement_check_includes_harmonic_reference():
    check=run_path(str(HERE/'tensors.py'))['nonconfining_images']
    assert not check([[1.]],[(1,)],[10.])[0][0]
    assert not check([[-4.]],[(2,)],[10.])[0][0]
    assert check([[-6.]],[(2,)],[10.])[0][0]
    assert check([[1.]],[(3,)],[10.])[0][0]
    assert not check([[0.]],[(4,)],[10.])[0][0]
