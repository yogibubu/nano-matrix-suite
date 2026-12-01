import json
from pathlib import Path
from dataclasses import replace

import numpy as np
import pytest


def inputs(tmp_path, shell):
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    states = np.array([n for n in np.ndindex((shell+1,)*2) if sum(n)<=shell])
    model = HDCPolynomialEnergy(10., [100., 150.], [[1., 3.], [3., 2.]])
    weights = np.ones((8, len(states)))
    np.savez(tmp_path/'frozen_WL_measure.npz', states=states, weights=weights)
    (tmp_path/'frozen_WL_measure.json').write_text(json.dumps(dict(
        fingerprint='original_fingerprint', converged=True, measurement_complete=True)))
    np.savez(tmp_path/'wagner_request.npz', A=model.energies(states))
    return model, states, weights


def helper(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
    from qualify_adiabatic_lam_sam_oracle import portable_frozen_measure
    return portable_frozen_measure


@pytest.mark.parametrize('shell', [1, 2, 3])
def test_qualified_original_measure_is_preserved(tmp_path, monkeypatch, shell):
    model, states, weights = inputs(tmp_path, shell)
    original = (tmp_path/'frozen_WL_measure.json').read_bytes()
    actual, meta = helper(monkeypatch)(model, states, shell, tmp_path,
        reference_path=tmp_path/'wagner_request.npz', validation_path=tmp_path/'validation.json')
    np.testing.assert_array_equal(actual, weights)
    assert (tmp_path/'frozen_WL_measure.json').read_bytes() == original
    report = json.loads((tmp_path/'validation.json').read_text())
    assert report['quadratic_coefficients_identified'] == (shell>=2)


def test_changed_admitted_energies_are_rejected(tmp_path, monkeypatch):
    model, states, _ = inputs(tmp_path, 2)
    model = replace(model, fundamentals_cm=model.fundamentals_cm+.01)
    with pytest.raises(ValueError, match='changed beyond'):
        helper(monkeypatch)(model, states, 2, tmp_path,
            reference_path=tmp_path/'wagner_request.npz', validation_path=tmp_path/'validation.json')


def test_inactive_quadratic_terms_are_not_claimed_as_identified(tmp_path, monkeypatch):
    model, states, _ = inputs(tmp_path, 1)
    model = replace(model, x_matrix_cm=model.x_matrix_cm+500.)
    helper(monkeypatch)(model, states, 1, tmp_path,
        reference_path=tmp_path/'wagner_request.npz', validation_path=tmp_path/'validation.json')
    report = json.loads((tmp_path/'validation.json').read_text())
    assert not report['quadratic_coefficients_identified']
