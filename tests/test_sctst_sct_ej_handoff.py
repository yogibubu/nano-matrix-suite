import numpy as np
import pytest

from matrix_kinetics.master_equation import (
    ResolvedMicrocanonicalFlux,
    StateMeasure,
    link_sctst_sct_resolved,
)


def _flux(values):
    return ResolvedMicrocanonicalFlux(
        [100.0, 200.0, 100.0, 200.0], [0.0, 0.0, 1.0, 1.0], values,
        "separated reactants", ("SAM", "LAM", "rotation"),
        {"electronic_level": "revDSD-PBEP86-D4/jun-cc-pVTZ"},
    )


def test_resolved_sctst_sct_envelope_preserves_each_ej_state():
    local = _flux([1.0, 2.0, 3.0, 4.0])
    continuation = _flux([2.0, 1.0, 4.0, 2.0])
    linked = link_sctst_sct_resolved(local, continuation)
    np.testing.assert_allclose(linked.crp, [1.0, 1.0, 3.0, 2.0])
    assert linked.provenance["selected_sctst"] == 2
    assert linked.provenance["selected_sct"] == 2


def test_resolved_rates_require_exact_ej_grid_and_do_not_sum_j():
    states = StateMeasure(
        "I", [100.0, 200.0, 100.0, 200.0], [100.0] * 4,
        np.log([2.0, 4.0, 3.0, 5.0]), "separated reactants",
        ("SAM", "LAM", "rotation"), j=[0.0, 0.0, 1.0, 1.0],
    )
    rates = _flux([1.0, 2.0, 3.0, 4.0]).rates(states)
    assert np.all(np.isfinite(rates)) and np.all(rates > 0)
    with pytest.raises(ValueError, match="identical absolute"):
        link_sctst_sct_resolved(_flux([1, 2, 3, 4]), ResolvedMicrocanonicalFlux(
            [100, 250, 100, 250], [0, 0, 1, 1], [1, 2, 3, 4],
            "separated reactants", ("SAM", "LAM", "rotation"), {}))
