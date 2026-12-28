"""Every accepted harmonic truncation must preserve reference inertia."""
from types import SimpleNamespace
import pytest
from matrix_architect.compiler import _candidate_satisfies_target

@pytest.mark.parametrize('cartesian_mismatch,gf_mismatch,accepted',[(0,0,True),(1,0,False),(0,1,False),(1,1,False)])
def test_stability_cannot_be_hidden_by_small_global_error(cartesian_mismatch,gf_mismatch,accepted):
    candidate=SimpleNamespace(relative_l2_error=1e-8,sign_mismatch_count=cartesian_mismatch,
        gf_imaginary_mode_mismatch_count=gf_mismatch,
        gf_mode_overlap_metrics={'regions':{'all':{'mode_count':3,'mean_squared_overlap':1.}}},
        gf_regional_curvature_metrics={'all':{'mode_count':3,'normalized_rms':0.}})
    assert _candidate_satisfies_target(candidate,.01) is accepted
