from __future__ import annotations

from matrix_core import MachineLimits, MatrixEnvironment, RemoteMachine
from matrix_seraph import resolve_link_backend_selection


def _environment(*engines: str) -> MatrixEnvironment:
    return MatrixEnvironment(
        matrix_root="/matrix",
        projects_root="/projects",
        programs=(),
        local_limits=MachineLimits(),
        remote_machines=(
            RemoteMachine("mac-studio", "mac-studio", engines=engines),
        ),
    )


def test_seraph_l0_backend_selection_reuses_keymaker_registry_for_link():
    selection = resolve_link_backend_selection(
        _environment("orca", "g16"),
        level="L0",
    )
    assert selection["schema"] == "matrix.seraph.link_backend_selection.v1"
    assert selection["owner"] == "matrix-qm capability registry"
    assert selection["consumer"] == "LINK"
    assert selection["method"] == "B3LYP"
    assert selection["backend"] == "g16"
    assert selection["requires_confirmation"] is False


def test_seraph_l1_preserves_explicit_backend_when_capability_is_verified():
    selection = resolve_link_backend_selection(
        _environment("orca", "g16"),
        level="L1",
        requested_backend="orca",
    )
    assert selection["method"] == "revDSD-PBEP86"
    assert selection["backend"] == "orca"
    assert selection["derivative_support"] == "analytic"
