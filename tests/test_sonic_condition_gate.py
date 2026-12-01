from types import SimpleNamespace

import numpy as np
import pytest


def _definition(*, fragment_mode="NONE"):
    return SimpleNamespace(
        reference_coordinates_angstrom=np.zeros((1, 3)),
        target_rank=2,
        fragment_mode=fragment_mode,
        semantic_diagnostics=(),
        symmetrize=False,
        point_group="C1",
        gics=(),
    )


def test_unpartitioned_sonic_condition_gate_is_reproducible(monkeypatch):
    from matrix_smith import basis_validation as module
    from matrix_smith.contracts import GICForgeContractError
    from matrix_smith.policy import MAX_UNPARTITIONED_SONIC_CONDITION

    monkeypatch.setattr(
        module,
        "build_gic_b_matrix",
        lambda *_args, **_kwargs: SimpleNamespace(rows=np.eye(2)),
    )
    monkeypatch.setattr(
        module,
        "normalized_sonic_condition_diagnostics",
        lambda *_args, **_kwargs: {
            "rank": 2,
            "condition_number": 1.01 * MAX_UNPARTITIONED_SONIC_CONDITION,
            "status": "FULL_RANK",
        },
    )

    with pytest.raises(GICForgeContractError, match="condition gate"):
        module.validate_frozen_sonic_basis(_definition(), rank_tolerance=1.0e-7)


def test_unpartitioned_sonic_condition_gate_keeps_stable_chart(monkeypatch):
    from matrix_smith import basis_validation as module
    from matrix_smith.policy import MAX_UNPARTITIONED_SONIC_CONDITION

    monkeypatch.setattr(
        module,
        "build_gic_b_matrix",
        lambda *_args, **_kwargs: SimpleNamespace(rows=np.eye(2)),
    )
    monkeypatch.setattr(
        module,
        "normalized_sonic_condition_diagnostics",
        lambda *_args, **_kwargs: {
            "rank": 2,
            "condition_number": 0.99 * MAX_UNPARTITIONED_SONIC_CONDITION,
            "status": "FULL_RANK",
        },
    )

    module.validate_frozen_sonic_basis(_definition(), rank_tolerance=1.0e-7)
