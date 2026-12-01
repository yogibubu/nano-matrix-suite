from __future__ import annotations

import pytest

from matrix_architect.protocol import (
    GeometrySource,
    ZaffFieldLevel,
    ZaffProtocolManifest,
)


def _manifest(**overrides):
    values = {
        "molecule_id": "glycine-I",
        "geometry_source": GeometrySource.LCB25,
        "geometry_hash": "g" * 64,
        "synthon_hash": "s" * 64,
        "cm5_provenance": {"kind": "CM5"},
        "mayer_provenance": {
            "kind": "MAYER",
            "total_source": "QM_APOC_MAYER_MATRIX",
            "component_source": "ORACLE_SYNTHON_DECOMPOSITION",
        },
        "available_levels": (ZaffFieldLevel.ZERO,),
        "primitive_contract_hash": "p" * 64,
        "sonic_contract_hash": "c" * 64,
        "ring_contract_hash": "r" * 64,
        "acceptance_diagnostics": {
            "charge_conservation": True,
            "topology_synthon_identity": True,
            "derivative_checks": "PENDING",
        },
    }
    values.update(overrides)
    return ZaffProtocolManifest(**values)


def test_protocol_requires_monotonic_levels_and_provenance() -> None:
    assert _manifest().to_dict()["schema"].endswith(".v1")
    with pytest.raises(ValueError, match="monotonically"):
        _manifest(available_levels=(ZaffFieldLevel.ZERO, ZaffFieldLevel.TWO, ZaffFieldLevel.ONE))
    with pytest.raises(ValueError, match="CM5"):
        _manifest(cm5_provenance={})


def test_targeted_qm_requires_frozen_baseline_metadata() -> None:
    with pytest.raises(ValueError, match="geometry_hash"):
        _manifest(
            targeted_qm_calculations=(
                {"geometry_mode": "L0_RIGID", "terms": ["torsion"]},
            )
        )
