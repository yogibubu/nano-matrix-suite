from __future__ import annotations

import numpy as np

from matrix_chem import MolecularGeometry
from matrix_oracle import assess_initial_geometry_quality


def _water(*, source_format: str = "xyz") -> MolecularGeometry:
    return MolecularGeometry(
        atoms=("O", "H", "H"),
        coordinates_angstrom=np.asarray(
            [[0.0, 0.0, 0.0], [0.7586, 0.0, 0.5043], [-0.7586, 0.0, 0.5043]]
        ),
        source_format=source_format,
    )


def test_explicit_valid_cartesian_geometry_is_preserved() -> None:
    quality = assess_initial_geometry_quality(_water())

    assert quality.status == "GOOD_UNCHANGED"
    assert quality.good
    assert quality.reasons == ("VALID_EXPLICIT_CARTESIAN_GEOMETRY",)
    assert quality.topology_status == "ORACLE_PERCEPTION_PASS"


def test_line_notation_geometry_requires_preoptimization() -> None:
    quality = assess_initial_geometry_quality(_water(source_format="smiles"))

    assert quality.status == "PREOPTIMIZE"
    assert quality.requires_preoptimization
    assert quality.reasons == ("GENERATED_FROM_LINE_NOTATION",)
    assert quality.to_dict()["next_owner"] == "KEYMAKER/LINK"
    assert quality.to_dict()["required_handoff"] == (
        "KEYMAKER_CARTESIAN_BASIN_INITIALIZATION"
    )


def test_failed_oracle_closure_requires_preoptimization() -> None:
    quality = assess_initial_geometry_quality(
        _water(), preparation={"closure_converged": False}
    )

    assert quality.status == "PREOPTIMIZE"
    assert quality.reasons == ("ORACLE_INTERNAL_CLOSURE_NOT_CONVERGED",)


def test_declared_noncredible_cartesian_geometry_requires_architect_handoff() -> None:
    quality = assess_initial_geometry_quality(
        _water(), override="requires_preoptimization"
    )

    assert quality.status == "PREOPTIMIZE"
    assert quality.reasons == ("EXPLICIT_PREOPTIMIZATION_OVERRIDE",)
    assert quality.to_dict()["next_owner"] == "KEYMAKER/LINK"


def test_override_is_recorded_but_cannot_bypass_invalid_geometry() -> None:
    quality = assess_initial_geometry_quality(
        _water(source_format="smiles"), override="good"
    )
    assert quality.status == "GOOD_UNCHANGED"
    assert quality.override == "good"

    coincident = MolecularGeometry(
        atoms=("H", "H"),
        coordinates_angstrom=np.zeros((2, 3)),
        source_format="xyz",
    )
    invalid = assess_initial_geometry_quality(coincident, override="good")
    assert invalid.status == "INVALID"
    assert "COINCIDENT_ATOMS" in invalid.reasons


def test_quality_record_is_json_ready() -> None:
    payload = assess_initial_geometry_quality(_water()).to_dict()

    assert payload["schema"] == "matrix.oracle.initial_geometry_quality.v1"
    assert payload["owner"] == "ORACLE"
    assert payload["good"] is True
    assert payload["requires_preoptimization"] is False
