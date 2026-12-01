from __future__ import annotations

from matrix_architect import build_synthon_parameter_table


def test_builder_preserves_raw_record_and_marks_missing_parameters_pending() -> None:
    table = build_synthon_parameter_table(
        [
            {
                "identifier": "LCB26:gly",
                "source_library": "LCB26",
                "geometry_sha256": "a" * 64,
                "synthon_descriptors": [
                    {"atom": 1, "atomic_number": 6, "cm5_charge_e": 0.1, "zeff_normalized": 0.2}
                ],
            }
        ]
    )
    assert table["raw_records_immutable"] is True
    assert table["rows"][0]["status"] == "PARAMETERS_PENDING"
    assert table["pending_rows"] == ["LCB26:gly:1"]
