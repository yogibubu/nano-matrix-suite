from matrix_core import validate_fragment_library_records


def test_library_contract_accepts_matching_conformer_atom_order():
    result = validate_fragment_library_records([
        {"id": "glycine", "variants": {"I": True, "II": True}, "atom_sequences": [["N", "C", "O"], ["N", "C", "O"]]},
    ], expected_variants=("I", "II"))
    assert result["valid"] is True


def test_library_contract_reports_duplicate_and_order_errors():
    result = validate_fragment_library_records([
        {"id": "alanine", "atom_sequences": [["N", "C"], ["C", "N"]]},
        {"id": "alanine", "status": "broken"},
    ])
    assert result["valid"] is False
    assert any("duplicate id" in error for error in result["errors"])
    assert any("inconsistent atom ordering" in error for error in result["errors"])
