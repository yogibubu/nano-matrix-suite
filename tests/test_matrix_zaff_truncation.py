from matrix_zaff.truncation import ZaffTruncationPolicy, zaff_truncation_contract


def test_zaff_zoom_levels_keep_complete_harmonic_field():
    level0 = ZaffTruncationPolicy.named("ZAFF0")
    level1 = ZaffTruncationPolicy.named("ZAFF1")
    level2 = ZaffTruncationPolicy.named("ZAFF2")
    level3 = ZaffTruncationPolicy.named("ZAFF3")

    assert level0.level == "RIGID_TORSIONAL"
    assert level0.include_offdiagonal_quadratic is False
    assert level1.level == "GEMINAL_XH_DIAGONAL"
    assert level1.include_physical_diagonal is True
    assert level1.include_offdiagonal_quadratic is False
    assert level2.include_offdiagonal_quadratic is True
    assert level2.include_physical_diagonal is True
    assert level2.include_semidiagonal_cubic is False
    assert level3.include_coupled_terms is True


def test_zaff_contract_separates_zoom_levels_from_taylor_diagnostics():
    contract = zaff_truncation_contract()
    assert contract["zoom_levels_low_to_high"] == [
        "ZAFF0",
        "ZAFF1",
        "ZAFF2",
        "ZAFF3",
    ]
    assert "DIAGONAL_HARMONIC" in contract["diagnostic_taylor_levels"]
    assert "COMPLETE_FITTED_QUADRATIC_FIELD" in contract["harmonic_invariant"]
    assert "RIGID_GEOMETRY" in contract["level0_contract"]
    assert "GEMINAL_XH" in contract["level1_contract"]
    assert "DE_FROM_ZAFF_LIBRARY" in contract["level1_stretches"]
