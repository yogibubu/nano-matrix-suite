"""Public compatibility checks for the resident ZAFF runtime."""

import pytest


def test_directional_fit_keeps_the_gfnff_compatibility_name():
    import matrix_zaff

    assert (
        matrix_zaff.fit_gfnff_directional_exppe_contact
        is matrix_zaff.fit_directional_exppe_contact
    )
    assert "fit_gfnff_directional_exppe_contact" in matrix_zaff.__all__
    assert "cached_gfnff_fragment_metadata" in matrix_zaff.__all__


def test_directional_charge_factor_rejects_unsupported_kinds_and_bad_charges():
    from matrix_zaff import zaff_directional_charge_factor

    with pytest.raises(ValueError, match="H-bond and X-bond"):
        zaff_directional_charge_factor("unsupported", 0.1, -0.1)
    with pytest.raises(ValueError, match="must be finite"):
        zaff_directional_charge_factor("hbond", float("nan"), -0.1)
