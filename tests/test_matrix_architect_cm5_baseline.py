from __future__ import annotations

import pytest

from matrix_architect import derive_cm5_intrinsic_baseline


def test_cm5_baseline_is_reversible_and_charge_conserving() -> None:
    model = derive_cm5_intrinsic_baseline(
        [0.2, -0.2], molecular_charge=0.0, response_delta_e=[0.03, -0.03]
    )
    assert model.intrinsic_charges_e == (0.17, -0.17)
    assert model.to_dict()["derivation"].startswith("INTRINSIC")


def test_cm5_baseline_rejects_nonconserving_response() -> None:
    with pytest.raises(ValueError, match="conserve"):
        derive_cm5_intrinsic_baseline(
            [0.2, -0.2], molecular_charge=0.0, response_delta_e=[0.03, 0.0]
        )
