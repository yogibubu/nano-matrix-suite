from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from matrix_chem import (
    CM5ChargeResponseChannel,
    prepare_cm5_charge_response_model,
    prepare_cm5_hydrogen_bond_charge_model,
)


@dataclass
class _StaticResponse:
    intrinsic_charges_e: np.ndarray
    polarization_delta_e: np.ndarray
    charge_transfer_delta_e: np.ndarray

    def evaluate(self, _coordinates):
        return self


def test_directional_channels_compose_over_one_immutable_cm5_baseline() -> None:
    intrinsic = np.asarray((-0.4, 0.2, 0.2))
    hydrogen_bond = _StaticResponse(
        intrinsic,
        np.asarray((-0.02, 0.01, 0.01)),
        np.asarray((0.01, -0.01, 0.0)),
    )
    chalcogen_bond = _StaticResponse(
        intrinsic,
        np.asarray((0.0, -0.01, 0.01)),
        np.asarray((-0.02, 0.0, 0.02)),
    )
    model = prepare_cm5_charge_response_model(
        intrinsic,
        (
            ("hydrogen-bond", hydrogen_bond),
            CM5ChargeResponseChannel("chalcogen_bond", chalcogen_bond),
        ),
    )
    result = model.evaluate(np.zeros((3, 3)))

    assert tuple(item.kind for item in result.contributions) == (
        "hydrogen-bond",
        "chalcogen-bond",
    )
    np.testing.assert_allclose(result.polarization_delta_e, (-0.02, 0.0, 0.02))
    np.testing.assert_allclose(result.charge_transfer_delta_e, (-0.01, -0.01, 0.02))
    np.testing.assert_allclose(
        result.charges_e,
        intrinsic + result.polarization_delta_e + result.charge_transfer_delta_e,
    )
    np.testing.assert_allclose(model.intrinsic_charges_e, intrinsic)
    assert not model.intrinsic_charges_e.flags.writeable
    assert abs(np.sum(result.charges_e) - np.sum(intrinsic)) < 1.0e-12


def test_each_response_component_must_conserve_charge() -> None:
    model = prepare_cm5_charge_response_model(
        (0.0, 0.0),
        (
            (
                "invalid",
                _StaticResponse(
                    np.zeros(2),
                    np.asarray((0.01, 0.0)),
                    np.zeros(2),
                ),
            ),
        ),
    )

    with pytest.raises(ArithmeticError, match="polarization"):
        model.evaluate(np.zeros((2, 3)))


def test_hbond_model_is_a_compatible_general_response_channel() -> None:
    numbers = (8, 1, 1, 8, 1, 1)
    bonds = ((0, 1), (0, 2), (3, 4), (3, 5))
    coordinates = np.asarray(
        (
            (0.0000, 0.0000, 0.0000),
            (0.9572, 0.0000, 0.0000),
            (-0.2400, 0.9273, 0.0000),
            (2.8072, 0.0000, 0.0000),
            (3.7644, 0.0000, 0.0000),
            (2.5672, 0.9273, 0.0000),
        )
    )
    intrinsic = np.asarray((-0.67, 0.335, 0.335) * 2)
    hbond = prepare_cm5_hydrogen_bond_charge_model(
        numbers,
        coordinates,
        bonds,
        intrinsic,
    )
    direct = hbond.evaluate(coordinates)
    general = prepare_cm5_charge_response_model(
        intrinsic,
        (("hydrogen-bond", hbond),),
    ).evaluate(coordinates)

    np.testing.assert_allclose(general.charges_e, direct.charges_e)
    np.testing.assert_allclose(
        general.polarization_delta_e,
        direct.polarization_delta_e,
    )
    np.testing.assert_allclose(
        general.charge_transfer_delta_e,
        direct.charge_transfer_delta_e,
    )
