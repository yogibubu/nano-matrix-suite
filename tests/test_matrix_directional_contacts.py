from __future__ import annotations

import numpy as np
import pytest

from matrix_chem import (
    prepare_cm5_charge_response_model,
    prepare_cm5_directional_contact_response_model,
    perceive_directional_contacts,
)
from matrix_zaff import (
    compile_zaff_directional_exppe_contact,
    zaff_directional_charge_factor,
)
from matrix_oracle import prepare_oracle_electrostatics


@pytest.mark.parametrize(
    ("kind", "center_number"),
    (
        ("chalcogen-bond", 16),
        ("pnictogen-bond", 15),
        ("tetrel-bond", 14),
    ),
)
def test_conservative_directional_contact_recognition(kind, center_number) -> None:
    contacts = perceive_directional_contacts(
        (6, center_number, 8),
        np.asarray(((0.0, 0.0, 0.0), (1.7, 0.0, 0.0), (4.7, 0.0, 0.0))),
        ((0, 1),),
        kinds=(kind,),
    )

    assert len(contacts) == 1
    assert contacts[0].kind == kind
    assert (contacts[0].anchor, contacts[0].center, contacts[0].acceptor) == (0, 1, 2)
    assert contacts[0].angle_degrees == pytest.approx(180.0)


def test_directional_cm5_response_requires_explicit_amplitudes_and_composes() -> None:
    intrinsic = np.asarray((0.0, 0.2, -0.2))
    channel = prepare_cm5_directional_contact_response_model(
        (6, 16, 8),
        ((0, 1),),
        intrinsic,
        transfer_by_kind_e={"chalcogen-bond": 0.03},
    )
    model = prepare_cm5_charge_response_model(
        intrinsic,
        (("chalcogen-bond", channel),),
    )
    result = model.evaluate(
        np.asarray(((0.0, 0.0, 0.0), (1.7, 0.0, 0.0), (4.7, 0.0, 0.0)))
    )

    assert result.contributions[0].response.contacts[0].kind == "chalcogen-bond"
    assert result.charge_transfer_delta_e[1] > 0.0
    assert result.charge_transfer_delta_e[2] < 0.0
    assert abs(np.sum(result.charge_transfer_delta_e)) < 1.0e-12


@pytest.mark.parametrize(
    "kind",
    ("chalcogen_bond", "pnictogen_bond", "tetrel_bond"),
)
def test_zaff_compiles_supported_directional_families_without_hidden_depths(kind) -> None:
    contact = compile_zaff_directional_exppe_contact(
        kind,
        radial_scale_angstrom=3.2,
        amplitude_kcal_per_mol=1.5,
    )

    assert contact.kind == kind
    assert "supplied explicitly" in contact.source
    assert zaff_directional_charge_factor(kind, 0.2, -0.3) > 0.0


def test_oracle_exposes_additional_directional_response_without_retyping() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.7, 0.0, 0.0), (4.7, 0.0, 0.0))
    )
    result = prepare_oracle_electrostatics(
        (6, 16, 8),
        coordinates,
        directional_transfer_by_kind_e={"chalcogen-bond": 0.03},
    )

    assert result.perceived_directional_bonds[0].kind == "chalcogen-bond"
    assert result.directional_bond_cm5_response_e[1] > 0.0
    assert result.directional_bond_cm5_response_e[2] < 0.0
    assert abs(np.sum(result.directional_bond_cm5_response_e)) < 1.0e-12
