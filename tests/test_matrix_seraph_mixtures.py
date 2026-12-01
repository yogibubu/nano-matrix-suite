from __future__ import annotations

import numpy as np
import pytest

from matrix_seraph import (
    MixedRigidPoseSpace,
    SeraphComponent,
    SeraphMixtureBuilder,
    SeraphMixtureRequest,
    resident_solvent_template,
    write_seraph_mixture_build,
)
from matrix_zaff import available_resident_ions
from matrix_gui.owner_engines.seraph_workflow import KeymakerSeraphWorkflow


def _solute():
    return (
        ("O", "H", "H"),
        np.asarray(
            (
                (0.0, 0.0, 0.0),
                (0.9572, 0.0, 0.0),
                (-0.239987, 0.926627, 0.0),
            )
        ),
        np.asarray((-0.848448, 0.424224, 0.424224)),
    )


def test_seraph_interleaves_solvent_and_cosolvent_with_exact_composition(tmp_path):
    elements, coordinates, charges = _solute()
    request = SeraphMixtureRequest(
        solute_elements=elements,
        solute_coordinates_angstrom=coordinates,
        solute_charges_e=charges,
        components=(
            SeraphComponent(resident_solvent_template("water"), 2, "solvent"),
            SeraphComponent(resident_solvent_template("methanol"), 1, "cosolvent"),
        ),
        expected_total_charge=0,
        candidates_per_step=16,
        seed=19,
    )
    assert request.mixed_pose_space.active_variables == 18
    build = SeraphMixtureBuilder(request).build()
    assert build.molecule_count == 3
    assert build.molecule_component_indices == (0, 1, 0)
    assert [item["realized_count"] for item in build.handoff["components"]] == [2, 1]
    assert build.handoff["boundary_conditions"] == "NPBC"
    assert build.handoff["continuity_contract"] == "nano-matrix.scientific-contract.v1"
    paths = write_seraph_mixture_build(build, tmp_path)
    assert "molecules=3 charge=0 NPBC" in (
        tmp_path / "seraph-mixture.xyz"
    ).read_text(encoding="utf-8")
    assert paths["manifest"].endswith("seraph-mixture.json")


def test_mixed_rigid_pose_space_keeps_species_independent():
    space = MixedRigidPoseSpace(
        (
            SeraphComponent(resident_solvent_template("water"), 1),
            SeraphComponent(resident_solvent_template("methanol"), 1, "cosolvent"),
        )
    )
    assert space.active_variables == 12
    assert space.fragment_names == ("water", "methanol")
    assert space.fragment_atom_counts == (3, 6)
    fragments = space.realize(np.zeros(space.active_variables))
    assert [fragment.shape for fragment in fragments] == [(3, 3), (6, 3)]
    assert space.realize_flat(np.zeros(space.active_variables)).shape == (9, 3)


def test_seraph_resident_ions_and_charge_balance_are_explicit():
    assert {"sodium", "chloride"} <= set(available_resident_ions())
    elements, coordinates, charges = _solute()
    components = (
        SeraphComponent(resident_solvent_template("Na+"), 1, "cation"),
        SeraphComponent(resident_solvent_template("Cl-"), 1, "anion"),
    )
    request = SeraphMixtureRequest(
        solute_elements=elements,
        solute_coordinates_angstrom=coordinates,
        solute_charges_e=charges,
        components=components,
        expected_total_charge=0,
        candidates_per_step=16,
    )
    build = SeraphMixtureBuilder(request).build()
    assert build.handoff["total_charge"] == 0
    assert build.combined_elements[-2:] == ("Na", "Cl")
    with pytest.raises(ValueError, match="expected_total_charge"):
        SeraphMixtureRequest(
            solute_elements=elements,
            solute_coordinates_angstrom=coordinates,
            solute_charges_e=charges,
            components=(components[0],),
            expected_total_charge=0,
        )


def test_keymaker_routes_finite_mixtures_away_from_seraph(tmp_path):
    workflow = KeymakerSeraphWorkflow(tmp_path)
    with pytest.raises(ValueError, match="SENTINEL.*CYPHER.*LINK"):
        workflow.update(
            "components",
            {
                "components": [
                    {"name": "water", "count": 1, "role": "solvent"},
                    {"name": "methanol", "count": 1, "role": "cosolvent"},
                ]
            },
        )
