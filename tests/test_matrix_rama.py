from __future__ import annotations

import json

import numpy as np

from matrix_rama import (
    RAMA_CYPHER_HANDOFF_SCHEMA,
    RAMA_PATH_SCHEMA,
    ReactionPathCandidate,
    ReactionPathEnsemble,
    ReactionMinimum,
    TorsionProfile,
    build_sentinel_request,
    candidate_minimum_pairs,
    union_sonic_contracts,
    validate_continuous_torsion_sequences,
    refine_torsional_string,
    required_low_energy_connections,
    write_connection_network_bundle,
    write_connection_network_figure,
)


def test_rama_reuses_sentinel_coordinate_normalization_and_builds_cypher_handoff():
    path = ReactionPathCandidate(
        path_id="path-1",
        start_id="min-1",
        end_id="min-2",
        images_angstrom=np.zeros((3, 2, 3)),
        active_atoms=(1, 2),
        ts_image_index=1,
        energies_hartree=(-1.0, -0.8, -0.9),
    )
    ensemble = ReactionPathEnsemble(
        run_id="run-1",
        paths=(path,),
        coordinate_contract={
            "active_variables": {
                "variable_labels": ["r_active"],
                "variables": [{"name": "r_active", "kind": "sonic", "coordinate": "Stre0001"}],
            }
        },
    )

    assert ensemble.schema == RAMA_PATH_SCHEMA
    assert ensemble.coordinate_specs[0].coordinate == "Stre0001"
    handoff = ensemble.cypher_handoff()
    assert handoff["schema"] == RAMA_CYPHER_HANDOFF_SCHEMA
    assert handoff["paths"][0]["ts_image_index"] == 1


def test_rama_rejects_nonfinite_or_out_of_range_paths():
    try:
        ReactionPathCandidate(
            path_id="path-1",
            start_id="min-1",
            end_id="min-2",
            images_angstrom=np.full((2, 2, 3), np.nan),
        )
    except ValueError as error:
        assert "finite" in str(error)
    else:
        raise AssertionError("nonfinite RAMA paths must be rejected")


def test_rama_builds_the_existing_link_sentinel_request_envelope():
    ensemble = ReactionPathEnsemble(
        run_id="run-2",
        paths=(),
        coordinate_contract={"active_variables": {"variable_labels": ["q"], "reference_values": [0.0]}},
    )
    request = build_sentinel_request(
        ensemble,
        [{"point_id": "p0", "requested_properties": ["energy"]}],
    )
    assert request["schema"] == "matrix.link.sentinel.request.v1"
    assert request["sender"] == "LINK"
    assert request["receiver"] == "SENTINEL"
    assert len(request["coordinate_contract_sha256"]) == 64


def test_rama_generates_ranked_edges_from_an_existing_minima_ensemble():
    minima = tuple(
        ReactionMinimum(
            minimum_id=f"m{index}",
            atoms=("H",),
            coordinates_angstrom=np.array([[float(index), 0.0, 0.0]]),
            energy_hartree=-1.0 + index * 0.01,
        )
        for index in range(3)
    )
    assert candidate_minimum_pairs(minima, maximum_pairs=2) == (("m0", "m1"), ("m0", "m2"))


def test_rama_unions_sonic_contracts_by_stable_coordinate_labels():
    merged = union_sonic_contracts(
        [
            {"sonic": {"labels": ["q1"], "reference_values": [1.0]}},
            {"sonic": {"labels": ["q1", "q2"], "reference_values": [2.0, 3.0]}},
        ]
    )
    assert merged["sonic"] == {"labels": ["q1", "q2"], "reference_values": [1.0, 3.0]}


def test_torsional_string_keeps_endpoints_and_wraps_periodic_angles():
    path = np.array([
        [-np.pi + 0.15],
        [-np.pi + 0.35],
        [np.pi - 0.35],
        [np.pi - 0.15],
    ])

    def evaluate(q):
        return float(1.0 - np.cos(q[0])), [np.sin(q[0])]

    result = refine_torsional_string(
        path, evaluate, max_iterations=4, step_size=0.05, tolerance=1.0e-12
    )

    np.testing.assert_array_equal(result.images[[0, -1]], path[[0, -1]])
    assert np.all(result.images >= -np.pi)
    assert np.all(result.images < np.pi)
    assert result.energies.shape == (len(path),)


def test_torsional_string_rejects_gradient_dimension_mismatch():
    with np.testing.assert_raises(ValueError):
        refine_torsional_string(
            np.zeros((3, 2)), lambda q: (0.0, [0.0]), max_iterations=1
        )


def test_rama_writes_connection_network_figure(tmp_path):
    path = ReactionPathCandidate(
        path_id="edge-1",
        start_id="m0",
        end_id="m1",
        images_angstrom=np.zeros((3, 1, 3)),
        energies_hartree=(-1.0, -0.8, -0.95),
    )
    ensemble = ReactionPathEnsemble(
        run_id="figure-run",
        paths=(path,),
        coordinate_contract={},
        metadata={"minimum_energies_hartree": {"m0": -1.0, "m1": -0.9}},
    )
    output = write_connection_network_figure(ensemble, tmp_path / "network.png")
    assert output.is_file()
    assert output.with_suffix(".png.json").is_file()


def test_rama_figure_uses_energy_rank_names_and_keeps_internal_ids_in_sidecar(tmp_path):
    paths = (
        ReactionPathCandidate(
            path_id="certified",
            start_id="seed-17",
            end_id="archive-alpha",
            images_angstrom=np.zeros((3, 1, 3)),
            ts_image_index=1,
            energies_hartree=(-1.0, -0.75, -0.9),
            metadata={"imaginary_frequency_count": 1},
        ),
        ReactionPathCandidate(
            path_id="formal",
            start_id="archive-alpha",
            end_id="seed-3",
            images_angstrom=np.zeros((3, 1, 3)),
            metadata={"formal_connection": True},
        ),
    )
    ensemble = ReactionPathEnsemble(
        run_id="editorial-figure",
        paths=paths,
        coordinate_contract={},
        metadata={
            "minimum_energies_hartree": {
                "archive-alpha": -0.9,
                "seed-17": -1.0,
                "seed-3": -0.8,
            },
            "minimum_torsions_deg": {
                "archive-alpha": [10.0, 20.0, 30.0],
                "seed-17": [40.0, 50.0, 60.0],
                "seed-3": [70.0, 80.0, 90.0],
            },
            "minimum_torsion_labels": ["tau-a", "tau-b", "CCOH"],
            "emphasized_torsion": "CCOH",
        },
    )

    output = write_connection_network_figure(ensemble, tmp_path / "network.svg")
    sidecar = json.loads(output.with_suffix(".svg.json").read_text())

    assert sidecar["minimum_name_by_internal_id"] == {
        "seed-17": "M1",
        "archive-alpha": "M2",
        "seed-3": "M3",
    }
    assert sidecar["emphasized_torsion_index"] == 2
    assert [row["minimum_name"] for row in sidecar["minimum_rows"]] == ["M1", "M2", "M3"]
    assert [edge["status"] for edge in sidecar["edges"]] == ["confirmed", "formal"]
    assert "NaN" not in output.with_suffix(".svg.json").read_text()


def test_rama_final_search_bundle_writes_raster_and_vector_outputs(tmp_path):
    ensemble = ReactionPathEnsemble(
        run_id="bundle",
        paths=(),
        coordinate_contract={},
        metadata={"minimum_energies_hartree": {"internal": -1.0}},
    )

    outputs = write_connection_network_bundle(ensemble, tmp_path)

    assert [path.suffix for path in outputs] == [".png", ".pdf", ".svg"]
    assert all(path.is_file() for path in outputs)
    assert all(path.with_suffix(path.suffix + ".json").is_file() for path in outputs)


def test_torsion_profiles_separate_stiff_wells_and_derive_periodicity_from_substitution():
    soft = TorsionProfile(
        label="soft",
        central_bond_order=1.0,
        left_substituent_count=3,
        right_substituent_count=2,
    )
    stiff = TorsionProfile(
        label="stiff",
        central_bond_order=1.4,
        left_substituent_count=2,
        right_substituent_count=2,
    )
    unusual_stiff = TorsionProfile(
        label="stiff-threefold",
        central_bond_order=1.3,
        left_substituent_count=3,
        right_substituent_count=1,
    )

    assert soft.stiffness() == "soft"
    assert soft.periodicity() == 3
    assert stiff.stiffness() == "stiff"
    assert stiff.periodicity() == 2
    assert unusual_stiff.stiffness() == "stiff"
    assert unusual_stiff.periodicity() == 3


def test_candidate_pairs_do_not_cross_distinct_stiff_torsion_wells():
    minima = tuple(
        ReactionMinimum(
            minimum_id=minimum_id,
            atoms=("H",),
            coordinates_angstrom=np.array([[coordinate, 0.0, 0.0]]),
            energy_hartree=energy,
        )
        for minimum_id, coordinate, energy in (
            ("absolute", 0.0, -2.0),
            ("same-well", 1.0, -1.9),
            ("other-well", 2.0, -1.8),
        )
    )
    profile = TorsionProfile(
        label="central",
        central_bond_order=1.5,
        left_substituent_count=2,
        right_substituent_count=2,
    )

    pairs = candidate_minimum_pairs(
        minima,
        minimum_torsions_deg={
            "absolute": [5.0],
            "same-well": [-10.0],
            "other-well": [175.0],
        },
        torsion_profiles=[profile],
    )

    assert pairs == (("absolute", "same-well"),)


def test_connectivity_audit_requires_a_spanning_network_inside_each_stiff_family():
    profiles = (
        TorsionProfile("soft-a", 1.0, 3, 2),
        TorsionProfile("soft-b", 1.0, 2, 2),
        TorsionProfile("stiff", 1.4, 2, 2),
    )
    torsions = {
        "m1": [-180.0, 122.0, 0.0],
        "m2": [0.0, 121.0, 0.0],
        "m3": [29.0, 8.0, 0.0],
        "m4": [-29.0, -128.0, 0.0],
        "m5": [180.0, 122.0, 180.0],
        "m6": [94.0, 126.0, -173.0],
        "m7": [0.0, 116.0, -180.0],
    }
    families = {"m1": 1, "m2": 1, "m3": 1, "m4": 1, "m5": 2, "m6": 2, "m7": 2}

    required = required_low_energy_connections(
        torsions,
        profiles,
        families,
        confirmed_pairs=(("m2", "m4"), ("m5", "m6"), ("m6", "m7")),
    )

    assert required == (("m2", "m3"), ("m1", "m2"))


def test_torsion_sequence_requires_terminal_to_terminal_atom_continuity():
    continuous = (
        TorsionProfile("HNCC", 1.0, 2, 3, atoms=(9, 8, 5, 1)),
        TorsionProfile("NCCO", 1.0, 3, 2, atoms=(8, 5, 1, 3)),
        TorsionProfile("CCOH", 1.3, 2, 1, atoms=(5, 1, 3, 4)),
    )
    validate_continuous_torsion_sequences(continuous)

    with np.testing.assert_raises_regex(ValueError, "not atomically continuous"):
        validate_continuous_torsion_sequences((continuous[1], continuous[0], continuous[2]))
