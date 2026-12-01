from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matrix_core import section_content
from matrix_chem import preprocess_to_enriched_xyz
from matrix_fragments import (
    AttachmentSiteRecord,
    OverlapAssemblyError,
    assemble_overlapping_fragments,
    FragmentContractError,
    read_interaction_center_definition,
    read_fragment_records,
    read_fragment_attachment_sites,
    repair_rigid_fragment_overlaps,
    write_fragment_electronic_states,
    write_fragment_attachment_sites,
    write_fragment_build_section,
    write_interaction_center_section,
    write_fragment_plan_section,
    write_overlap_assembly,
)


def _test_molecule_path(name: str) -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "test_molecules" / "molecules" / name


def _lcb25_path(name: str) -> Path:
    return Path(__file__).resolve().parent / "fixtures" / "lcb25" / name


def test_overlap_assembly_builds_hexahelicene_from_bounded_lcb25_naphthalene(tmp_path):
    smiles = "C1=CC=C2C(=C1)C=CC3=C2C4=C(C=C3)C=CC5=C4C6=CC=CC=C6C=C5"
    result = assemble_overlapping_fragments(
        smiles,
        [_lcb25_path("naphthalene.xyz")],
        max_fragment_atoms=20,
        min_overlap_atoms=3,
    )
    xyz, manifest = write_overlap_assembly(result, tmp_path / "hexahelicene.xyz")

    assert len(result.atoms) == 42
    assert result.covered_heavy_atoms == result.target_heavy_atoms == 26
    assert len(result.steps) == 5
    assert all(step.source_atom_count == 18 for step in result.steps)
    assert all(len(step.overlap_atoms) >= 6 for step in result.steps[1:])
    assert all(step.overlap_rmsd_angstrom < 0.2 for step in result.steps[1:])
    xyz_lines = xyz.read_text(encoding="utf-8").splitlines()
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(xyz_lines) == len(result.atoms) + 2
    assert int(xyz_lines[0]) == len(result.atoms)
    assert metadata["schema"] == "oracle.xyz.assembly.v1"
    assert metadata["covered_heavy_atoms"] == 26
    assert metadata["search"] == {
        "method": "beam-search",
        "beam_width": 64,
        "fragment_workers": 1,
    }
    assert metadata["pose_optimization"]["converged"] is True
    assert metadata["quality"]["status"] == "PASS"
    assert len(metadata["atom_provenance"]) == 26
    assert all(step["source_to_target_atoms"] for step in metadata["steps"])
    assert metadata["steps"][1]["overlap_atoms"]
    assert metadata["steps"][1]["new_atoms"]


def test_overlap_assembly_can_embed_enriched_metadata(tmp_path):
    smiles = "c1ccc2ccccc2c1"
    result = assemble_overlapping_fragments(
        smiles,
        [_lcb25_path("naphthalene.xyz")],
        relax=False,
    )
    xyz, _ = write_overlap_assembly(
        result,
        tmp_path / "naphthalene.xyz",
        embed_assembly_section=True,
    )

    text = xyz.read_text(encoding="utf-8")
    assert "#ASSEMBLY" in text
    assert "[ATOM_PROVENANCE]" in text


def test_overlap_assembly_extracts_pcs2_common_subgraph_for_glucose(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = assemble_overlapping_fragments(
        "C([C@@H]1[C@H]([C@@H]([C@H]([C@H](O1)O)O)O)O)O",
        [
            root / "data/lcb26/geometries/PL2/d-xylose-aconf00.xyz",
            _lcb25_path("glycidol.xyz"),
        ],
        max_fragment_atoms=20,
        min_overlap_atoms=3,
        relax=False,
        extract_common_subgraphs=True,
    )
    _, manifest = write_overlap_assembly(result, tmp_path / "alpha-d-glucose.xyz")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))

    assert result.covered_heavy_atoms == result.target_heavy_atoms == 12
    assert len(result.steps) == 2
    assert {step.extraction for step in result.steps} == {
        "full_molecule",
        "maximum_common_subgraph",
    }
    extracted = next(
        step for step in metadata["steps"]
        if step["extraction"] == "maximum_common_subgraph"
    )
    assert len(extracted["overlap_atoms"]) >= 3
    assert 12 in extracted["new_atoms"]


def test_overlap_assembly_enforces_literal_twenty_atom_limit():
    smiles = "C1=CC=C2C(=C1)C=CC3=C2C4=C(C=C3)C=CC5=C4C6=CC=CC=C6C=C5"
    with pytest.raises(OverlapAssemblyError, match="no usable LCB25 fragment"):
        assemble_overlapping_fragments(
            smiles,
            [_lcb25_path("naphthalene.xyz")],
            max_fragment_atoms=17,
        )


def test_overlap_assembly_topology_gate_rejects_extra_heavy_edge():
    from matrix_fragments.overlap_assembly import _validate_target_topology_and_hydrogens
    from matrix_switch import parse_smiles

    target = parse_smiles("CCO")
    with pytest.raises(OverlapAssemblyError, match="immutable SWITCH target graph"):
        _validate_target_topology_and_hydrogens(
            ("C", "C", "O", "H", "H", "H", "H", "H", "H"),
            ((0, 1), (1, 2), (0, 2), (0, 3), (1, 4), (1, 5), (1, 6), (2, 7), (2, 8)),
            target,
            target_count=3,
        )


def test_overlap_assembly_cli_writes_nested_output_and_manifest(tmp_path):
    from matrix_core.cli import main

    output = tmp_path / "nested" / "hexahelicene.xyz"
    manifest = tmp_path / "metadata" / "assembly.json"
    status = main(
        [
            "fragments",
            "assemble-overlap",
            "C1=CC=C2C(=C1)C=CC3=C2C4=C(C=C3)C=CC5=C4C6=CC=CC=C6C=C5",
            str(output),
            "--fragment",
            str(_lcb25_path("naphthalene.xyz")),
            "--manifest",
            str(manifest),
            "--no-relax",
        ]
    )

    assert status == 0
    assert output.is_file()
    assert manifest.is_file()


def test_fragment_plan_requires_topology_and_synthons(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0 0 0",
                "",
                "#TOPOLOGY",
                "SCHEMA oracle.xyz.topology.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(FragmentContractError, match="missing #SYNTHONS"):
        write_fragment_plan_section(path)


def test_fragment_plan_section_preserves_existing_sections(tmp_path):
    path = tmp_path / "molecule.xyz"
    path.write_text(
        "\n".join(
            [
                "2",
                "h2",
                "H 0 0 0",
                "H 0 0 1",
                "",
                "#TOPOLOGY",
                "SCHEMA oracle.xyz.topology.v1",
                "INDEXING ATOMS=ONE_BASED",
                "[BONDS]",
                "1 2",
                "",
                "#SYNTHONS",
                "SCHEMA oracle.xyz.synthons.v1",
                "INDEXING ATOMS=ONE_BASED",
                "",
                "#GIC",
                "SCHEMA oracle.xyz.gic.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    write_fragment_plan_section(path)
    lines = path.read_text(encoding="utf-8").splitlines()

    assert section_content(lines, "GIC")[0] == "SCHEMA oracle.xyz.gic.v1"
    fragments = section_content(lines, "FRAGMENTS")
    assert fragments[0] == "SCHEMA matrix.xyz.fragments.v1"
    assert not any(line.startswith("ALIAS_SCHEMA ") for line in fragments)
    assert (
        "DEPENDENCIES TOPOLOGY=matrix.xyz.topology.v3 SYNTHONS=matrix.xyz.synthons.v4"
        in fragments
    )
    assert "PENDING ROBUST_TOPOLOGY_CONTRACT" in fragments


def test_fragment_build_materializes_components_centers_and_frames(tmp_path):
    source = tmp_path / "dimer.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "water dimer fragments",
                "O 0.00 0.00 0.00",
                "H 0.96 0.00 0.00",
                "H -0.24 0.93 0.00",
                "O 0.00 0.00 3.20",
                "H 0.96 0.00 3.20",
                "H -0.24 0.93 3.20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "dimer.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    definition = write_fragment_build_section(xyzin)
    lines = xyzin.read_text(encoding="utf-8").splitlines()
    fragments = section_content(lines, "FRAGMENTS")
    records = read_fragment_records(xyzin)

    assert definition.reference_fragment == "F001"
    assert len(definition.fragments) == 2
    assert fragments[0] == "SCHEMA matrix.xyz.fragments.v1"
    assert not any(line.startswith("ALIAS_SCHEMA ") for line in fragments)
    assert "STATUS BUILT" in fragments
    assert "FRAGMENT_COUNT 2" in fragments
    assert (
        "F001 LABEL=component_1 SIZE=3 ATOMS=1,2,3 "
        "CHARGE=UNSPECIFIED MULTIPLICITY=UNSPECIFIED"
    ) in fragments
    assert (
        "F002 LABEL=component_2 SIZE=3 ATOMS=4,5,6 "
        "CHARGE=UNSPECIFIED MULTIPLICITY=UNSPECIFIED"
    ) in fragments
    assert any(line.startswith("F001 X=") for line in fragments)
    assert any(line.startswith("F001 X=") and " Y=" in line for line in fragments)
    assert len(records) == 2
    assert records[0].atoms == (1, 2, 3)
    assert records[0].charge is None
    assert records[0].multiplicity is None

    write_fragment_electronic_states(xyzin, {"F001": (0, 1), "F002": (0, 1)})
    records = read_fragment_records(xyzin)
    assert [(record.charge, record.multiplicity) for record in records] == [(0, 1), (0, 1)]
    fragments = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "FRAGMENTS")
    assert "F001 LABEL=component_1 SIZE=3 ATOMS=1,2,3 CHARGE=0 MULTIPLICITY=1" in fragments


def test_fragment_attachment_sites_round_trip_and_survive_state_update(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    site = AttachmentSiteRecord(
        identifier="A001",
        fragment_id="F001",
        connecting_atom=1,
        leaving_atoms=(2,),
        direction=(2.0, 0.0, 0.0),
        allowed_elements=("C", "N"),
        allowed_bond_orders=(1.0, 1.5),
        label="hydroxy",
    )

    write_fragment_attachment_sites(xyzin, (site,))
    first = read_fragment_attachment_sites(xyzin)
    write_fragment_electronic_states(xyzin, {"F001": (0, 1)})
    second = read_fragment_attachment_sites(xyzin)

    assert first == second
    assert first[0].direction == pytest.approx((1.0, 0.0, 0.0))
    assert first[0].allowed_elements == ("C", "N")
    assert first[0].allowed_bond_orders == (1.0, 1.5)


def test_rigid_overlap_repair_preserves_internal_geometries():
    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [0.20, 0.0, 0.0],
            [1.16, 0.0, 0.0],
            [-0.04, 0.93, 0.0],
        ]
    )
    before = np.linalg.norm(coordinates[0] - coordinates[1])
    result = repair_rigid_fragment_overlaps(
        ("O", "H", "H", "O", "H", "H"),
        coordinates,
        ((0, 1, 2), (3, 4, 5)),
    )

    assert result.converged
    assert result.initial_deficit_angstrom > result.final_deficit_angstrom
    assert np.linalg.norm(
        result.coordinates_angstrom[0] - result.coordinates_angstrom[1]
    ) == pytest.approx(before)


def test_fragment_workflow_handles_non_covalent_formic_acid_water_probe(tmp_path):
    source = tmp_path / "formic_acid_water.xyz"
    source.write_text(
        "\n".join(
            [
                "8",
                "formic acid-water non-covalent probe",
                "6    -1.171727   -0.018999   -0.001370",
                "1    -2.256869    0.130369   -0.015107",
                "8    -0.651376   -1.113045    0.004964",
                "8    -0.533544    1.143228    0.007603",
                "1     0.435203    0.960633    0.019343",
                "8     1.930145   -0.025976   -0.052269",
                "1     2.594643   -0.128917    0.633345",
                "1     1.351317   -0.802634    0.008831",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "formic_acid_water.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    fragments = write_fragment_build_section(xyzin)
    centers = write_interaction_center_section(xyzin)
    read_back = read_interaction_center_definition(xyzin)

    assert len(fragments.fragments) == 2
    assert fragments.fragments[0].atoms == (1, 2, 3, 4, 5)
    assert fragments.fragments[1].atoms == (6, 7, 8)
    assert len(centers.centers) == 6
    assert centers.interactions == ()
    assert [center.identifier for center in read_back.centers] == [
        center.identifier for center in centers.centers
    ]
    assert [center.kind for center in read_back.centers] == [
        center.kind for center in centers.centers
    ]
    assert [center.atoms for center in read_back.centers] == [
        center.atoms for center in centers.centers
    ]
    assert np.allclose(
        [center.center for center in read_back.centers],
        [center.center for center in centers.centers],
    )
    assert read_back.interactions == ()


def test_interaction_centers_materialize_ring_center_atom_candidate(tmp_path):
    xyzin = tmp_path / "ring_metal.xyzin"
    xyzin.write_text(
        "\n".join(
            [
                "7",
                "ring center interaction",
                "C 1.000000 0.000000 0.000000",
                "C 0.500000 0.866025 0.000000",
                "C -0.500000 0.866025 0.000000",
                "C -1.000000 0.000000 0.000000",
                "C -0.500000 -0.866025 0.000000",
                "C 0.500000 -0.866025 0.000000",
                "Na 0.000000 0.000000 2.200000",
                "",
                "#TOPOLOGY",
                "SCHEMA oracle.xyz.topology.v1",
                "INDEXING ATOMS=ONE_BASED",
                "[BONDS]",
                "1 2",
                "2 3",
                "3 4",
                "4 5",
                "5 6",
                "1 6",
                "[RINGS]",
                "1 SIZE=6 ATOMS=1 2 3 4 5 6",
                "",
                "#SYNTHONS",
                "SCHEMA oracle.xyz.synthons.v1",
                "INDEXING ATOMS=ONE_BASED",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    definition = write_interaction_center_section(xyzin)
    lines = xyzin.read_text(encoding="utf-8").splitlines()
    section = section_content(lines, "INTERACTION_CENTERS")
    read_back = read_interaction_center_definition(xyzin)

    assert definition.centers[-1].kind == "RING_CENTER"
    assert definition.centers[-1].atoms == (1, 2, 3, 4, 5, 6)
    assert any(
        interaction.atom == 7 and interaction.center_id == definition.centers[-1].identifier
        for interaction in definition.interactions
    )
    assert section[0] == "SCHEMA oracle.xyz.interaction_centers.v2"
    assert any("KIND=RING_CENTER" in line for line in section)
    assert any("ATOM=7" in line and "CENTER=" in line for line in section)
    assert read_back.centers[-1].kind == "RING_CENTER"


def test_declared_eta3_materializes_one_center_coordinate_without_metal_donor_bonds(
    tmp_path,
):
    from matrix_fragments import HapticInteractionRequest

    xyzin = tmp_path / "eta3.xyzin"
    xyzin.write_text(
        "5\neta3 allyl center\n"
        "C -1.2 0.0 0.0\nC 0.0 0.0 0.0\nC 1.2 0.0 0.0\n"
        "Fe 0.0 0.0 2.0\nH 3.0 0.0 0.0\n\n"
        "#TOPOLOGY\nSCHEMA oracle.xyz.topology.v1\nINDEXING ATOMS=ONE_BASED\n"
        "[BONDS]\n1 2\n2 3\n[RINGS]\nNONE\n\n"
        "#SYNTHONS\nSCHEMA oracle.xyz.synthons.v1\nINDEXING ATOMS=ONE_BASED\n",
        encoding="utf-8",
    )
    request = HapticInteractionRequest(
        metal_atom=4,
        donor_atoms=(1, 2, 3),
        effective_order=0.33,
    )

    definition = write_interaction_center_section(
        xyzin,
        haptic_interactions=(request,),
    )
    read_back = read_interaction_center_definition(xyzin)

    haptic = tuple(center for center in definition.centers if center.kind == "HAPTIC_CENTER")
    declared = tuple(
        interaction
        for interaction in definition.interactions
        if interaction.kind == "METAL_ETA3_CENTER"
    )
    assert len(haptic) == len(declared) == 1
    assert haptic[0].atoms == (1, 2, 3)
    assert haptic[0].hapticity == 3
    assert declared[0].atom == 4
    assert declared[0].effective_order == pytest.approx(0.33)
    assert not any(
        interaction.atom == 4
        and definition.centers[int(interaction.center_id[1:]) - 1].kind == "BOND_CENTER"
        for interaction in definition.interactions
    )
    assert read_back.interactions[0].effective_order == pytest.approx(0.33)


def test_donor_hydrogen_to_aromatic_center_uses_shared_hbond_chemistry(tmp_path):
    xyzin = tmp_path / "nh_benzene.xyzin"
    ring = [
        (1.4, 0.0, 0.0),
        (0.7, 1.212436, 0.0),
        (-0.7, 1.212436, 0.0),
        (-1.4, 0.0, 0.0),
        (-0.7, -1.212436, 0.0),
        (0.7, -1.212436, 0.0),
    ]
    atom_lines = [f"C {x} {y} {z}" for x, y, z in ring]
    atom_lines.extend(("H 0.0 0.0 2.5", "N 0.0 0.0 3.5"))
    xyzin.write_text(
        "8\nN-H...benzene centroid\n"
        + "\n".join(atom_lines)
        + "\n\n#TOPOLOGY\nSCHEMA oracle.xyz.topology.v1\nINDEXING ATOMS=ONE_BASED\n"
        "[BONDS]\n1 2\n2 3\n3 4\n4 5\n5 6\n1 6\n7 8\n"
        "[RINGS]\n1 SIZE=6 ATOMS=1 2 3 4 5 6\n\n"
        "#AROMATICITY\nSCHEMA matrix.xyz.aromaticity.v1\nOWNER ORACLE\n"
        "RING 1 ATOMS=1,2,3,4,5,6 ELECTRONS=6 CRITERION=HUCKEL_4N_PLUS_2\n\n"
        "#SYNTHONS\nSCHEMA oracle.xyz.synthons.v1\nINDEXING ATOMS=ONE_BASED\n",
        encoding="utf-8",
    )

    definition = write_interaction_center_section(xyzin)
    ring_center = next(center for center in definition.centers if center.kind == "RING_CENTER")
    contacts = tuple(
        interaction
        for interaction in definition.interactions
        if interaction.kind == "DONOR_H_AROMATIC_RING_CENTER"
    )

    assert ring_center.source == "TOPOLOGY_AROMATIC_RING"
    assert len(contacts) == 1
    assert contacts[0].atom == 7
    assert contacts[0].center_id == ring_center.identifier
    assert contacts[0].source == "SHARED_HBOND_DONOR_TO_AROMATIC_CENTER"


def test_interaction_centers_for_ferrocene_keep_metal_out_of_ring_centers(tmp_path):
    source = _test_molecule_path("ferrocene.inp")
    xyzin = tmp_path / "ferrocene.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    definition = write_interaction_center_section(xyzin)

    ring_centers = tuple(center for center in definition.centers if center.kind == "RING_CENTER")
    ring_atom_sets = {frozenset(center.atoms) for center in ring_centers}
    ring_center_ids = {center.identifier for center in ring_centers}

    assert ring_atom_sets == {
        frozenset((1, 3, 4, 5, 6)),
        frozenset((7, 8, 9, 10, 11)),
    }
    assert all(2 not in center.atoms for center in ring_centers)
    assert len(definition.interactions) == 2
    assert all(interaction.kind == "ATOM_RING_CENTER" for interaction in definition.interactions)
    assert all(interaction.atom == 2 for interaction in definition.interactions)
    assert {interaction.center_id for interaction in definition.interactions} == ring_center_ids
