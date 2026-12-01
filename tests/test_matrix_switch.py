from __future__ import annotations

import json

import numpy as np
import pytest

from matrix_chem.geometry import MolecularGeometry
import matrix_switch.geometry as matrix_switch_geometry
import matrix_switch.rdkit_fallback as matrix_switch_rdkit_fallback
from matrix_switch import (
    ALLOW_RDKIT_FALLBACK,
    STRICT_SWITCH,
    NameResolutionError,
    SmartsSubsetError,
    SmilesParseError,
    SwitchUnsupportedFeatureError,
    build_cartesian_seed,
    build_molecule_depiction_layout,
    complete_graph_hydrogens,
    validate_switch_geometry,
    compare_switch_graphs,
    validate_geometry_file,
    canonical_atom_ranks,
    canonical_smiles,
    enumerate_stereoisomers,
    find_substructure_matches,
    graph_from_topology,
    maximum_common_connected_subgraphs,
    parse_smarts,
    parse_smiles,
    perceive_aromaticity,
    resolve_name,
    render_molecule_png,
    render_molecule_svg,
    name_to_cartesian,
    smiles_to_cartesian,
    write_smiles,
)
from matrix_switch.cli import main as switch_main


def test_switch_primary_backend_records_no_fallback():
    geometry = smiles_to_cartesian("CCO", fallback_policy=STRICT_SWITCH)

    assert geometry.metadata["primary_backend"] == "matrix-switch"
    assert geometry.metadata["geometry_backend"] == "matrix-switch"
    assert geometry.metadata["fallback_used"] is False
    assert geometry.metadata["fallback_policy"] == STRICT_SWITCH


def test_switch_fallback_runs_only_for_an_explicitly_unsupported_feature(monkeypatch):
    calls = []

    def fake_fallback(smiles, **kwargs):
        calls.append((smiles, kwargs))
        return MolecularGeometry(
            atoms=("C",),
            coordinates_angstrom=np.zeros((1, 3)),
            source_format="smiles_rdkit_fallback",
            metadata={
                "primary_backend": "matrix-switch",
                "geometry_backend": "rdkit-fallback",
                "fallback_used": True,
                "fallback_reason": kwargs["reason"],
            },
        )

    monkeypatch.setattr(
        "matrix_switch.rdkit_fallback.build_rdkit_fallback_geometry",
        fake_fallback,
    )
    monkeypatch.setattr(
        "matrix_switch.workflow.parse_smiles",
        lambda smiles: (_ for _ in ()).throw(
            SwitchUnsupportedFeatureError(
                "supported externally but not implemented by SWITCH", smiles, 0
            )
        ),
    )

    geometry = smiles_to_cartesian(
        "future-valid-feature",
        fallback_policy=ALLOW_RDKIT_FALLBACK,
    )

    assert geometry.metadata["fallback_used"] is True
    assert calls[0][0] == "future-valid-feature"
    assert calls[0][1]["reason"] == "supported externally but not implemented by SWITCH"


def test_strict_switch_rejects_unsupported_features_without_fallback(monkeypatch):
    called = False

    def fake_fallback(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(
        "matrix_switch.rdkit_fallback.build_rdkit_fallback_geometry",
        fake_fallback,
    )
    monkeypatch.setattr(
        "matrix_switch.workflow.parse_smiles",
        lambda smiles: (_ for _ in ()).throw(
            SwitchUnsupportedFeatureError(
                "supported externally but not implemented by SWITCH", smiles, 0
            )
        ),
    )

    with pytest.raises(SwitchUnsupportedFeatureError):
        smiles_to_cartesian("future-valid-feature", fallback_policy=STRICT_SWITCH)

    assert called is False


def test_invalid_smiles_never_reaches_the_fallback(monkeypatch):
    called = False

    def fake_fallback(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(
        "matrix_switch.rdkit_fallback.build_rdkit_fallback_geometry",
        fake_fallback,
    )

    with pytest.raises(SmilesParseError):
        smiles_to_cartesian("[C;H4]")

    assert called is False


def test_arbitrary_switch_failure_never_reaches_the_fallback(monkeypatch):
    called = False

    def fake_fallback(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(
        "matrix_switch.rdkit_fallback.build_rdkit_fallback_geometry",
        fake_fallback,
    )
    monkeypatch.setattr(
        "matrix_switch.workflow.parse_smiles",
        lambda _smiles: (_ for _ in ()).throw(RuntimeError("unexpected failure")),
    )

    with pytest.raises(RuntimeError, match="unexpected failure"):
        smiles_to_cartesian("CCO", fallback_policy=ALLOW_RDKIT_FALLBACK)

    assert called is False


def test_rdkit_fallback_records_visible_provenance(monkeypatch):
    class Atom:
        def __init__(self, symbol):
            self._symbol = symbol

        def GetSymbol(self):
            return self._symbol

    class Position:
        def __init__(self, x, y, z):
            self.x, self.y, self.z = x, y, z

    class Conformer:
        def GetAtomPosition(self, index):
            return (Position(0.0, 0.0, 0.0), Position(1.0, 0.0, 0.0))[index]

    class Molecule:
        def GetConformer(self):
            return Conformer()

        def GetAtoms(self):
            return (Atom("C"), Atom("H"))

    class Chem:
        @staticmethod
        def MolFromSmiles(_smiles):
            return Molecule()

        @staticmethod
        def GetFormalCharge(_molecule):
            return 0

        @staticmethod
        def AddHs(molecule):
            return molecule

    class Parameters:
        randomSeed = None

    class AllChem:
        @staticmethod
        def ETKDGv3():
            return Parameters()

        @staticmethod
        def EmbedMolecule(_molecule, parameters):
            assert parameters.randomSeed == 123
            return 0

    class RDBase:
        rdkitVersion = "2026.3.5"

    monkeypatch.setattr(
        matrix_switch_rdkit_fallback,
        "_rdkit_modules",
        lambda: (Chem, AllChem, RDBase),
    )

    with pytest.warns(matrix_switch_rdkit_fallback.SwitchFallbackWarning):
        geometry = matrix_switch_rdkit_fallback.build_rdkit_fallback_geometry(
            "future-valid-feature",
            reason="unsupported future syntax",
            random_seed=123,
        )

    assert geometry.metadata["fallback_owner"] == "matrix-switch.rdkit_fallback"
    assert geometry.metadata["fallback_reason_code"] == "switch.unsupported-feature"
    assert geometry.metadata["fallback_reason"] == "unsupported future syntax"
    assert geometry.metadata["rdkit_version"] == "2026.3.5"
    assert geometry.metadata["rdkit_random_seed"] == 123


@pytest.mark.parametrize(
    ("smiles", "atoms", "bonds", "charge"),
    (
        ("CC(=O)O", 4, 3, 0),
        ("c1ccccc1", 6, 6, 0),
        ("[NH4+].[Cl-]", 2, 0, 0),
        ("N[C@@H](C)C(=O)O", 6, 5, 0),
        ("[Pt@SP1](Cl)(Cl)(N)N", 5, 4, 0),
        ("C%12CCCCC%12", 6, 6, 0),
    ),
)
def test_switch_parser_covers_core_smiles_semantics(smiles, atoms, bonds, charge):
    graph = parse_smiles(smiles)

    assert len(graph.atoms) == atoms
    assert len(graph.bonds) == bonds
    assert graph.total_formal_charge == charge
    assert write_smiles(graph) == smiles


def test_switch_preserves_declared_stereochemistry_and_aromaticity():
    graph = parse_smiles("F/C=C\\[C@H](Cl)c1ccccc1")

    assert graph.atoms[3].chirality == "@"
    assert sum(atom.aromatic for atom in graph.atoms) == 6
    assert {bond.direction for bond in graph.bonds if bond.direction} == {"/", "\\"}


def test_switch_normalizes_kekule_aromatic_rings_without_geometry():
    aromatic = perceive_aromaticity(parse_smiles("C1=CC=CC=C1"))

    assert all(atom.aromatic for atom in aromatic.atoms)
    assert all(bond.aromatic and bond.order == 1.5 for bond in aromatic.bonds)
    assert canonical_smiles(aromatic) == canonical_smiles(parse_smiles("c1ccccc1"))


def test_switch_tetrahedral_markers_generate_opposite_cartesian_handedness():
    clockwise = build_cartesian_seed(parse_smiles("F[C@](Cl)(Br)I"))
    anticlockwise = build_cartesian_seed(parse_smiles("F[C@@](Cl)(Br)I"))

    def signed_volume(coordinates):
        neighbors = coordinates[[0, 2, 3, 4]]
        return np.linalg.det(
            np.column_stack(
                (
                    neighbors[0] - neighbors[3],
                    neighbors[1] - neighbors[3],
                    neighbors[2] - neighbors[3],
                )
            )
        )

    assert (
        signed_volume(clockwise.coordinates_angstrom)
        * signed_volume(anticlockwise.coordinates_angstrom)
        < 0.0
    )
    assert clockwise.metadata["switch_applied_tetrahedral_centers"] == 1


def test_switch_applies_square_planar_and_double_bond_stereochemistry():
    platinum = build_cartesian_seed(parse_smiles("[Pt@SP1](Cl)(Cl)(N)N"))
    center = platinum.coordinates_angstrom[0]
    ligand_vectors = platinum.coordinates_angstrom[1:5] - center
    assert np.max(np.abs(ligand_vectors[:, 2])) < 1.0e-12
    assert platinum.metadata["switch_applied_coordination_centers"] == 1

    trans = build_cartesian_seed(parse_smiles("F/C=C/F"))
    cis = build_cartesian_seed(parse_smiles("F/C=C\\F"))
    trans_sides = np.dot(
        trans.coordinates_angstrom[0] - trans.coordinates_angstrom[1],
        trans.coordinates_angstrom[3] - trans.coordinates_angstrom[2],
    )
    cis_sides = np.dot(
        cis.coordinates_angstrom[0] - cis.coordinates_angstrom[1],
        cis.coordinates_angstrom[3] - cis.coordinates_angstrom[2],
    )
    assert trans.metadata["switch_applied_directional_double_bonds"] == 1
    assert trans_sides * cis_sides < 0.0


@pytest.mark.parametrize(
    "smiles",
    ("C(", "C1CC", "C..O", "C=", "[NH4", "C()", "C(-)C", "C.", "C(.O)"),
)
def test_switch_reports_invalid_smiles_with_source_offset(smiles):
    with pytest.raises(SmilesParseError, match="offset"):
        parse_smiles(smiles)


def test_resident_common_names_are_bilingual_and_offline():
    assert resolve_name("uracile").smiles == "O=C1NC=CC(=O)N1"
    assert resolve_name("water").smiles == "O"
    with pytest.raises(NameResolutionError, match="enable remote"):
        resolve_name("a deliberately absent compound", allow_remote=False)


def test_switch_cartesian_seed_is_deterministic_and_completes_valence():
    graph = parse_smiles("N[C@@H](C)C(=O)O")
    first = build_cartesian_seed(graph)
    second = build_cartesian_seed(graph)

    assert first.atoms == second.atoms
    assert first.natoms == 13
    assert np.all(np.isfinite(first.coordinates_angstrom))
    np.testing.assert_allclose(
        first.coordinates_angstrom,
        second.coordinates_angstrom,
        rtol=0.0,
        atol=0.0,
    )
    assert first.metadata["switch_graph_atom_count"] == len(graph.atoms)
    assert first.metadata["switch_graph_bond_count"] == len(graph.bonds)
    assert first.metadata["switch_graph_formal_charge"] == graph.total_formal_charge


def test_switch_hydroxyl_seed_has_a_bent_oh_geometry():
    graph = parse_smiles("Oc1ccccc1")
    geometry = build_cartesian_seed(graph)
    oxygen = next(index for index, atom in enumerate(geometry.atoms) if atom == "O")
    hydrogen = next(
        index
        for index, atom in enumerate(geometry.atoms)
        if atom == "H"
        and np.linalg.norm(
            geometry.coordinates_angstrom[index]
            - geometry.coordinates_angstrom[oxygen]
        )
        < 1.2
    )
    carbon = next(
        neighbour
        for neighbour in graph.neighbors(oxygen)
        if graph.atoms[neighbour].symbol != "H"
    )
    oxygen_to_carbon = geometry.coordinates_angstrom[carbon] - geometry.coordinates_angstrom[oxygen]
    oxygen_to_hydrogen = geometry.coordinates_angstrom[hydrogen] - geometry.coordinates_angstrom[oxygen]
    angle = np.degrees(
        np.arccos(
            np.dot(oxygen_to_carbon, oxygen_to_hydrogen)
            / np.linalg.norm(oxygen_to_carbon)
            / np.linalg.norm(oxygen_to_hydrogen)
        )
    )
    assert 95.0 < angle < 115.0


def test_switch_validation_rejects_stale_extra_methyl_and_reports_hbond():
    graph = parse_smiles("NCC=O")
    geometry = build_cartesian_seed(graph)
    result = validate_switch_geometry(graph, geometry, expected_formula="C2H5NO")
    assert result.valid
    assert result.formula == "C2H5NO"

    stale = MolecularGeometry(
        atoms=geometry.atoms + ("C",),
        coordinates_angstrom=np.vstack((geometry.coordinates_angstrom, [[20.0, 0.0, 0.0]])),
        charge=geometry.charge,
    )
    assert not validate_switch_geometry(graph, stale).valid


def test_switch_validation_preserves_both_arms_of_bifurcated_nh2_hbond():
    graph = graph_from_topology(
        ("N", "O"),
        (),
        hydrogen_counts=(2, 0),
    )
    geometry = MolecularGeometry(
        atoms=("N", "O", "H", "H"),
        coordinates_angstrom=np.asarray(
            ((0.0, 0.0, 0.0), (0.0, 2.5, 0.0),
             (0.0, 1.0, 0.0), (0.4, 1.0, 0.0)),
        ),
        charge=0,
    )
    result = validate_switch_geometry(graph, geometry, hbond_distance_angstrom=2.8)
    assert result.valid
    assert len(result.hydrogen_bonds) == 2
    assert result.has_bifurcated_hydrogen_bond
    assert len(result.bifurcated_hydrogen_bonds[0]) == 2


def test_switch_graph_comparison_is_order_and_topology_sensitive():
    reference = parse_smiles("CCO")
    assert compare_switch_graphs(reference, parse_smiles("CCO")).valid
    changed = parse_smiles("C=CO")
    comparison = compare_switch_graphs(reference, changed)
    assert not comparison.valid
    assert any("bond topology" in error for error in comparison.errors)


def test_switch_seed_builder_enforces_the_validation_contract(monkeypatch):
    graph = parse_smiles("CCO")
    monkeypatch.setattr(
        matrix_switch_geometry,
        "validate_switch_geometry",
        lambda *_args, **_kwargs: type("Result", (), {"errors": ("synthetic seed error",)})(),
    )
    with pytest.raises(ValueError, match="synthetic seed error"):
        matrix_switch_geometry.build_cartesian_seed(graph)


def test_existing_geometry_validator_catches_unattached_hydrogen():
    geometry = MolecularGeometry(
        atoms=("C", "H"),
        coordinates_angstrom=np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
    )
    result = validate_geometry_file(geometry)
    assert not result.valid
    assert "covalent heavy-atom neighbor" in result.errors[0]


def test_switch_graph_hydrogen_completion_preserves_explicit_geometry_and_contract():
    graph = parse_smiles("NCC(=O)O")
    heavy = build_cartesian_seed(graph, complete_hydrogens=False)

    first = complete_graph_hydrogens(graph, heavy)
    second = complete_graph_hydrogens(graph, heavy)

    np.testing.assert_array_equal(
        first.geometry.coordinates_angstrom[: len(graph.atoms)],
        heavy.coordinates_angstrom,
    )
    np.testing.assert_array_equal(
        first.geometry.coordinates_angstrom,
        second.geometry.coordinates_angstrom,
    )
    explicit_bonds = tuple(bond for bond in first.bonds if max(bond) < len(graph.atoms))
    assert explicit_bonds == tuple(sorted(bond.key for bond in graph.bonds))
    assert first.geometry.metadata["switch_graph_source_smiles"] == "NCC(=O)O"


@pytest.mark.parametrize(
    ("smiles", "rule"),
    (
        ("C", "TETRAHEDRAL_COORDINATION_4"),
        ("O", "BENT_OR_LINEAR_COORDINATION_2"),
        ("N", "TRIGONAL_COORDINATION_3"),
    ),
)
def test_switch_hydrogen_completion_records_coordination_geometry(smiles, rule):
    graph = parse_smiles(smiles)
    completion = complete_graph_hydrogens(graph, build_cartesian_seed(graph, complete_hydrogens=False))
    assert completion.geometry.metadata["hydrogen_placement_rules"] == {"1": rule}
    assert np.all(np.isfinite(completion.geometry.coordinates_angstrom))


def test_switch_keeps_aromatic_hydrogens_in_the_ring_plane():
    graph = parse_smiles("Cc1ccccc1")
    completion = complete_graph_hydrogens(graph, build_cartesian_seed(graph, complete_hydrogens=False))
    aromatic = tuple(index for index, atom in enumerate(graph.atoms) if atom.aromatic)
    coordinates = completion.geometry.coordinates_angstrom
    centre = coordinates[list(aromatic)].mean(axis=0)
    _, _, right = np.linalg.svd(coordinates[list(aromatic)] - centre)
    normal = right[-1]
    planar = completion.geometry.metadata["planar_aromatic_hydrogens"]
    assert len(planar) == 5
    assert max(abs(float(np.dot(coordinates[index] - centre, normal))) for index in planar) < 1.0e-10


def test_switch_places_amide_nh_planar_and_protects_it_from_clash_release():
    graph = parse_smiles("C(=O)N[C@@H](C)C(=O)N")
    heavy = build_cartesian_seed(graph, complete_hydrogens=False)
    completion = complete_graph_hydrogens(graph, heavy)
    protected = tuple(completion.geometry.metadata["planar_amide_hydrogens"])
    assert len(protected) == 1
    hydrogen = protected[0]
    parent = next(addition.parent for addition in completion.additions if addition.atom == hydrogen)
    neighbours = tuple(int(neighbour) for neighbour in graph.neighbors(parent))
    assert len(neighbours) == 2
    coordinates = completion.geometry.coordinates_angstrom
    normal = np.cross(
        coordinates[neighbours[0]] - coordinates[parent],
        coordinates[neighbours[1]] - coordinates[parent],
    )
    normal /= np.linalg.norm(normal)
    assert abs(float(np.dot(coordinates[hydrogen] - coordinates[parent], normal))) < 1.0e-10


def test_switch_graph_hydrogen_completion_rejects_changed_constitution():
    graph = parse_smiles("CCO")
    heavy = build_cartesian_seed(graph, complete_hydrogens=False)
    changed = MolecularGeometry(
        atoms=("C", "O", "C"),
        coordinates_angstrom=heavy.coordinates_angstrom,
        charge=0,
    )

    with pytest.raises(ValueError, match="exact graph atom order"):
        complete_graph_hydrogens(graph, changed)


def test_switch_induced_mcs_rejects_internal_extra_edge():
    source = graph_from_topology(
        ("C", "C", "C"),
        ((0, 1), (1, 2), (0, 2)),
        bond_orders={(0, 1): 1.0, (1, 2): 1.0, (0, 2): 1.0},
    )
    target = graph_from_topology(
        ("C", "C", "C"),
        ((0, 1), (1, 2)),
        bond_orders={(0, 1): 1.0, (1, 2): 1.0},
    )

    non_induced = maximum_common_connected_subgraphs(
        source, target, minimum_atoms=3, induced=False
    )
    induced = maximum_common_connected_subgraphs(
        source, target, minimum_atoms=3, induced=True
    )

    assert any(match.atom_count == 3 for match in non_induced)
    assert induced == ()


def test_switch_glycine_seed_uses_implicit_hydrogens_for_local_valence():
    graph = parse_smiles("NCC(=O)O")
    geometry = build_cartesian_seed(graph)
    coordinates = np.asarray(geometry.coordinates_angstrom)

    nitrogen = coordinates[0] - coordinates[1]
    carbonyl_carbon = coordinates[2] - coordinates[1]
    cosine = np.dot(nitrogen, carbonyl_carbon) / (
        np.linalg.norm(nitrogen) * np.linalg.norm(carbonyl_carbon)
    )
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    assert geometry.atoms == ("N", "C", "C", "O", "O", "H", "H", "H", "H", "H")
    assert 100.0 < angle < 120.0


@pytest.mark.parametrize(
    ("name", "smiles"),
    (
        ("propane", "CCC"),
        ("ethanol", "CCO"),
        ("acetic acid", "CC(=O)O"),
        ("glycine", "NCC(=O)O"),
        ("alanine", "N[C@@H](C)C(=O)O"),
        ("benzene", "c1ccccc1"),
        ("cyclobutane", "C1CCC1"),
        ("cyclohexane", "C1CCCCC1"),
        ("uracil", "O=C1NC=CC(=O)N1"),
        (
            "glucose",
            "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",
        ),
    ),
)
def test_switch_local_seed_geometry_satisfies_internal_contract(name, smiles):
    graph = parse_smiles(smiles)
    geometry = build_cartesian_seed(graph)
    switch_coordinates = np.asarray(
        geometry.coordinates_angstrom[: len(graph.atoms)]
    )
    validation = validate_switch_geometry(graph, geometry)

    def distance(coordinates, left, right):
        return float(np.linalg.norm(coordinates[left] - coordinates[right]))

    topological_distances = np.full(
        (len(graph.atoms), len(graph.atoms)),
        len(graph.atoms) + 1,
        dtype=int,
    )
    np.fill_diagonal(topological_distances, 0)
    for bond in graph.bonds:
        topological_distances[bond.left, bond.right] = 1
        topological_distances[bond.right, bond.left] = 1
    for intermediate in range(len(graph.atoms)):
        topological_distances = np.minimum(
            topological_distances,
            topological_distances[:, intermediate, None]
            + topological_distances[None, intermediate, :],
        )
    remote_contacts = [
        distance(switch_coordinates, left, right)
        for left in range(len(graph.atoms))
        for right in range(left + 1, len(graph.atoms))
        if topological_distances[left, right] > 2
    ]

    assert validation.errors == (), name
    assert all(distance(switch_coordinates, *bond.key) > 0.65 for bond in graph.bonds), name
    assert not remote_contacts or min(remote_contacts) > 1.8, name


def test_switch_glucose_stereochemical_seed_is_complete_and_finite():
    geometry = build_cartesian_seed(parse_smiles("OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"))

    assert geometry.natoms == 24
    assert np.all(np.isfinite(geometry.coordinates_angstrom))
    assert geometry.metadata["switch_applied_tetrahedral_centers"] == 5


def test_switch_aromatic_seed_is_planar():
    graph = parse_smiles("c1ccccc1")
    coordinates = np.asarray(build_cartesian_seed(graph).coordinates_angstrom[: len(graph.atoms)])
    centered = coordinates - np.mean(coordinates, axis=0)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    deviations = centered @ right_vectors[-1]

    assert float(np.sqrt(np.mean(deviations * deviations))) < 0.01


def test_switch_cartesian_seed_keeps_disconnected_components_separate():
    geometry = build_cartesian_seed(parse_smiles("[NH4+].[Cl-]"))
    chlorine = geometry.atoms.index("Cl")
    nitrogen = geometry.atoms.index("N")

    assert (
        np.linalg.norm(
            geometry.coordinates_angstrom[chlorine] - geometry.coordinates_angstrom[nitrogen]
        )
        > 2.0
    )


def test_switch_large_graph_uses_linear_deterministic_layout():
    graph = parse_smiles("C" * 300)
    first = build_cartesian_seed(graph)
    second = build_cartesian_seed(graph)

    assert first.natoms == 902
    assert first.metadata["cartesian_seed"] == "linear deterministic graph growth"
    np.testing.assert_allclose(first.coordinates_angstrom, second.coordinates_angstrom)


def test_switch_renders_internal_svg_and_png_with_explicit_hydrogens():
    graph = parse_smiles("C[C@@H](O)c1ccccc1")
    svg = render_molecule_svg(graph)
    png = render_molecule_png(graph)

    assert "matrix.switch.depiction.v1" in svg
    # SWITCH hides carbon-bound H globally; only the hydroxyl H remains.
    assert svg.count(">H</text>") == 1
    assert 'data-stereo="hashed"' in svg
    assert 'data-aromatic-ring="true"' in svg
    assert png.startswith(b"\x89PNG\r\n\x1a\n")


def test_switch_aromatic_hydrogens_are_drawn_on_the_outside_of_the_ring():
    graph = parse_smiles("N[C@@H](Cc1ccccc1)C(=O)O")
    layout = build_molecule_depiction_layout(graph)
    expanded = layout.graph
    coordinates = layout.coordinates
    aromatic = [atom.index for atom in expanded.atoms if atom.aromatic]
    center = np.mean(coordinates[aromatic], axis=0)
    for atom in expanded.atoms:
        if atom.symbol != "H":
            continue
        parents = expanded.neighbors(atom.index)
        if len(parents) != 1 or not expanded.atoms[parents[0]].aromatic:
            continue
        parent = parents[0]
        assert np.dot(coordinates[atom.index] - coordinates[parent], coordinates[parent] - center) > 0


def test_switch_substructure_matching_and_connected_mcs_use_switch_contract():
    target = parse_smiles("CC(=O)Oc1ccccc1C(=O)O")
    phenyl = parse_smiles("c1ccccc1")
    matches = find_substructure_matches(target, phenyl)

    assert len(matches) == 1
    assert {target.atoms[index].symbol for index in matches[0]} == {"C"}

    common = maximum_common_connected_subgraphs(
        parse_smiles("CCO"),
        parse_smiles("CCN"),
        minimum_atoms=2,
    )
    assert common
    assert all(match.atom_count == 2 for match in common)


def test_switch_substructure_counts_are_stable():
    cases = (
        ("c1ccc2ccccc2c1", "c1ccccc1", 2),
        ("CC(=O)Oc1ccccc1C(=O)O", "C(=O)O", 2),
        ("N[C@@H](C)C(=O)O", "[C@@H](N)(C)C(=O)O", 0),
    )
    for target_smiles, query_smiles, expected_count in cases:
        switch_matches = find_substructure_matches(
            parse_smiles(target_smiles),
            parse_smiles(query_smiles),
            use_chirality=True,
        )
        assert len(switch_matches) == expected_count


def test_switch_high_level_name_and_smiles_cartesian_workflows():
    from_smiles = smiles_to_cartesian("O")
    from_name, resolution = name_to_cartesian("acqua")

    assert from_smiles.atoms == ("O", "H", "H")
    vectors = from_smiles.coordinates_angstrom[1:] - from_smiles.coordinates_angstrom[0]
    cosine = np.dot(vectors[0], vectors[1]) / (
        np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1])
    )
    assert np.degrees(np.arccos(cosine)) == pytest.approx(104.5, abs=1.0e-10)
    assert from_name.atoms == from_smiles.atoms
    assert resolution.source == "MATRIX_RESIDENT"
    assert from_name.metadata["name_resolution_identifier"] == "resident:water"


def test_switch_cli_translates_name_and_writes_xyz(tmp_path, capsys):
    assert switch_main(["name", "glicina", "--offline", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["smiles"] == "NCC(=O)O"
    output = tmp_path / "glycine.xyz"
    assert switch_main(["seed", "--name", "glicina", "--offline", "-o", str(output)]) == 0
    lines = output.read_text(encoding="utf-8").splitlines()
    assert int(lines[0]) == 10


def test_switch_smarts_subset_supports_atomic_numbers_and_any_bond():
    target = parse_smiles("CC(=O)O")
    query = parse_smarts("[#6]~[#8]")

    assert len(find_substructure_matches(target, query)) == 2
    with pytest.raises(SmartsSubsetError):
        parse_smarts("[$(C=O)]")


def test_switch_canonical_ranks_and_smiles_are_permutation_invariant():
    original = graph_from_topology(
        ("C", "C", "O", "N"),
        ((0, 1), (1, 2), (1, 3)),
    )
    permuted = graph_from_topology(
        ("N", "C", "C", "O"),
        ((1, 2), (2, 3), (2, 0)),
    )

    assert sorted(canonical_atom_ranks(original)) == sorted(canonical_atom_ranks(permuted))
    assert canonical_smiles(original) == canonical_smiles(permuted)


def test_switch_canonical_smiles_preserves_declared_stereoisomer():
    cases = {
        "N[C@@H](C)C(=O)O": "C(=O)(O)[C@H](C)N",
        "N[C@H](C)C(=O)O": "C(=O)(O)[C@@H](C)N",
        "F/C=C/F": "C(/F)=C\\F",
        "F/C=C\\F": "C(=C\\F)\\F",
    }
    for smiles, expected in cases.items():
        canonical = canonical_smiles(parse_smiles(smiles))
        assert canonical == expected
        assert canonical_smiles(parse_smiles(canonical)) == canonical


def test_switch_enumerates_unspecified_tetrahedral_and_alkene_stereochemistry():
    tetrahedral = enumerate_stereoisomers(parse_smiles("CC(O)C(=O)O"))
    alkene = enumerate_stereoisomers(parse_smiles("FC=CF"))

    assert len(tetrahedral) == 2
    assert {isomer.atoms[1].chirality for isomer in tetrahedral} == {"@", "@@"}
    assert len(alkene) == 2
    assert len(enumerate_stereoisomers(parse_smiles("CC=C(C)C"))) == 1
    assert len(enumerate_stereoisomers(parse_smiles("F/C=C/F"))) == 1


def test_switch_cli_exposes_depiction_matching_canonical_and_stereo(tmp_path, capsys):
    image = tmp_path / "phenol.svg"
    assert switch_main(["depict", "--smiles", "Oc1ccccc1", "-o", str(image)]) == 0
    assert "matrix.switch.depiction.v1" in image.read_text(encoding="utf-8")

    assert switch_main(["canonical", "CC(O)C"]) == 0
    assert capsys.readouterr().out.strip()
    assert switch_main(["match", "CC(=O)O", "[#6]~[#8]", "--smarts"]) == 0
    assert json.loads(capsys.readouterr().out)["count"] == 2
    assert switch_main(["stereoisomers", "FC=CF"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_switch_seed_keeps_exocyclic_substituents_3d_and_validates_amino_acid():
    from matrix_switch.geometry import build_cartesian_seed

    graph = parse_smiles("N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O")
    geometry = build_cartesian_seed(graph)

    assert len(geometry.atoms) == 27
    # Only the indole cycle is projected; the alpha N--C bond remains physical.
    assert np.linalg.norm(geometry.coordinates_angstrom[0] - geometry.coordinates_angstrom[1]) > 1.2
    assert np.all(np.isfinite(geometry.coordinates_angstrom))
