from __future__ import annotations

from importlib import resources
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from matrix_chem import (
    GEOMETRY_CHANGE_ORACLE_SYMMETRY_PROJECTION,
    GEOMETRY_IDENTICAL,
    GEOMETRY_RIGID_FRAME_ONLY,
    GEOMETRY_TRUE_CHANGE,
    MolecularGeometry,
    analyze_molecular_symmetry,
    read_enriched_xyz,
    read_geometry_identity_certificate,
)
from matrix_core.cli import main as matrix_cli_main
from matrix_oracle import (
    ORACLE_REPORT_SCHEMA,
    SYNTHON_ATOM_CLASS_SCHEMA,
    analyze_structure,
    classify_synthon_atoms,
    load_oracle_config,
)
from matrix_oracle.cli import main as oracle_cli_main


ROOT = Path(__file__).resolve().parents[1]
MATRIX_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()


def _example(name: str) -> Path:
    resource = resources.files("matrix_oracle.data").joinpath("examples", name)
    with resources.as_file(resource) as path:
        return Path(path)


@pytest.mark.parametrize(
    ("name", "point_group", "bonds", "rings", "aromatic_atoms"),
    [
        ("benzene.xyz", "D6h", 12, 1, 6),
        ("cubane.xyz", "Oh", 20, 5, 0),
        ("pyrene.xyz", "D2h", 29, 4, 16),
        ("ferrocene.xyz", "D5h", 30, 2, 10),
        ("quasi_symmetric_water.xyz", "C2v", 2, 0, 0),
        ("water_dimer.xyz", "Cs", 4, 0, 0),
    ],
)
def test_public_oracle_examples(
    tmp_path: Path,
    name: str,
    point_group: str,
    bonds: int,
    rings: int,
    aromatic_atoms: int,
) -> None:
    stem = Path(name).stem
    output = tmp_path / f"{stem}.xyzin"
    report = tmp_path / f"{stem}.oracle.json"
    snapshot = tmp_path / f"{stem}.topology.json"
    result = analyze_structure(
        _example(name),
        output,
        report=report,
        topology_snapshot=snapshot,
        cartesian_symmetrization="apply",
    )

    assert result.status == "PASS"
    assert result.point_group == point_group
    assert result.bond_count == bonds
    assert result.ring_count == rings
    assert result.aromatic_atom_count == aromatic_atoms
    assert output.is_file()
    assert snapshot.is_file()
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["schema"] == ORACLE_REPORT_SCHEMA
    assert payload["oracle_version"] == MATRIX_VERSION
    assert payload["scope"]["schema"] == "matrix.oracle.scope.v2"
    assert len(payload["primitive_coordinates"]["definitions"]) == result.primitive_count
    assert payload["validation"]["status"] == "PASS"
    assert payload["topology"]["topology_sha256"] == result.topology_sha256
    assert payload["primitive_coordinates"]["owner"] == "ORACLE"
    assert payload["primitive_coordinates"]["count"] == result.primitive_count
    assert payload["primitive_coordinates"]["b_matrix_rank"] == result.primitive_b_matrix_rank
    assert payload["primitive_coordinates"]["b_matrix_sha256"] == result.primitive_b_matrix_sha256
    assert len(payload["continuous_descriptors"]["atoms"]) == result.atom_count
    assert payload["geometry"]["projection_status"] != "UNKNOWN"
    assert payload["synthon_atom_classes"]["schema"] == SYNTHON_ATOM_CLASS_SCHEMA
    assert payload["gaff_atom_types"]["schema"] == "matrix.oracle.gaff_atom_types.v1"
    assert payload["gaff_atom_types"]["atom_count"] == result.atom_count
    assert payload["gaff_atom_types"]["assigned_count"] <= result.atom_count
    classified_atoms = sorted(
        atom for item in payload["synthon_atom_classes"]["classes"] for atom in item["atoms"]
    )
    assert classified_atoms == list(range(1, result.atom_count + 1))


def test_oracle_stops_at_quasi_symmetry_until_user_decides(tmp_path: Path) -> None:
    source = _example("quasi_symmetric_water.xyz")
    report = tmp_path / "water.oracle.json"
    inspected = analyze_structure(source, tmp_path / "inspect.xyzin", report=report)
    payload = json.loads(report.read_text(encoding="utf-8"))

    assert inspected.status == "AWAITING_CARTESIAN_SYMMETRY_CONFIRMATION"
    assert inspected.cartesian_symmetry_status == "QUASI_SYMMETRY"
    assert inspected.symmetrization_required_threshold_angstrom is not None
    assert payload["geometry"]["projection_status"] == "AWAITING_USER_CONFIRMATION"
    assert payload["geometry"]["symmetrization_required_threshold_angstrom"] == pytest.approx(
        inspected.symmetrization_required_threshold_angstrom
    )
    assert payload["geometry"]["cartesian_symmetrization_decision"] == "PENDING"
    assert payload["geometry"]["input_cartesian_geometry"]["atoms"] == ["O", "H", "H"]
    assert len(payload["geometry"]["input_cartesian_geometry"]["coordinates_angstrom"]) == 3
    assert payload["geometry"]["accepted_cartesian_geometry"] is not None
    assert payload["geometry"]["input_symmetry_max_deviation_angstrom"] == pytest.approx(
        inspected.symmetrization_required_threshold_angstrom
    )

    projected = analyze_structure(
        source,
        tmp_path / "projected.xyzin",
        cartesian_symmetrization="apply",
    )
    assert projected.status == "PASS"
    assert projected.cartesian_symmetry_status == "QUASI_SYMMETRY_PROJECTED"
    assert projected.cartesian_symmetrization_decision == "SYMMETRIZE"

    retained_report = tmp_path / "retained.oracle.json"
    retained = analyze_structure(
        source,
        tmp_path / "retained.xyzin",
        report=retained_report,
        cartesian_symmetrization="retain",
    )
    retained_payload = json.loads(retained_report.read_text(encoding="utf-8"))
    assert retained.status == "PASS"
    assert retained.proposed_point_group == "C2v"
    assert retained.point_group == "Cs"
    assert retained.cartesian_symmetrization_decision == "RETAIN"
    assert retained_payload["geometry"]["proposed_point_group"] == "C2v"
    assert retained_payload["geometry"]["point_group"] == "Cs"
    from matrix_smith import write_gicforge_build_sections

    sonic = write_gicforge_build_sections(
        retained.output,
        symmetrize=True,
    )
    assert sonic.point_group == "Cs"
    assert sonic.symmetry_diagnostics.point_group == "Cs"
    assert all(coordinate.irrep in {"A'", "A''"} for coordinate in sonic.gics)


def test_retain_preserves_exact_symmetry_geometry_without_projection(tmp_path: Path) -> None:
    output = tmp_path / "benzene-retained.xyzin"
    retained = analyze_structure(
        _example("benzene.xyz"),
        output,
        cartesian_symmetrization="retain",
    )
    identity = read_geometry_identity_certificate(output)

    assert retained.status == "PASS"
    assert retained.point_group == "D6h"
    assert retained.cartesian_symmetrization_decision == "NOT_REQUIRED"
    assert identity.relation in {GEOMETRY_IDENTICAL, GEOMETRY_RIGID_FRAME_ONLY}
    assert identity.geometry_change_authorization == "NONE"
    assert identity.pair_distance_max_error_angstrom < 1.0e-8


def test_apply_owns_subthreshold_symmetry_projection_as_oracle_geometry(
    tmp_path: Path,
) -> None:
    reference = read_enriched_xyz(_example("benzene.xyz"))
    coordinates = np.asarray(reference.coordinates_angstrom, dtype=float).copy()
    coordinates[0, 2] += 2.0e-6
    source = tmp_path / "near_symmetric_benzene.xyz"
    perturbed = MolecularGeometry(
        atoms=reference.atoms,
        coordinates_angstrom=coordinates,
        comment="near-symmetric benzene",
    )
    source.write_text("\n".join(perturbed.xyz_lines()) + "\n", encoding="utf-8")
    output = tmp_path / "near_symmetric_benzene.xyzin"

    result = analyze_structure(
        source,
        output,
        cartesian_symmetrization="apply",
    )
    identity = read_geometry_identity_certificate(output)

    assert result.status == "PASS"
    assert result.cartesian_symmetrization_decision == "SYMMETRIZE"
    assert identity.relation == GEOMETRY_TRUE_CHANGE
    assert (
        identity.geometry_change_authorization
        == GEOMETRY_CHANGE_ORACLE_SYMMETRY_PROJECTION
    )


def test_apply_accepts_only_topology_preserving_symmetry_promotion(
    tmp_path: Path,
) -> None:
    source = tmp_path / "near-d3h-transition-state.xyz"
    source.write_text(
        """8
near-D3h ethane elimination transition state
C  0.7016596764696524 -0.3206807220399469 -0.0989914992931178
C -0.8107719827529573 -0.2211176250472978  0.1288506204036228
H  1.0126312741189742 -1.3550027679704664 -0.2213715960166911
H -1.2736254483309644 -1.2046890712121920  0.1242098456726137
H  1.0010467961356373  0.2230586496010083 -0.9912428350513067
H  1.2524241890915651  0.0932491558670410  0.7416714149781496
H -1.0332398640027611  0.2454317615070887  1.0850273848876832
H -1.2861150307291473  0.3718093192947641 -0.6482578255809552
""",
        encoding="utf-8",
    )
    output = tmp_path / "promoted-d3h.xyzin"

    result = analyze_structure(
        source,
        output,
        cartesian_symmetrization="apply",
    )
    exact = analyze_molecular_symmetry(
        read_enriched_xyz(output),
        distance_tolerance=1.0e-7,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )

    assert result.status == "PASS"
    assert result.proposed_point_group == "C3h"
    assert result.point_group == "D3h"
    assert exact.point_group == "D3h"
    assert exact.max_deviation < 1.0e-7


@pytest.mark.parametrize(
    ("source", "point_group", "symmetry_status"),
    (
        ("ethanol.xyz", "C1", "C1"),
        ("water_dimer.xyz", "Cs", "EXACT_SYMMETRY"),
        ("quasi_symmetric_water.xyz", "C2v", "QUASI_SYMMETRY_PROJECTED"),
        ("cyclohexane", "D3d", "EXACT_SYMMETRY"),
        ("benzene.xyz", "D6h", "EXACT_SYMMETRY"),
    ),
)
def test_oracle_cartesian_symmetry_contract_across_point_groups(
    tmp_path: Path,
    source: str,
    point_group: str,
    symmetry_status: str,
) -> None:
    source_path = (
        ROOT
        / "packages"
        / "matrix-morpheus"
        / "src"
        / "matrix_morpheus"
        / "data"
        / "se_geometries"
        / "xyz"
        / "cyclohexane.xyz"
        if source == "cyclohexane"
        else _example(source)
    )
    output = tmp_path / f"{point_group}.xyzin"
    result = analyze_structure(
        source_path,
        output,
        cartesian_symmetrization="apply",
    )

    assert result.status == "PASS"
    assert result.point_group == point_group
    assert result.cartesian_symmetry_status == symmetry_status
    if point_group != "C1":
        exact = analyze_molecular_symmetry(
            read_enriched_xyz(output),
            distance_tolerance=1.0e-7,
            inertia_tolerance=1.0e-3,
            max_rotation_order=6,
        )
        assert exact.point_group == point_group
        assert exact.max_deviation < 1.0e-7


def test_ethanol_synthon_classes_are_local_thresholded_and_deterministic(
    tmp_path: Path,
) -> None:
    report = tmp_path / "ethanol.oracle.json"
    analyze_structure(
        _example("ethanol.xyz"),
        tmp_path / "ethanol.xyzin",
        report=report,
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    classes = payload["synthon_atom_classes"]
    assert classes["schema"] == SYNTHON_ATOM_CLASS_SCHEMA
    assert sorted(atom for item in classes["classes"] for atom in item["atoms"]) == list(
        range(1, 10)
    )
    assert any(len(item["atoms"]) > 1 for item in classes["classes"])
    threshold = classes["thresholds"]
    for item in classes["classes"]:
        for descriptor, spread in item["maximum_spread"].items():
            assert spread <= threshold[descriptor] + 1.0e-12

    reversed_partition = classify_synthon_atoms(
        list(reversed(payload["continuous_descriptors"]["atoms"]))
    ).to_dict()
    assert reversed_partition == classes


def test_synthon_fingerprint_is_continuous_and_reusable() -> None:
    from matrix_oracle import (
        build_synthon_fingerprint,
        synthon_fingerprint_similarity,
    )

    atoms = [
        {
            "atom": 1,
            "element": "O",
            "z_eff": 8.0,
            "charge": -0.4,
            "covalency": 2.0,
            "delocalization": 0.1,
            "strain": 0.0,
            "pi_index": 0.0,
            "pi_pi_index": 0.0,
        },
        {
            "atom": 2,
            "element": "H",
            "z_eff": 1.0,
            "charge": 0.4,
            "covalency": 1.0,
            "delocalization": 0.0,
            "strain": 0.0,
            "pi_index": 0.0,
            "pi_pi_index": 0.0,
        },
    ]
    reference = build_synthon_fingerprint(atoms, bonds=((1, 2, 1.0),))
    perturbed_atoms = [dict(atom) for atom in atoms]
    perturbed_atoms[0]["charge"] += 1.0e-3
    perturbed = build_synthon_fingerprint(
        perturbed_atoms,
        bonds=((1, 2, 1.0),),
    )

    assert reference.schema == "matrix.oracle.synthon_fingerprint.v1"
    assert synthon_fingerprint_similarity(reference, reference) == 1.0
    assert 0.99 < synthon_fingerprint_similarity(reference, perturbed) < 1.0


def test_oracle_cli_and_matrix_delegation(tmp_path: Path, capsys) -> None:
    output = tmp_path / "benzene.xyzin"
    assert oracle_cli_main(["analyze", str(_example("benzene.xyz")), "-o", str(output)]) == 0
    assert "point_group: D6h" in capsys.readouterr().out

    delegated = tmp_path / "delegated.xyzin"
    assert (
        matrix_cli_main(["oracle", "analyze", str(_example("benzene.xyz")), "-o", str(delegated)])
        == 0
    )
    assert delegated.is_file()


def test_oracle_cli_refines_l1_water_dimer_to_pl1(tmp_path: Path, capsys) -> None:
    from matrix_chem import read_enriched_xyz
    from matrix_core import read_sectioned_lines, section_content

    source = tmp_path / "water-dimer-l1.xyzin"
    output = tmp_path / "water-dimer-pl1.xyzin"
    analyze_structure(_example("water_dimer.xyz"), source)
    before = read_enriched_xyz(source).coordinates_angstrom

    assert oracle_cli_main(["refine-l1", str(source), "-o", str(output), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    after = read_enriched_xyz(output).coordinates_angstrom
    refinement = section_content(read_sectioned_lines(output), "ACCURACY_LADDER_REFINEMENT")

    assert payload["status"] == "PASS"
    assert payload["target_count"] >= 5
    assert set(payload["rotational_constants_MHz"]) == {"A_e", "B_e", "C_e"}
    assert (
        payload["rotational_constants_MHz"]["A_e"]
        >= payload["rotational_constants_MHz"]["B_e"]
        >= payload["rotational_constants_MHz"]["C_e"]
        > 0.0
    )
    assert len(payload["principal_moments_amu_angstrom2"]) == 3
    assert not np.allclose(before, after)
    assert "INPUT_LEVEL L1" in refinement
    assert "OUTPUT_LEVEL PL1" in refinement
    assert "PL1_TARGETS 1" in refinement
    assert any(line.startswith("ROTATIONAL_CONSTANTS_MHZ ") for line in refinement)
    assert any(line.startswith("PRINCIPAL_MOMENTS_AMU_ANGSTROM2 ") for line in refinement)


def test_public_oracle_state_is_consumed_by_smith_link_and_morpheus(tmp_path: Path) -> None:
    from matrix_chem import read_enriched_xyz, read_molecular_symmetry
    from matrix_morpheus import cartesian_symmetry_coordinate_model
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import coordinate_model_from_xyzin

    xyzin = tmp_path / "water.xyzin"
    analysis = analyze_structure(
        _example("quasi_symmetric_water.xyz"),
        xyzin,
        cartesian_symmetrization="apply",
    )
    assert analysis.status == "PASS"

    smith = write_gicforge_build_sections(xyzin, symmetrize=True)
    link = coordinate_model_from_xyzin(xyzin, kind="sonic")
    geometry = read_enriched_xyz(xyzin)
    symmetry = read_molecular_symmetry(xyzin)
    morpheus = cartesian_symmetry_coordinate_model(
        geometry.atoms,
        geometry.coordinates_angstrom,
        symmetry=symmetry,
    )

    assert len(smith.gics) > 0
    assert 0 < len(link.labels) <= len(smith.gics)
    assert set(link.labels) <= {gic.name for gic in smith.gics}
    assert morpheus.point_group == "C2v"
    assert all("source=oracle" in label for label in morpheus.labels)


def test_oracle_configuration_uses_user_selected_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "oracle.toml"
    config_path.write_text(
        """[paths]
data_dir = "/configured/data"
cache_dir = "/configured/cache"
work_dir = "/configured/work"
[symmetry]
distance_angstrom = 0.002
inertia_relative = 0.003
max_rotation_order = 8
""",
        encoding="utf-8",
    )
    selected = tmp_path / "selected-data"
    monkeypatch.setenv("ORACLE_DATA_DIR", str(selected))
    config = load_oracle_config(config_path)

    assert config.paths.data_dir == selected.resolve()
    assert config.paths.cache_dir == Path("/configured/cache")
    assert config.symmetry.distance_angstrom == pytest.approx(0.002)
    assert config.symmetry.inertia_relative == pytest.approx(0.003)
    assert config.symmetry.max_rotation_order == 8


def test_minimal_public_import_uses_only_mandatory_matrix_packages(
    tmp_path: Path,
) -> None:
    root = Path(__file__).resolve().parents[1]
    source_paths = [
        root / "packages/matrix-core/src",
        root / "packages/matrix-chem/src",
        root / "packages/matrix-qm/src",
        root / "packages/matrix-oracle/src",
        root / "packages/matrix-switch/src",
    ]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(str(path) for path in source_paths)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from matrix_oracle import analyze_structure, oracle_version; "
                "print(oracle_version(), callable(analyze_structure))"
            ),
        ],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == f"{MATRIX_VERSION} True"
