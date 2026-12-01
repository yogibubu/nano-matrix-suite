from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_fragments import write_interaction_center_section
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_smith import (
    DEFAULT_FORTRAN_AUDIT_MOLECULES,
    audit_gic_corpus_geometry,
    build_gic_b_matrix,
    discover_gic_corpus,
    summarize_gic_corpus,
    write_gicforge_build_sections,
)
from matrix_smith.definition import construct_gic_definition_from_xyzin
from matrix_smith.symmetrization import _cartesian_operation_matrix


CORPUS = Path(__file__).resolve().parent / "fixtures" / "test_molecules" / "molecules"
GOLDEN_CORPUS = (
    Path(__file__).resolve().parent / "fixtures" / "golden_corpus" / "smith_gic_golden.json"
)
GOLDEN_SALC_COEFFICIENTS = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "golden_corpus"
    / "smith_gic_salc_coefficients.json"
)
ENV_HELPERS = Path(__file__).resolve().parents[1] / "scripts" / "matrix_env.sh"
HAS_OPTIONAL_CORPUS = (CORPUS / "c6h5.fchk").is_file()


def test_gic_regression_corpus_is_available():
    inputs = sorted(CORPUS.glob("*.inp"))
    names = {path.name for path in inputs}

    assert len(inputs) >= 100
    assert {
        "benzene.inp",
        "cyclopentadiene_B3.inp",
        "nitrobenzene.inp",
        "azulene.inp",
        "norbornane.inp",
    } <= names


def test_official_smith_gic_golden_corpus_registry_is_stable():
    root = Path(__file__).resolve().parents[1]
    registry = json.loads(GOLDEN_CORPUS.read_text(encoding="utf-8"))
    entries = registry["entries"]
    ids = {entry["id"] for entry in entries}
    roles = {role for entry in entries for role in entry["roles"]}

    assert registry["schema"] == "matrix.golden_corpus.v1"
    assert len(entries) >= 20
    assert len(ids) == len(entries)
    assert {
        "benzene",
        "pyrrole",
        "azulene",
        "norbornane",
        "norbornene",
        "norbornadiene",
        "norcamphor",
        "thujone",
        "ribose",
        "cubane",
        "ferrocene_d5h",
        "ferrocene_d5d",
        "formic_acid_water_hbond",
        "spiro",
        "pyrene",
    } <= ids
    assert {
        "ring",
        "fused_ring",
        "polycyclic",
        "bridged_ring",
        "spiro_ring",
        "hbond",
        "pseudo_bond",
        "metal_center",
        "special_coordinates",
        "python_fortran_parity",
    } <= roles
    for entry in entries:
        assert (root / entry["path"]).is_file(), entry["path"]


def test_fortran_audit_default_covers_golden_gic_closure_roles():
    registry = json.loads(GOLDEN_CORPUS.read_text(encoding="utf-8"))
    closure_roles = {
        "fused_ring",
        "bridged_ring",
        "spiro_ring",
        "python_fortran_parity",
        "metal_center",
        "ring_center",
        "d5h_symmetry",
        "d5d_symmetry",
    }
    required = {
        Path(entry["path"]).name
        for entry in registry["entries"]
        if closure_roles.intersection(entry["roles"])
        and Path(entry["path"]).parent.name == "molecules"
    }

    assert required <= set(DEFAULT_FORTRAN_AUDIT_MOLECULES)


def test_smith_gic_salc_coefficient_snapshots_are_stable(tmp_path):
    root = Path(__file__).resolve().parents[1]
    snapshot = json.loads(GOLDEN_SALC_COEFFICIENTS.read_text(encoding="utf-8"))

    assert snapshot["schema"] == "matrix.smith.gic_salc_snapshot.v2"
    assert snapshot["rounding_decimals"] == 12
    assert snapshot["selected_per_family"] == 3
    assert len(snapshot["entries"]) >= 8

    for entry in snapshot["entries"]:
        xyzin = tmp_path / f"{entry['id']}.xyzin"
        preprocess_to_enriched_xyz(root / entry["source"], xyzin)
        write_validation_section(xyzin)
        if str(entry["id"]).startswith("ferrocene"):
            write_interaction_center_section(xyzin)
        definition = write_gicforge_build_sections(
            xyzin,
            symmetrize=True,
            ring_puckering_model="local_out_of_plane",
        )
        assert definition.point_group == entry["point_group"]
        assert definition.rank == entry["rank"] == entry["target_rank"]
        primitive_by_id = {
            primitive.identifier: primitive for primitive in definition.primitives
        }
        oop_rows = tuple(
            gic
            for gic in definition.gics
            if gic.family in {"OUT_OF_PLANE", "RING_PUCKER_COMPONENT", "BUTTERFLY"}
        )
        assert oop_rows
        assert all(
            primitive_by_id[primitive_id].function == "SOOP"
            for gic in oop_rows
            for primitive_id, _coefficient in gic.coefficients
        )


def test_azulene_ring_puckering_irreps_follow_cartesian_characters(tmp_path):
    """Freeze the scientific assignment independently of the SALC golden.

    In the canonical principal-axis frame the azulene C2 axis is x.  Native
    out-of-plane Fourier rows that are odd under both mirror planes and even
    under C2x belong to A2; rows even under sigma_xz and odd under sigma_xy
    and C2x belong to B1.
    """

    root = Path(__file__).resolve().parents[1]
    xyzin = tmp_path / "azulene-character-audit.xyzin"
    preprocess_to_enriched_xyz(root / "data/lcb26/geometries/PCS2/azulene.xyz", xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    _unsymmetrized, atoms, operations = construct_gic_definition_from_xyzin(
        xyzin,
        ring_puckering_model="local_out_of_plane",
        retain_candidate_primitives=True,
    )
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        ring_puckering_model="local_out_of_plane",
    )
    b_matrix = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    expected = {
        "A2RPck001": {"E": 1.0, "sigma_xz": -1.0, "sigma_xy": -1.0, "C2x^1": 1.0},
        "A2RPck002": {"E": 1.0, "sigma_xz": -1.0, "sigma_xy": -1.0, "C2x^1": 1.0},
        "A2RPck003": {"E": 1.0, "sigma_xz": -1.0, "sigma_xy": -1.0, "C2x^1": 1.0},
        "B1RPck001": {"E": 1.0, "sigma_xz": 1.0, "sigma_xy": -1.0, "C2x^1": -1.0},
        "B1RPck002": {"E": 1.0, "sigma_xz": 1.0, "sigma_xy": -1.0, "C2x^1": -1.0},
        "B1RPck003": {"E": 1.0, "sigma_xz": 1.0, "sigma_xy": -1.0, "C2x^1": -1.0},
    }
    rows_by_name = {
        gic.name: b_matrix[index]
        for index, gic in enumerate(definition.gics)
        if gic.family == "RING_PUCKER_COMPONENT"
    }

    assert set(rows_by_name) == set(expected)
    for name, characters in expected.items():
        row = rows_by_name[name]
        norm2 = float(row @ row)
        for operation in operations:
            transformed = row @ _cartesian_operation_matrix(operation, natoms=len(atoms))
            character = float(transformed @ row) / norm2
            assert character == pytest.approx(characters[operation.label], abs=1.0e-3)


def test_gic_regression_corpus_keeps_representative_qm_adapter_outputs():
    assert (CORPUS / "apinene.gjf").is_file()
    assert (CORPUS / "apinene.out").is_file()
    assert (CORPUS / "c6h5.log").is_file()
    assert (CORPUS / "c6h5.gjf").is_file()


def test_gic_regression_corpus_inventory_classifies_files():
    summary = summarize_gic_corpus(CORPUS)
    inp_entries = discover_gic_corpus(CORPUS, suffixes=["inp"])

    assert summary.total_files == (157 if HAS_OPTIONAL_CORPUS else 151)
    assert summary.suffix_counts[".inp"] == 129
    assert summary.role_counts["legacy_gic_input"] == 129
    assert len(inp_entries) == 129
    assert {entry.role for entry in inp_entries} == {"legacy_gic_input"}


def test_gic_regression_corpus_geometry_audit_tracks_parser_budget():
    audit = audit_gic_corpus_geometry(CORPUS)
    failures = {entry.name for entry in audit.entries if not entry.passed}

    assert audit.total_files == 132
    assert audit.passed_files == 131
    assert audit.failed_files == 1
    assert audit.source_format_counts["gaussian_cartesian_input"] == 102
    assert audit.source_format_counts["gaussian_zmatrix_input"] == 15
    assert failures == {"testvib.inp"}
    assert audit.error_counts == {"GeometryParseError": 1}


def test_matrix_environment_helpers_define_primary_and_legacy_commands():
    text = ENV_HELPERS.read_text(encoding="utf-8")

    for name in (
        "matrix-set()",
        "matrix-unset()",
        "matrix-run()",
        "matrix-run-bg()",
        "matrix-run-check()",
        "matrix-test-all()",
        "matrix-clean()",
        "matrix-create-venv()",
        "matrix-save-shell-state()",
        "matrix-install-runtime-deps()",
        "matrix-gic-corpus-list()",
        "matrix-gic-corpus-summary()",
        "matrix-gic-corpus-audit()",
        "oracle-set()",
        "oracle-unset()",
        "oracle-run()",
        "oracle-run-bg()",
        "oracle-run-check()",
        "oracle-test-all()",
        "oracle-clean()",
        "oracle-create-venv()",
        "oracle-save-shell-state()",
        "oracle-install-runtime-deps()",
        "oracle-gic-corpus-list()",
        "oracle-gic-corpus-summary()",
        "oracle-gic-corpus-audit()",
    ):
        assert name in text
    assert "MATRIX_AUTO_CREATE_VENV" in text
    assert "MATRIX_AUTO_INSTALL_RUNTIME_DEPS" in text
    assert "MATRIX_ENV_ACTIVE" in text
    assert "PIL" in text
    assert "rdkit" not in text
