"""Freeze gate for SWITCH -> ORACLE -> SMITH -> APOC/LINK consolidation."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "config/consolidation/oracle-smith-link-switch-apoc-v4.json"


def test_five_tool_public_surfaces_match_the_frozen_inventory() -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    assert payload["schema"] == "matrix.consolidation.freeze.v4"
    assert payload["supersedes"] == "oracle-smith-link-switch-apoc-v3.json"
    assert payload["tools"] == ["SWITCH", "ORACLE", "SMITH", "APOC", "LINK"]
    assert payload["keymaker_only_user_access"] is True
    for module_name, expected in payload["public_api_counts"].items():
        module = importlib.import_module(module_name)
        assert len(module.__all__) == expected
        assert set(module.__all__) == set(payload["public_api_membership"][module_name])


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        ("onic_taxonomy", "ESALC"),
        ("policy", "SERIALIZED_COORDINATE_METHOD_NAME"),
        ("derivative_audit", "GICDerivativeEnsembleAudit"),
        ("derivative_audit", "GICDerivativeEnsembleMember"),
        ("derivative_audit", "audit_gic_b_matrix_ensemble"),
        ("curvilinear_tunneling", "CurvilinearTunnelingPath"),
        ("curvilinear_tunneling", "SMITH_CURVILINEAR_PATH_SCHEMA"),
        ("curvilinear_tunneling", "build_curvilinear_tunneling_path"),
        ("curvilinear_tunneling", "mass_eckart_align"),
        ("curvilinear_tunneling", "reconstruct_curvilinear_isotopologue"),
        ("curvilinear_tunneling", "replace_curvilinear_path_energies"),
        ("tunneling_coordinates", "QIM_KINETIC_COEFFICIENT_MHZ"),
        ("tunneling_coordinates", "SMITH_TUNNELING_COORDINATE_SCHEMA"),
        ("tunneling_coordinates", "TunnelingCoordinateContract"),
        ("tunneling_coordinates", "build_tunneling_coordinate_contract"),
    ],
)
def test_smith_frozen_compatibility_exports_keep_the_original_objects(
    owner: str, name: str,
) -> None:
    smith = importlib.import_module("matrix_smith")
    implementation = importlib.import_module(f"matrix_smith.{owner}")
    assert smith.__all__.count(name) == 1
    assert name in dir(smith)
    assert getattr(smith, name) is getattr(implementation, name)


def test_frozen_five_tool_manifests_have_exact_digests() -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    for relative, expected in payload["manifest_sha256"].items():
        content = (ROOT / relative).read_bytes()
        assert hashlib.sha256(content).hexdigest() == expected, relative


@pytest.mark.parametrize(
    ("module_name", "owner", "names"),
    [
        ("matrix_smith", "evb", (
            "CompactJetEvaluation EVBCouplingJet calibrate_two_state_coupling_jet "
            "evaluate_compact_support_jet evaluate_multistate_evb"
        )),
        ("matrix_smith", "local_torsion", (
            "LocalTorsionDisplacement LocalTorsionSection build_local_torsion_section"
        )),
        ("matrix_smith", "reaction_path", (
            "write_reaction_path_build_sections_from_cartesian"
        )),
        ("matrix_apoc", "dyson", "APOC_DYSON_SCHEMA DysonOrbital"),
        ("matrix_apoc", "gdv_dyson", "read_gdv_ept_dysons"),
        ("matrix_apoc", "dyson_tracking", (
            "DysonMatch ElectronicFrameAlignment cross_ao_overlap follow_dyson_orbital "
            "reorient_dyson_orbital reorient_electronic_state"
        )),
        ("matrix_apoc", "solvation", (
            "ApocSolvationIntegrals apoc_solvation_source solvation_fock_ao"
        )),
        ("matrix_apoc", "deltascf", (
            "DeltaSCFState DeterminantOrbitals SpinAdaptedSinglet determinant_overlap "
            "follow_deltascf_state follow_spin_adapted_singlet match_deltascf_states "
            "singlet_csf_overlap"
        )),
        ("matrix_link", "hint_interpolation", (
            "HINTRouteResult HINTSeed HINT_SCHEMA build_hint_seed build_hint_seed_or_fallback"
        )),
        ("matrix_link", "multilevel_oniom", (
            "CorrectedHarmonicField HarmonicBoundaryCorrection ParentOniomField "
            "apply_harmonic_boundary_correction assemble_complementary_oniom"
        )),
        ("matrix_link", "geometry_delta", (
            "InternalGeometryDeltaResult transfer_internal_geometry_delta"
        )),
    ],
)
def test_reviewed_public_api_additions_resolve_to_their_implementations(
    module_name: str, owner: str, names: str,
) -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    module = importlib.import_module(module_name)
    implementation = importlib.import_module(f"{module_name}.{owner}")
    for name in names.split():
        assert name in payload["public_api_membership"][module_name]
        assert module.__all__.count(name) == 1
        assert getattr(module, name) is getattr(implementation, name)


def test_duplicate_map_has_one_owner_and_explicit_decision() -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    rows = payload["duplicate_map"]
    assert len({row["surface"] for row in rows}) == len(rows)
    assert all(row["owner"].startswith("matrix_") for row in rows)
    assert {row["decision"] for row in rows} <= {"keep", "adapt", "remove"}
