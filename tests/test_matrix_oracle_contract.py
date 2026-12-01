from __future__ import annotations

from importlib import resources
from importlib.util import find_spec
import json
from pathlib import Path

import matrix_oracle
import matrix_oracle.gui as oracle_gui
import pytest
from matrix_oracle.cli import build_parser as build_oracle_cli_parser
from matrix_oracle.gui import build_parser as build_oracle_gui_parser
from matrix_gui import inspect_oracle
from matrix_oracle import (
    ORACLE_REPORT_SCHEMA,
    OracleAnalysisRequest,
    analyze_structure,
    analyze_structures,
    oracle_scope_contract,
    write_oracle_analysis_reports,
)


def _example(name: str) -> Path:
    resource = resources.files("matrix_oracle.data").joinpath("examples", name)
    with resources.as_file(resource) as path:
        return Path(path)


def test_oracle_public_boundary_is_explicit_and_versioned() -> None:
    assert len(matrix_oracle.__all__) == len(set(matrix_oracle.__all__))
    assert all(hasattr(matrix_oracle, name) for name in matrix_oracle.__all__)
    scope = oracle_scope_contract()
    assert scope["schema"] == "matrix.oracle.scope.v2"
    assert "redundant_primitive_internal_coordinates_and_wilson_b_matrix" in scope[
        "owned_capabilities"
    ]
    assert scope["downstream_ownership"][
        "SONIC construction from the primitive Wilson B matrix"
    ] == "SMITH"
    assert scope["downstream_ownership"][
        "B-prime, QM/force-field Hessian transformation, force-field construction and ZAFF"
    ] == "ARCHITECT"
    assert scope["downstream_ownership"][
        "internal-to-Cartesian realization, geometry optimization and scans"
    ] == "LINK"
    assert scope["downstream_ownership"][
        "PES-point proposal through the LINK protocol"
    ] == "SENTINEL"
    assert "force_field_parameter_fitting" in scope["excluded_capabilities"]
    assert (
        "primitive_space_structural_improvement_with_cv_conjugation_and_selected_pairs"
        in scope["owned_capabilities"]
    )
    assert not any("zaff" in item.lower() for item in scope["owned_capabilities"])
    assert not any("b_prime" in item.lower() for item in scope["owned_capabilities"])
    assert "derive_pic_force_field_from_xyzin" not in matrix_oracle.__all__
    assert "select_sparse_pic_hessian" not in matrix_oracle.__all__
    assert "evaluate_cv_exponential_field" not in matrix_oracle.__all__
    assert "OracleGICForgeController" not in matrix_oracle.__all__
    assert "OracleGFController" not in matrix_oracle.__all__
    assert not hasattr(matrix_oracle, "OracleGICForgeController")
    assert not hasattr(matrix_oracle, "OracleGFController")
    assert find_spec("matrix_oracle.force_field") is None
    assert find_spec("matrix_oracle.coupling_selection") is None
    assert scope["scientific_model"] == {
        "observables_with_qm": "CM5 charges + Mayer bond orders",
        "observables_with_native_xtb": "SCC charges + Mayer bond orders + Mulliken spin populations",
        "native_xtb_executor": "MATRIX-GFN2 or MATRIX-spGFN2; definitions and provenance remain explicit",
        "observables_without_qm": "electronegativity charges + Pauling bond orders",
        "availability_rule": (
            "the QM pair is used only when both complete vectors are available; "
            "otherwise the geometry-only pair is used"
        ),
        "synthon": "one canonical seven-component continuous descriptor",
        "aromaticity": (
            "geometry-first p-orbital eligibility with 4n+2, fused-system and "
            "metal-coordinated eta5 criteria"
        ),
        "aromatic_planarity": (
            "persistent local-ring plane projection with shared-atom averaging"
        ),
        "fragment_differential_geometry": (
            "q_target(low) + [q_fragment(accurate) - q_fragment(low)] for "
            "bonds, angles, dihedrals and out-of-plane coordinates"
        ),
        "cv_posterior": "radius-aware-period-line Gaussian",
        "descriptor_vdw_radii": "Merz-Kollman/Bondi",
        "uff_nonbonded_radii": "UFF only inside the UFF potential",
    }


def test_oracle_has_no_force_field_compatibility_command() -> None:
    with pytest.raises(SystemExit):
        build_oracle_cli_parser().parse_args(["pic-force-field"])


def test_standalone_gui_launcher_targets_only_the_oracle_window() -> None:
    args = build_oracle_gui_parser().parse_args(["molecule.xyzin", "--smoke-test"])
    assert args.xyzin == Path("molecule.xyzin")
    assert args.smoke_test


def test_standalone_gui_launcher_forwards_a_pure_launch_request(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    forwarded: list[list[str] | None] = []

    def runner(argv: list[str] | None) -> int:
        forwarded.append(argv)
        return 17

    monkeypatch.setattr(oracle_gui, "_load_matrix_gui_runner", lambda: runner)
    assert (
        oracle_gui.run(
            ["molecule.xyzin", "--workdir", str(tmp_path), "--smoke-test"]
        )
        == 17
    )
    assert forwarded == [
        ["ORACLE", "molecule.xyzin", "--workdir", str(tmp_path), "--smoke-test"]
    ]


def test_complete_report_is_frozen_human_and_machine_readable(tmp_path: Path) -> None:
    xyzin = tmp_path / "benzene.xyzin"
    machine = tmp_path / "benzene.oracle.json"
    human = tmp_path / "benzene.oracle.txt"
    result = analyze_structure(
        _example("benzene.xyz"),
        xyzin,
        report=machine,
        human_report=human,
    )
    payload = json.loads(machine.read_text(encoding="utf-8"))
    report_text = human.read_text(encoding="utf-8")
    assert payload["schema"] == ORACLE_REPORT_SCHEMA
    assert payload["topology"]["topology_sha256"] == result.topology_sha256
    assert len(payload["primitive_coordinates"]["definitions"]) == result.primitive_count
    assert "ORACLE MOLECULAR PERCEPTION REPORT" in report_text
    assert "CONTINUOUS ATOM DESCRIPTORS" in report_text
    assert "REDUNDANT PRIMITIVE COORDINATES" in report_text
    assert "ARCHITECT owns Hessian reduction and ZAFF" in report_text

    frozen = write_oracle_analysis_reports(xyzin)
    assert frozen["topology"]["topology_sha256"] == result.topology_sha256
    assert frozen["output_sha256"] == payload["output_sha256"]

    snapshot = inspect_oracle(xyzin)
    assert len(snapshot.synthons) == 12
    assert len(snapshot.primitives) == result.primitive_count
    assert all(len(row) == 12 for row in snapshot.synthons)


def test_parallel_oracle_perception_preserves_manifest_order(tmp_path: Path) -> None:
    requests = (
        OracleAnalysisRequest(
            source=_example("quasi_symmetric_water.xyz"),
            output=tmp_path / "water.xyzin",
            human_report=tmp_path / "water.oracle.txt",
            cartesian_symmetrization="apply",
        ),
        OracleAnalysisRequest(
            source=_example("benzene.xyz"),
            output=tmp_path / "benzene.xyzin",
            report=tmp_path / "benzene.oracle.json",
        ),
    )
    results = analyze_structures(requests, workers=2)
    assert [result.output.name for result in results] == ["water.xyzin", "benzene.xyzin"]
    assert [result.point_group for result in results] == ["C2v", "D6h"]
    assert all(result.status == "PASS" for result in results)
