from __future__ import annotations

import importlib
import json
from pathlib import Path
import tomllib

from matrix_core import (
    ExternalProgram,
    MachineLimits,
    MatrixEnvironment,
    PACKAGE_CAPABILITIES,
    PACKAGE_CAPABILITY_REGISTRY_SCHEMA,
    capability_providers,
    package_capability,
    package_registry_issues,
    package_registry_payload,
    package_registry_v2_payload,
    package_registry_schema_path,
    RemoteMachine,
)
from matrix_gui import runtime_capabilities_from_environment
from matrix_gui.app import run as run_matrix_gui
from matrix_gui.coverage import capability_coverage_report
from matrix_gui.keymaker_cli import run as run_matrix_keymaker


def _resolve_python_api(path: str) -> object:
    parts = path.split(".")
    for module_end in range(len(parts), 0, -1):
        try:
            resolved: object = importlib.import_module(".".join(parts[:module_end]))
        except ModuleNotFoundError:
            continue
        for attribute in parts[module_end:]:
            resolved = getattr(resolved, attribute)
        return resolved
    raise AssertionError(f"Could not import registered Python API: {path}")


def test_package_registry_matches_every_installable_component():
    root = Path(__file__).resolve().parents[1]
    expected = {
        path.parent.name
        for path in (root / "packages").glob("*/pyproject.toml")
        if tomllib.loads(path.read_text(encoding="utf-8"))
        .get("tool", {}).get("matrix", {}).get("release") is not False
    }

    assert len(expected) == 43
    assert {record.package for record in PACKAGE_CAPABILITIES} == expected
    assert package_registry_issues(expected) == ()
    assert all(record.capabilities for record in PACKAGE_CAPABILITIES)
    assert all(
        record.commands or record.python_apis
        for record in PACKAGE_CAPABILITIES
        if record.keymaker_mode in {"direct", "orchestrator"}
    )


def test_package_registry_payload_validates_against_bundled_schema():
    schema = json.loads(package_registry_schema_path().read_text(encoding="utf-8"))
    payload = package_registry_payload()

    assert schema["$id"] == PACKAGE_CAPABILITY_REGISTRY_SCHEMA
    assert set(schema["required"]) == set(payload)
    assert json.loads(json.dumps(payload)) == payload
    try:
        import jsonschema
    except ModuleNotFoundError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(payload, schema)
    assert payload["schema"] == PACKAGE_CAPABILITY_REGISTRY_SCHEMA
    assert payload["package_count"] == 43
    assert payload["capability_count"] >= 100


def test_package_registry_v2_exposes_hardware_requirements():
    payload = package_registry_v2_payload()
    mifune = next(item for item in payload["packages"] if item["package"] == "matrix-mifune")
    assert payload["schema"] == "matrix.package-capability-registry.v2"
    assert mifune["capability_requirements"]["NEURAL_ENGINE_DYNAMICS_ACCELERATION"]["architectures"] == ["arm64"]


def test_every_registered_python_api_resolves():
    for record in PACKAGE_CAPABILITIES:
        for python_api in record.python_apis:
            assert _resolve_python_api(python_api) is not None, (
                f"{record.package} declares an unavailable Python API: {python_api}"
            )


def test_architect_and_zaff_are_distinct_authoring_and_runtime_providers():
    architect = package_capability("architect")
    zaff = package_capability("zaff")

    assert architect.role == "field-authoring"
    assert architect.keymaker_mode == "direct"
    assert "ZAFF_FORCE_FIELD_CONSTRUCTION" in architect.capabilities
    assert zaff.role == "resident-field-runtime"
    assert zaff.keymaker_mode == "provider"
    assert "ZAFF_ENERGY_GRADIENT_HESSIAN" in zaff.capabilities
    assert capability_providers("ZAFF_EVALUATION") == (zaff,)


def test_epoc_is_the_exclusive_boundary_field_provider():
    epoc = package_capability("epoc")

    assert epoc.role == "boundary-field-runtime"
    assert epoc.keymaker_mode == "provider"
    assert capability_providers("ELLIPSOIDAL_BOUNDARY") == (epoc,)
    assert "matrix.epoc.boundary.v1" in epoc.produced_artifacts
    assert "matrix.epoc.evaluation.v1" in epoc.produced_artifacts


def test_typed_onic_capabilities_have_canonical_smith_link_and_keymaker_owners():
    smith = package_capability("smith")
    link = package_capability("link")
    cli = package_capability("cli")
    keymaker = package_capability("gui")

    assert "TYPED_ONIC_SELF_CONTAINED_ARTIFACT" in smith.capabilities
    assert "matrix.smith.typed_onic_artifact.v1" in smith.produced_artifacts
    assert "TYPED_ONIC_RUNTIME" in link.capabilities
    assert "matrix.smith.typed_onic_artifact.v1" in link.consumed_artifacts
    assert capability_providers("TYPED_ONIC_CLI") == (cli,)
    assert capability_providers("TYPED_ONIC_KEYMAKER_ROUTING") == (keymaker,)


def test_smith_runtime_capabilities_report_complete_onic_surface():
    from matrix_smith import smith_capabilities

    onic = smith_capabilities()["onic"]
    assert onic["branches"] == ("TONIC", "CONIC", "SONIC")
    assert onic["self_contained_artifact_schema"] == (
        "matrix.smith.typed_onic_artifact.v1"
    )
    assert onic["general_sparse_b_prime"] is True


def test_niobe_is_a_direct_keymaker_inspection_tool():
    niobe = package_capability("niobe")
    assert niobe.import_name == "matrix_niobe"
    assert niobe.keymaker_mode == "direct"
    assert {"PROJECTION", "ARTIFACT_INSPECTION", "REPORT_GENERATION"}.issubset(
        niobe.capabilities
    )
    assert "niobe" in niobe.commands


def test_mifune_registry_exposes_current_dynamics_and_acceleration_modes():
    mifune = package_capability("mifune")

    assert {
        "MOLECULAR_DYNAMICS",
        "RIGID_BODY_DYNAMICS",
        "VARIABLE_CELL_NPT",
        "MULTIPLE_TIME_STEP_DYNAMICS",
        "GPU_DYNAMICS_ACCELERATION",
        "NEURAL_ENGINE_DYNAMICS_ACCELERATION",
        "DYNAMICS_CHECKPOINT",
    }.issubset(mifune.capabilities)
    assert capability_providers("VARIABLE_CELL_NPT") == (mifune,)


def test_every_qm_adapter_is_a_registered_provider():
    providers = {
        record.package: record.provider_programs
        for record in PACKAGE_CAPABILITIES
        if record.role == "qm-provider"
    }

    assert providers == {
        "matrix-cfour": ("cfour",),
        "matrix-et": ("et",),
        "matrix-gaussian": ("gdv", "g16"),
        "matrix-molpro": ("molpro",),
        "matrix-mrcc": ("mrcc",),
        "matrix-orca": ("orca",),
        "matrix-pyscf": ("pyscf",),
        "matrix-turbomole": ("turbomole",),
        "matrix-xtb": ("xtb",),
    }


def test_keymaker_coverage_and_cli_expose_the_full_registry(capsys):
    report = capability_coverage_report()

    assert report.complete, report.issues
    assert report.registered_packages == 43
    assert report.registered_capabilities >= 100
    assert report.direct_packages >= 15
    assert report.provider_packages >= 14

    assert run_matrix_gui(["--package-registry=json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package_count"] == 43

    assert run_matrix_keymaker(["--list-packages"]) == 0
    output = capsys.readouterr().out
    assert "matrix-zaff\tprovider" in output
    assert "matrix-epoc\tprovider" in output
    assert "matrix-switch\tprovider" in output
    assert "matrix-oracle\tprovider" in output
    assert "matrix-smith\tprovider" in output
    assert "matrix-link\tprovider" in output
    assert "matrix-apoc\tprovider" in output
    assert "matrix-neo\tsupport" in output
    assert "matrix-seraph\tdirect" in output
    assert "matrix-et\tprovider" in output


def test_keymaker_resolves_local_packages_and_remote_qm_candidates(tmp_path):
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path / "matrix"),
        projects_root=str(tmp_path / "projects"),
        programs=(
            ExternalProgram("g16", "Gaussian 16", "qm"),
            ExternalProgram("et", "eT", "qm"),
        ),
        local_limits=MachineLimits(processors=4, memory_gb=16.0),
        remote_machines=(
            RemoteMachine(
                "ORACLE",
                "oracle",
                engines=("cfour", "et"),
                limits=MachineLimits(processors=32, memory_gb=128.0),
            ),
            RemoteMachine(
                "MAC-STUDIO",
                "mac-studio",
                engines=("g16",),
                limits=MachineLimits(processors=12, memory_gb=64.0),
            ),
        ),
    )

    runtime = runtime_capabilities_from_environment(environment)

    assert len(runtime.packages) == 43
    assert runtime.package("zaff").local_ready
    assert runtime.package("et").remote_machines == ("ORACLE",)
    assert runtime.package("cfour").remote_machines == ("ORACLE",)
    assert runtime.package("gaussian").remote_machines == ("MAC-STUDIO",)
    assert runtime.providers("QM_PROVIDER_ET") == (runtime.package("et"),)
