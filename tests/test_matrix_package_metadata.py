from __future__ import annotations

from pathlib import Path
import re
import tomllib


_INTERNAL_REQUIREMENT = re.compile(
    r"^(matrix-[A-Za-z0-9-]+)(?:\[[^]]+\])?==([^; ]+)$"
)


def test_internal_package_requirements_pin_present_component_versions() -> None:
    repository = Path(__file__).resolve().parents[1]
    records: dict[str, tuple[str, dict[str, object]]] = {}
    for pyproject in sorted((repository / "packages").glob("*/pyproject.toml")):
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        records[str(project["name"])] = (str(project["version"]), project)

    violations: list[str] = []
    for package, (_version, project) in sorted(records.items()):
        groups = {
            "dependencies": project.get("dependencies", ()),
            **project.get("optional-dependencies", {}),
        }
        for group, requirements in groups.items():
            for requirement in requirements:
                text = str(requirement)
                if not text.startswith("matrix-"):
                    continue
                match = _INTERNAL_REQUIREMENT.fullmatch(text)
                if match is None:
                    violations.append(f"{package}:{group}: unpinned {text}")
                    continue
                dependency, required_version = match.groups()
                if dependency not in records:
                    violations.append(
                        f"{package}:{group}: missing in-tree package {dependency}"
                    )
                    continue
                actual_version = records[dependency][0]
                if required_version != actual_version:
                    violations.append(
                        f"{package}:{group}: {dependency} requires "
                        f"{required_version}, repository has {actual_version}"
                    )
    assert violations == []


def test_all_components_match_canonical_monorepo_version() -> None:
    repository = Path(__file__).resolve().parents[1]
    expected = (repository / "VERSION").read_text(encoding="utf-8").strip()
    versions = {
        str(
            tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
                "version"
            ]
        )
        for pyproject in (
            repository / "pyproject.toml",
            *sorted((repository / "packages").glob("*/pyproject.toml")),
        )
    }
    assert versions == {expected}


def test_core_runtime_version_matches_canonical_version() -> None:
    repository = Path(__file__).resolve().parents[1]
    expected = (repository / "VERSION").read_text(encoding="utf-8").strip()
    from matrix_core.version import MATRIX_VERSION

    assert MATRIX_VERSION == expected


def test_public_runtime_versions_match_canonical_version() -> None:
    repository = Path(__file__).resolve().parents[1]
    expected = (repository / "VERSION").read_text(encoding="utf-8").strip()
    from matrix_architect import __version__ as architect_version
    from matrix_morpheus import __version__ as morpheus_version
    from matrix_oracle import __version__ as oracle_version

    assert {architect_version, morpheus_version, oracle_version} == {expected}


def test_current_release_surfaces_match_canonical_version() -> None:
    from tools.maintenance.sync_matrix_versions import (
        CURRENT_VERSION_SURFACES,
        synchronized_version_surface,
    )

    repository = Path(__file__).resolve().parents[1]
    expected = (repository / "VERSION").read_text(encoding="utf-8").strip()
    for path in CURRENT_VERSION_SURFACES:
        text = path.read_text(encoding="utf-8")
        assert expected in text
        assert synchronized_version_surface(path, text, expected) == text
    assert (repository / "docs" / "releases" / f"ORACLE_{expected}.md").is_file()
    assert (repository / "docs" / "releases" / f"MORPHEUS_{expected}.md").is_file()


def test_removed_root_source_shims_do_not_return() -> None:
    repository = Path(__file__).resolve().parents[1]
    for name in ("matrix", "matrix_oracle", "oracle", "oracle_gui"):
        assert not (repository / name).exists()
    assert not (
        repository / "packages" / "matrix-oracle" / "src" / "oracle_gui"
    ).exists()


def test_installed_entrypoints_have_canonical_owners() -> None:
    repository = Path(__file__).resolve().parents[1]
    cli_project = tomllib.loads(
        (repository / "packages" / "matrix-cli" / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )["project"]
    oracle_project = tomllib.loads(
        (repository / "packages" / "matrix-oracle" / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )["project"]
    assert cli_project["scripts"] == {
        "matrix": "matrix_cli.cli:matrix_main",
        "link": "matrix_cli.cli:link_main",
        "smith": "matrix_cli.cli:smith_main",
    }
    assert oracle_project["scripts"]["oracle"] == "matrix_oracle.cli:main"


def test_matrix_cli_aggregates_every_other_installable_component() -> None:
    repository = Path(__file__).resolve().parents[1]
    package_projects = {
        str(project["name"]): project
        for pyproject in sorted((repository / "packages").glob("*/pyproject.toml"))
        for metadata in (tomllib.loads(pyproject.read_text(encoding="utf-8")),)
        if metadata.get("tool", {}).get("matrix", {}).get("release") is not False
        for project in (metadata["project"],)
    }
    cli_dependencies = {
        match.group(1)
        for requirement in package_projects["matrix-cli"]["dependencies"]
        for match in (_INTERNAL_REQUIREMENT.fullmatch(str(requirement)),)
        if match is not None
    }

    assert cli_dependencies == set(package_projects) - {"matrix-cli"}


def test_isolated_import_gate_defaults_to_release_packages() -> None:
    from tools.audit.verify_isolated_package_imports import (
        _default_packages,
        _metadata,
    )

    selected = set(_default_packages(_metadata()))
    assert "matrix-geomlearn" not in selected
    assert "matrix-pdvci" not in selected
    assert "matrix-fragment-ndo" not in selected
    assert {"matrix-cli", "matrix-neo", "matrix-rovib", "matrix-trinity"} <= selected


def test_user_facing_sources_do_not_invoke_removed_module_launchers() -> None:
    repository = Path(__file__).resolve().parents[1]
    marker = "python " + "-m "
    forbidden = (marker + "matrix", marker + "oracle")
    suffixes = {".md", ".py", ".sh", ".tex", ".toml", ".yaml", ".yml"}
    offenders: list[str] = []
    for root_name in ("README.md", "docs", "examples", "packages", "scripts", "tools"):
        root = repository / root_name
        candidates = (root,) if root.is_file() else root.rglob("*")
        for path in candidates:
            if not path.is_file() or path.suffix not in suffixes:
                continue
            if "build" in path.parts or any(part.endswith(".egg-info") for part in path.parts):
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for invocation in forbidden:
                if invocation + " " in text or invocation + "\n" in text:
                    offenders.append(str(path.relative_to(repository)))
                    break
    assert not offenders, f"removed module launchers remain documented: {sorted(offenders)}"


def test_standalone_release_verifiers_do_not_require_suite_entrypoints() -> None:
    repository = Path(__file__).resolve().parents[1]
    oracle_verifier = (
        repository / "tools" / "audit" / "verify_oracle_install.py"
    ).read_text(encoding="utf-8")
    smith_verifier = (
        repository / "tools" / "audit" / "verify_smith_install.py"
    ).read_text(encoding="utf-8")

    assert 'bin/matrix"' not in oracle_verifier
    assert "Scripts/matrix.exe" not in oracle_verifier
    assert 'scripts / "smith"' not in smith_verifier


def test_ci_bootstrap_installs_declared_entrypoints() -> None:
    repository = Path(__file__).resolve().parents[1]
    workflow = (repository / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    bootstrap = workflow.split("- name: Bootstrap MATRIX environment", 1)[1]
    bootstrap = bootstrap.split("- name: Smoke test CLI and imports", 1)[0]

    assert "matrix-install-source" in bootstrap


def test_matrix_cli_keeps_modular_dispatch_and_parser_boundaries() -> None:
    repository = Path(__file__).resolve().parents[1]
    package = repository / "packages" / "matrix-cli" / "src" / "matrix_cli"
    expected_families = {
        "acquisition.py",
        "backends.py",
        "core.py",
        "fragments.py",
        "morpheus.py",
        "references.py",
        "smith.py",
        "spectroscopy.py",
        "trinity.py",
    }

    assert len((package / "cli.py").read_text(encoding="utf-8").splitlines()) < 250
    assert len((package / "parser.py").read_text(encoding="utf-8").splitlines()) < 100
    assert expected_families <= {
        path.name for path in (package / "commands").glob("*.py")
    }
    assert expected_families <= {
        path.name for path in (package / "parsers").glob("*.py")
    }


def test_matrix_core_remains_dependency_light_infrastructure() -> None:
    repository = Path(__file__).resolve().parents[1]
    core_project = tomllib.loads(
        (repository / "packages" / "matrix-core" / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )["project"]
    core = repository / "packages" / "matrix-core" / "src" / "matrix_core"
    removed_scientific_modules = {
        "compute.py",
        "diagonalizer.py",
        "geometry_alignment.py",
        "isotopologues.py",
        "numerics.py",
        "qm_resources.py",
        "xyzin_geometry.py",
    }

    assert core_project.get("dependencies", []) == []
    assert removed_scientific_modules.isdisjoint(
        path.name for path in core.glob("*.py")
    )
    assert not (core / "basis_sets").exists()
    assert not (core / "parameters").exists()


def test_extracted_core_capabilities_have_narrow_canonical_owners() -> None:
    repository = Path(__file__).resolve().parents[1]
    assert (
        repository
        / "packages"
        / "matrix-numerics"
        / "src"
        / "matrix_numerics"
        / "diagonalizer.py"
    ).is_file()
    assert (
        repository
        / "packages"
        / "matrix-chem"
        / "src"
        / "matrix_chem"
        / "geometry_alignment.py"
    ).is_file()
    assert (
        repository
        / "packages"
        / "matrix-qm"
        / "src"
        / "matrix_qm"
        / "resources.py"
    ).is_file()
    assert (
        repository
        / "packages"
        / "matrix-smith"
        / "src"
        / "matrix_smith"
        / "parameters"
        / "bdpcs3.py"
    ).is_file()


def test_former_monoliths_keep_their_extracted_module_boundaries() -> None:
    repository = Path(__file__).resolve().parents[1]
    sources = {
        "matrix_cli.cli": (
            repository / "packages" / "matrix-cli" / "src" / "matrix_cli" / "cli.py",
            6000,
        ),
        "matrix_smith.definition": (
            repository
            / "packages"
            / "matrix-smith"
            / "src"
            / "matrix_smith"
            / "definition.py",
            # The definition module retains the public orchestration
            # boundary; its chart-routing additions now fit below this
            # maintenance ceiling while the extracted helpers remain
            # separate modules.
            3200,
        ),
        "matrix_morpheus.fit": (
            repository
            / "packages"
            / "matrix-morpheus"
            / "src"
            / "matrix_morpheus"
            / "fit.py",
            2600,
        ),
    }
    for module, (path, maximum_lines) in sources.items():
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count < maximum_lines, f"{module} grew back to {line_count} lines"

    extracted = (
        "packages/matrix-cli/src/matrix_cli/parser.py",
        "packages/matrix-smith/src/matrix_smith/numerics.py",
        "packages/matrix-smith/src/matrix_smith/evaluation.py",
        "packages/matrix-smith/src/matrix_smith/gaussian_export.py",
        "packages/matrix-smith/src/matrix_smith/primitive_generation.py",
        "packages/matrix-smith/src/matrix_smith/symmetrization.py",
        "packages/matrix-smith/src/matrix_smith/topology_io.py",
        "packages/matrix-morpheus/src/matrix_morpheus/constraints.py",
        "packages/matrix-morpheus/src/matrix_morpheus/coordinate_model.py",
        "packages/matrix-morpheus/src/matrix_morpheus/fit_outputs.py",
        "packages/matrix-morpheus/src/matrix_morpheus/measurement_model.py",
        "packages/matrix-morpheus/src/matrix_morpheus/solver.py",
    )
    assert all((repository / relative).is_file() for relative in extracted)
