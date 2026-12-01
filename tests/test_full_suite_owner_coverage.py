"""Package-side coverage must not imply that every owner has a desktop panel."""

from dataclasses import replace

import pytest

from matrix_gui import coverage
from matrix_core.operation_registry import operation_contract
from matrix_core.tool_contracts import tool_contract


def _replace_package(monkeypatch, name, **changes):
    monkeypatch.setattr(
        coverage,
        "PACKAGE_CAPABILITIES",
        tuple(
            replace(package, **changes) if package.package == name else package
            for package in coverage.PACKAGE_CAPABILITIES
        ),
    )


def test_full_suite_distinguishes_owner_only_cli_from_panel_contracts():
    report = coverage.capability_coverage_report()
    expected = {
        "matrix-sparks", "matrix-mifune", "matrix-seraph", "matrix-rama",
        "matrix-cypher", "matrix-niobe", "matrix-cli",
    }

    assert report.complete, report.issues
    assert set(report.owner_only_packages) == expected
    assert "matrix-gui" in report.panel_contract_packages
    assert set(report.panel_contract_packages).isdisjoint(report.owner_only_packages)
    assert len(report.panel_contract_packages) + len(report.owner_only_packages) == report.direct_packages
    assert report.summary.startswith("Capability coverage complete:")
    assert "owner-only/CLI packages" in report.summary
    for name in expected:
        assert name in report.summary
    assert not expected.intersection(
        package.package
        for package in coverage.PACKAGE_CAPABILITIES
        if package.tool_contracts
    )


@pytest.mark.parametrize("name", ["matrix-sparks", "matrix-sentinel", "matrix-cli", "matrix-gui"])
def test_direct_and_orchestrator_packages_require_canonical_ownership(monkeypatch, name):
    operations = coverage.operation_contracts()
    monkeypatch.setattr(
        coverage, "operation_contracts",
        lambda: tuple(operation for operation in operations if operation.owner_package != name),
    )

    report = coverage.capability_coverage_report()

    assert not report.complete
    assert any(
        issue.category == "package-without-operation-owner" and issue.key == name
        for issue in report.issues
    )
    assert name not in report.owner_only_packages


def test_new_direct_package_cannot_hide_behind_an_existing_panel(monkeypatch):
    _replace_package(
        monkeypatch, "matrix-sparks", package="matrix-unowned",
        import_name="matrix_unowned", tool_contracts=("sentinel",),
    )

    report = coverage.capability_coverage_report()

    assert not report.complete
    assert any(
        issue.category == "package-without-operation-owner" and issue.key == "matrix-unowned"
        for issue in report.issues
    )


@pytest.mark.parametrize("name", ["matrix-sparks", "matrix-cli", "matrix-gui"])
def test_owner_requires_nonblank_executor_metadata(monkeypatch, name):
    # Nonempty tuples satisfy record construction; the audit must reject blank entries.
    _replace_package(monkeypatch, name, commands=("  ",), python_apis=("",))

    report = coverage.capability_coverage_report()

    assert not report.complete
    assert any(
        issue.category == "package-without-executor" and issue.key == name
        for issue in report.issues
    )
    assert name not in report.owner_only_packages


@pytest.mark.parametrize("name", ["matrix-sparks", "matrix-sentinel", "matrix-switch"])
def test_bogus_tool_contract_names_are_reported(monkeypatch, name):
    package = next(item for item in coverage.PACKAGE_CAPABILITIES if item.package == name)
    _replace_package(monkeypatch, name, tool_contracts=(*package.tool_contracts, "invented-panel"))

    report = coverage.capability_coverage_report()

    assert not report.complete
    assert any(
        issue.category == "unknown-tool-contract"
        and issue.key == name
        and "invented-panel" in issue.message
        for issue in report.issues
    )


def test_operation_registry_drift_is_reported(monkeypatch):
    monkeypatch.setattr(coverage, "operation_registry_issues", lambda: ("invalid owner API",))

    report = coverage.capability_coverage_report()

    assert not report.complete
    assert coverage.CoverageIssue("operation-registry", "suite", "invalid owner API") in report.issues


def test_report_new_fields_have_backward_compatible_defaults():
    report = coverage.CapabilityCoverageReport(0, 0, 0, 0, 0, 0, 0, 0, ())

    assert report.complete
    assert report.panel_contract_packages == ()
    assert report.owner_only_packages == ()
    assert report.summary.startswith("Capability coverage complete:")


def test_composite_support_service_keeps_owner_and_executor_without_claiming_a_panel(monkeypatch):
    package = next(
        item for item in coverage.PACKAGE_CAPABILITIES if item.package == "matrix-composite"
    )
    operation = operation_contract("composite")

    assert package.keymaker_mode == "support"
    assert operation.owner_package == package.package
    assert operation.owner_api in package.python_apis
    assert package.tool_contracts == ()
    assert package.consumed_artifacts == ("matrix.qm.result.v1",)
    assert package.produced_artifacts == ("matrix.composite.result.v1",)
    with pytest.raises(KeyError):
        tool_contract("composite")

    report = coverage.capability_coverage_report()
    assert report.complete, report.issues
    assert package.package not in report.panel_contract_packages
    assert package.package not in report.owner_only_packages

    _replace_package(monkeypatch, package.package, tool_contracts=("composite",))
    invalid_report = coverage.capability_coverage_report()
    assert not invalid_report.complete
    assert any(
        issue.category == "unknown-tool-contract" and issue.key == package.package
        for issue in invalid_report.issues
    )
