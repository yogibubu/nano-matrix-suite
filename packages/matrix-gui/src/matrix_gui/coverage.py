"""Automatic drift audit across tool contracts, workflows and desktop panels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from matrix_core import (
    PACKAGE_CAPABILITIES,
    PROGRAM_DEFINITIONS,
    TOOL_CONTRACTS,
    operation_contracts,
    operation_registry_issues,
    package_registry_issues,
    package_registry_payload,
    workflow_recipes,
)

from .registry import matrix_tool_window, matrix_tool_windows, workflow_tool_window_key


@dataclass(frozen=True)
class CoverageIssue:
    category: str
    key: str
    message: str


@dataclass(frozen=True)
class CapabilityCoverageReport:
    registered_packages: int
    registered_capabilities: int
    direct_packages: int
    provider_packages: int
    tool_contracts: int
    workflow_recipes: int
    workflow_steps: int
    gui_windows: int
    issues: tuple[CoverageIssue, ...]
    panel_contract_packages: tuple[str, ...] = ()
    owner_only_packages: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.issues

    @property
    def summary(self) -> str:
        status = "complete" if self.complete else f"{len(self.issues)} gap(s)"
        return (
            f"Capability coverage {status}: {self.registered_packages} packages, "
            f"{self.registered_capabilities} capabilities, "
            f"{self.tool_contracts} tool contracts, "
            f"{self.workflow_recipes} workflows, {self.workflow_steps} steps and "
            f"{self.gui_windows} scientific windows. "
            f"Direct/orchestrator coverage: {len(self.panel_contract_packages)} packages "
            f"with panel contracts; {len(self.owner_only_packages)} owner-only/CLI packages"
            f" ({', '.join(self.owner_only_packages) or 'none'})."
        )


def capability_coverage_report() -> CapabilityCoverageReport:
    issues: list[CoverageIssue] = []
    specs = matrix_tool_windows()
    spec_keys = {item.key for item in specs}
    contracts = tuple(item for item in TOOL_CONTRACTS if item.key != "gui")
    recipes = workflow_recipes()
    package_payload = package_registry_payload()

    for message in package_registry_issues():
        issues.append(CoverageIssue("package-registry", "suite", message))
    for message in operation_registry_issues():
        issues.append(CoverageIssue("operation-registry", "suite", message))

    operation_owners = {operation.owner_package for operation in operation_contracts()}
    contract_keys = {contract.key for contract in TOOL_CONTRACTS}
    panel_contract_packages: list[str] = []
    owner_only_packages: list[str] = []

    package_contracts: dict[str, set[str]] = {}
    artifact_producers: dict[str, set[str]] = {}
    known_programs = {definition[0] for definition in PROGRAM_DEFINITIONS}
    for package in PACKAGE_CAPABILITIES:
        for contract_key in package.tool_contracts:
            if contract_key not in contract_keys:
                issues.append(
                    CoverageIssue(
                        "unknown-tool-contract",
                        package.package,
                        f"declared tool contract {contract_key!r} is not registered",
                    )
                )
            package_contracts.setdefault(contract_key, set()).add(package.package)
        if package.keymaker_mode in {"direct", "orchestrator"}:
            owned = package.package in operation_owners
            executable = any(
                entry.strip() for entry in (*package.commands, *package.python_apis)
            )
            if not owned:
                issues.append(
                    CoverageIssue(
                        "package-without-operation-owner",
                        package.package,
                        "no canonical operation is owned by this direct/orchestrator package",
                    )
                )
            if not executable:
                issues.append(
                    CoverageIssue(
                        "package-without-executor",
                        package.package,
                        "direct/orchestrator package declares no command or Python API executor",
                    )
                )
            if contract_keys.intersection(package.tool_contracts):
                panel_contract_packages.append(package.package)
            elif owned and executable:
                owner_only_packages.append(package.package)
        for artifact in package.produced_artifacts:
            artifact_producers.setdefault(artifact, set()).add(package.package)
        for program in package.provider_programs:
            if program not in known_programs:
                issues.append(
                    CoverageIssue(
                        "unknown-provider-program",
                        package.package,
                        f"external program {program!r} is absent from the environment registry",
                    )
                )
        for artifact in package.consumed_artifacts:
            if not artifact:
                issues.append(
                    CoverageIssue(
                        "empty-artifact-contract",
                        package.package,
                        "consumed artifact ID is empty",
                    )
                )

    for package in PACKAGE_CAPABILITIES:
        for artifact in package.consumed_artifacts:
            if artifact not in artifact_producers:
                issues.append(
                    CoverageIssue(
                        "artifact-without-producer",
                        f"{package.package}:{artifact}",
                        "no MATRIX package declares this produced artifact",
                    )
                )

    for contract in contracts:
        if contract.key not in package_contracts:
            issues.append(
                CoverageIssue(
                    "tool-without-package-provider",
                    contract.key,
                    f"{contract.display_name} is not supplied by a registered package",
                )
            )
        try:
            gui_key = workflow_tool_window_key(contract.key)
        except KeyError:
            issues.append(
                CoverageIssue(
                    "tool-without-gui",
                    contract.key,
                    f"{contract.display_name} has no canonical desktop route",
                )
            )
            continue
        if gui_key not in spec_keys:
            issues.append(
                CoverageIssue(
                    "invalid-gui-route",
                    contract.key,
                    f"route points to unknown GUI window {gui_key}",
                )
            )

    for recipe in recipes:
        if not recipe.steps:
            issues.append(
                CoverageIssue("empty-workflow", recipe.key, "workflow has no executable steps")
            )
        for step in recipe.steps:
            try:
                workflow_tool_window_key(step.tool)
            except KeyError:
                issues.append(
                    CoverageIssue(
                        "workflow-step-without-gui",
                        f"{recipe.key}:{step.id}",
                        f"tool contract {step.tool} has no scientific panel",
                    )
                )

    asset_root = Path(__file__).resolve().parent / "assets"
    for spec in specs:
        logo = asset_root / f"{spec.key}.png"
        if not logo.is_file():
            issues.append(
                CoverageIssue(
                    "missing-gui-asset",
                    spec.key,
                    f"window logo is missing: {logo.name}",
                )
            )
        try:
            matrix_tool_window(spec.key)
        except KeyError:
            issues.append(
                CoverageIssue(
                    "unresolvable-window",
                    spec.key,
                    "registered window cannot be resolved",
                )
            )

    return CapabilityCoverageReport(
        registered_packages=len(PACKAGE_CAPABILITIES),
        registered_capabilities=int(package_payload["capability_count"]),
        direct_packages=sum(
            item.keymaker_mode in {"direct", "orchestrator"} for item in PACKAGE_CAPABILITIES
        ),
        provider_packages=sum(item.keymaker_mode == "provider" for item in PACKAGE_CAPABILITIES),
        tool_contracts=len(contracts),
        workflow_recipes=len(recipes),
        workflow_steps=sum(len(recipe.steps) for recipe in recipes),
        gui_windows=len(specs),
        issues=tuple(issues),
        panel_contract_packages=tuple(panel_contract_packages),
        owner_only_packages=tuple(owner_only_packages),
    )
