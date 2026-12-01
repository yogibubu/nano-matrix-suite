"""Capability-driven GUI choices derived from the persistent MATRIX environment."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path

from matrix_core import (
    AvailabilityInventory,
    PACKAGE_CAPABILITIES,
    MatrixEnvironment,
    PackageCapability,
    default_environment,
    discover_execution_combinations,
    load_runtime_environment,
    refresh_runtime_environment,
)


ROUTING_DECISION_SCHEMA = "matrix.keymaker.routing_decision.v1"


@dataclass(frozen=True)
class BackendCapability:
    key: str
    label: str
    local: bool
    remote_machines: tuple[str, ...] = ()
    reason: str = ""

    @property
    def available(self) -> bool:
        return self.local or bool(self.remote_machines)


@dataclass(frozen=True)
class PackageExecutionCapability:
    """Runtime readiness of one registered package on local/remote candidates."""

    contract: PackageCapability
    local_installed: bool
    local_ready: bool
    local_programs: tuple[str, ...] = ()
    remote_machines: tuple[str, ...] = ()
    reason: str = ""

    @property
    def available(self) -> bool:
        return self.local_ready or bool(self.remote_machines)

    @property
    def package(self) -> str:
        return self.contract.package


@dataclass(frozen=True)
class RuntimeCapabilities:
    environment: MatrixEnvironment
    availability: AvailabilityInventory
    backends: tuple[BackendCapability, ...]
    packages: tuple[PackageExecutionCapability, ...]

    def backend(self, key: str) -> BackendCapability | None:
        normalized = key.strip().casefold()
        return next((item for item in self.backends if item.key == normalized), None)

    def package(self, package: str) -> PackageExecutionCapability | None:
        normalized = str(package).strip().casefold().replace("_", "-")
        if not normalized.startswith("matrix-"):
            normalized = f"matrix-{normalized}"
        return next(
            (item for item in self.packages if item.contract.package == normalized),
            None,
        )

    def providers(self, capability: str) -> tuple[PackageExecutionCapability, ...]:
        normalized = str(capability).strip().upper().replace("-", "_")
        return tuple(item for item in self.packages if normalized in item.contract.capabilities)

    @property
    def resource_summary(self) -> str:
        limits = self.environment.local_limits
        remotes = sum(1 for item in self.environment.remote_machines if item.enabled)
        return (
            f"Local: {limits.processors} CPU, {limits.memory_gb:g} GB, "
            f"{limits.gpu_count} GPU, {limits.neural_engine_count} Neural Engine, "
            f"{limits.max_concurrent_jobs} concurrent jobs · {remotes} remote machine(s)"
        )


@dataclass(frozen=True)
class ResourceEstimate:
    processors: int
    memory_gb: float
    available_memory_gb: float
    risk: str
    rationale: str

    @property
    def summary(self) -> str:
        return (
            f"Planning estimate: {self.processors} CPU, about {self.memory_gb:g} GB "
            f"(available {self.available_memory_gb:g} GB) · {self.risk}. {self.rationale}"
        )


def decide_backend_route(
    capabilities: RuntimeCapabilities,
    backend: str,
    *,
    preferred_target: str = "",
) -> dict[str, object]:
    """Return an explicit, reviewable route decision without starting work."""
    key = str(backend).strip().casefold()
    item = capabilities.backend(key)
    if item is None:
        return {
            "schema": ROUTING_DECISION_SCHEMA,
            "status": "blocked",
            "backend": key,
            "target": "",
            "candidates": [],
            "rule": "backend_must_be_registered",
            "reason": "backend is not registered in the capability profile",
        }
    candidates = ("local", *item.remote_machines) if item.local else item.remote_machines
    requested = str(preferred_target).strip()
    if requested:
        normalized = "local" if requested.casefold() == "local" else requested
        if normalized not in candidates:
            return {
                "schema": ROUTING_DECISION_SCHEMA,
                "status": "blocked",
                "backend": key,
                "target": "",
                "candidates": list(candidates),
                "rule": "preferred_target_must_be_capable",
                "reason": f"preferred target {requested!r} cannot provide backend {key!r}",
            }
        target = normalized
        rule = "explicit_preferred_target"
    elif candidates:
        target = candidates[0]
        rule = "local_first_then_declared_remote_order"
    else:
        return {
            "schema": ROUTING_DECISION_SCHEMA,
            "status": "blocked",
            "backend": key,
            "target": "",
            "candidates": [],
            "rule": "capability_required",
            "reason": item.reason or "no capable execution target is available",
        }
    return {
        "schema": ROUTING_DECISION_SCHEMA,
        "status": "accepted",
        "backend": key,
        "target": target,
        "candidates": list(candidates),
        "rule": rule,
        "reason": item.reason,
        "execution_started": False,
    }


def estimate_qm_resources(
    capabilities: RuntimeCapabilities,
    *,
    atom_count: int,
    derivative_order: int = 1,
    remote_machine: str = "",
) -> ResourceEstimate:
    """Return a conservative scheduling estimate, never a scientific guarantee."""
    if atom_count < 1:
        raise ValueError("atom count must be positive")
    if derivative_order not in {0, 1, 2, 3, 4}:
        raise ValueError("derivative order must be between zero and four")
    limits = capabilities.environment.local_limits
    if remote_machine:
        machine = next(
            (
                item
                for item in capabilities.environment.remote_machines
                if item.enabled and item.name == remote_machine
            ),
            None,
        )
        if machine is None:
            raise ValueError(f"unknown enabled remote machine: {remote_machine}")
        limits = machine.limits
    scale = (1.0, 1.5, 3.0, 6.0, 10.0)[derivative_order]
    memory = max(2.0, round(scale * atom_count * atom_count / 180.0, 1))
    processors = min(limits.processors, max(1, min(32, atom_count // 2 + derivative_order)))
    ratio = memory / limits.memory_gb
    risk = (
        "resource profile adequate"
        if ratio <= 0.7
        else "memory margin limited"
        if ratio <= 1.0
        else "estimated memory exceeds profile"
    )
    return ResourceEstimate(
        processors=processors,
        memory_gb=memory,
        available_memory_gb=limits.memory_gb,
        risk=risk,
        rationale="Heuristic based on system size and requested derivative order.",
        )


_RUNTIME_CAPABILITY_CACHE: dict[tuple[str, int], RuntimeCapabilities] = {}


def load_runtime_capabilities(workspace_root: Path | str | None = None) -> RuntimeCapabilities:
    profile = _environment_profile_path(workspace_root)
    if profile is not None:
        key = (str(profile), profile.stat().st_mtime_ns)
        cached = _RUNTIME_CAPABILITY_CACHE.get(key)
        if cached is not None:
            return cached
    environment = _load_environment(workspace_root)
    capabilities = runtime_capabilities_from_environment(environment)
    if profile is not None:
        _RUNTIME_CAPABILITY_CACHE[key] = capabilities
    return capabilities


def runtime_capabilities_from_environment(
    environment: MatrixEnvironment,
) -> RuntimeCapabilities:
    """Build GUI capability rows from an already loaded environment profile."""
    programs = {item.key: item for item in environment.programs if item.category == "qm"}
    availability = discover_execution_combinations(environment)
    rows: list[BackendCapability] = []
    for key in availability.backends:
        if key in {"zaff", "matrix_gfn2", "pyscf", "pyfock"}:
            label = {
                "zaff": "ZAFF resident",
                "matrix_gfn2": "MATRIX-GFN2 (autonomous)",
                "pyscf": "PySCF (bundled)",
                "pyfock": "PyFock (bundled)",
            }[key]
            rows.append(
                BackendCapability(
                    key=key,
                    label=label,
                    local=True,
                    reason="bundled resident MATRIX backend",
                )
            )
            continue
        combinations = availability.combinations_for(key)
        local = any(item.kind == "local" for item in combinations)
        if key == "gaussian":
            label = "Gaussian-compatible (GDV/G16)"
        else:
            label = programs[key].label if key in programs else key
        remote = availability.remote_machines_for(key)
        rows.append(
            BackendCapability(
                key=key,
                label=label,
                local=local,
                remote_machines=remote,
                reason=(
                    "available locally"
                    if local
                    else f"available on {', '.join(remote)}"
                    if remote
                    else "not enabled in the MATRIX capability profile"
                ),
            )
        )
    return RuntimeCapabilities(
        environment=environment,
        availability=availability,
        backends=tuple(rows),
        packages=_package_execution_capabilities(environment, availability),
    )


def _package_execution_capabilities(
    environment: MatrixEnvironment,
    availability: AvailabilityInventory,
) -> tuple[PackageExecutionCapability, ...]:
    rows: list[PackageExecutionCapability] = []
    for contract in PACKAGE_CAPABILITIES:
        installed = importlib.util.find_spec(contract.import_name) is not None
        local_programs = tuple(
            key
            for key in contract.provider_programs
            if any(item.kind == "local" for item in availability.combinations_for(key))
        )
        remote_machines = tuple(dict.fromkeys(
            machine
            for key in contract.provider_programs
            for machine in availability.remote_machines_for(key)
        ))
        local_ready = installed and (not contract.provider_programs or bool(local_programs))
        if local_ready:
            reason = "package and required local capability are available"
        elif remote_machines:
            reason = "provider available on remote candidate(s): " + ", ".join(remote_machines)
        elif not installed:
            reason = "package is registered but not installed locally"
        elif contract.provider_programs:
            reason = "adapter installed; provider executable is not enabled locally"
        else:
            reason = "package is not ready"
        rows.append(
            PackageExecutionCapability(
                contract=contract,
                local_installed=installed,
                local_ready=local_ready,
                local_programs=local_programs,
                remote_machines=remote_machines,
                reason=reason,
            )
        )
    return tuple(rows)


def _load_environment(workspace_root: Path | str | None) -> MatrixEnvironment:
    project_profile = _environment_profile_path(workspace_root)
    if project_profile is not None:
        return refresh_runtime_environment(
            MatrixEnvironment.from_dict(
                json.loads(project_profile.read_text(encoding="utf-8"))
            )
        )
    config = Path(os.environ.get("MATRIX_CONFIG", "~/.config/matrix/environment.json")).expanduser()
    if config.is_file():
        return load_runtime_environment(config)
    return default_environment()


def _environment_profile_path(workspace_root: Path | str | None) -> Path | None:
    if workspace_root is None:
        return None
    project_profile = (
        Path(workspace_root).expanduser().resolve() / "state" / "matrix-environment.json"
    )
    return project_profile if project_profile.is_file() else None
