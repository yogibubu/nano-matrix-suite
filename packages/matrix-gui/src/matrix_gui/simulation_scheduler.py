"""Simulation adapter for the canonical MATRIX execution-routing policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from matrix_core import HostCapabilitySnapshot, MatrixEnvironment, route_host


SCHEDULER_SCHEMA = "matrix.keymaker.execution_target.v2"


@dataclass(frozen=True)
class MachineProbe:
    name: str
    host: str
    reachable: bool
    processors: int = 0
    memory_gb: float = 0.0
    active_jobs: int = 0
    max_concurrent_jobs: int = 1
    message: str = ""
    capabilities: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionTarget:
    schema: str
    kind: str
    name: str
    host: str
    processors: int
    memory_gb: float
    active_jobs: int
    max_concurrent_jobs: int
    reason: str
    dispatch: str
    report_location: str
    remote_probes: tuple[dict[str, Any], ...]
    workload_class: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def configured_machine_probes(
    environment: MatrixEnvironment,
    project_root: Path | str,
) -> tuple[MachineProbe, ...]:
    """Load qualified observations for every configured remote machine."""

    snapshot_path = (
        Path(project_root).expanduser().resolve()
        / "state"
        / "keymaker-remotes.json"
    )
    snapshots: dict[str, HostCapabilitySnapshot] = {}
    if snapshot_path.is_file():
        try:
            payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
            snapshots = {
                snapshot.name: snapshot
                for value in payload.get("nodes", ())
                for snapshot in (HostCapabilitySnapshot.from_dict(value),)
            }
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            snapshots = {}
    probes = []
    for machine in environment.remote_machines:
        if not machine.enabled:
            continue
        snapshot = snapshots.get(machine.name)
        if snapshot is None:
            probes.append(
                MachineProbe(
                    machine.name,
                    machine.host,
                    False,
                    message="no qualified capability snapshot",
                )
            )
            continue
        probes.append(
            MachineProbe(
                machine.name,
                machine.host,
                snapshot.reachable,
                min(machine.limits.processors, snapshot.limits.processors),
                min(machine.limits.memory_gb, snapshot.limits.memory_gb),
                0,
                min(
                    machine.limits.max_concurrent_jobs,
                    snapshot.limits.max_concurrent_jobs,
                ),
                snapshot.error or "qualified snapshot available",
                tuple(snapshot.capabilities),
            )
        )
    return tuple(probes)


def choose_execution_target(
    cost_estimate: Mapping[str, object],
    *,
    execution_mode: str,
    local_processors: int,
    local_memory_gb: float,
    local_active_jobs: int = 0,
    local_max_concurrent_jobs: int = 1,
    remotes: Sequence[MachineProbe] = (),
    local_capabilities: tuple[str, ...] = (),
    required_capabilities: tuple[str, ...] = (),
) -> ExecutionTarget:
    """Route a simulation through the same policy used by every MATRIX job."""

    remote_probes = tuple(remotes)
    candidates: list[dict[str, Any]] = [
        {
            "name": "KEYMAKER host",
            "kind": "local",
            "host": "",
            "reachable": True,
            "qualified": True,
            "max_jobs": max(1, int(local_max_concurrent_jobs)),
            "cpu_cores": max(1, int(local_processors)),
            "memory_gb": max(0.1, float(local_memory_gb)),
            "capabilities": list(local_capabilities),
            "packages": [],
            "programs": [],
            "native_backends": [],
        }
    ]
    allocations: list[dict[str, Any]] = [
        {
            "target": "KEYMAKER host",
            "status": "running",
            "cpu_cores": 0,
            "memory_gb": 0.0,
        }
        for _index in range(max(0, int(local_active_jobs)))
    ]
    for probe in remote_probes:
        candidates.append(
            {
                "name": probe.name,
                "kind": "remote",
                "host": probe.host,
                "reachable": probe.reachable,
                "qualified": probe.reachable,
                "qualification_issues": [] if probe.reachable else [probe.message],
                "max_jobs": max(1, int(probe.max_concurrent_jobs)),
                "cpu_cores": max(0, int(probe.processors)),
                "memory_gb": max(0.0, float(probe.memory_gb)),
                "capabilities": list(probe.capabilities),
                "packages": [],
                "programs": [],
                "native_backends": [],
            }
        )
        allocations.extend(
            {
                "target": probe.name,
                "status": "running",
                "cpu_cores": 0,
                "memory_gb": 0.0,
            }
            for _index in range(max(0, int(probe.active_jobs)))
        )
    request = {
        "cpu_cores": 1,
        "memory_gb": 0.1,
        "required_capabilities": tuple(required_capabilities),
        "execution_mode": str(execution_mode),
        "execution_preference": "auto",
        "workload_class": "auto",
        "estimated_walltime_seconds": float(
            cost_estimate.get("upper_seconds", 0.0) or 0.0
        ),
    }
    decision = route_host(candidates, request=request, allocations=allocations)
    selected = decision.target
    if selected is None:
        return ExecutionTarget(
            SCHEDULER_SCHEMA,
            "unavailable",
            "",
            "",
            0,
            0.0,
            0,
            0,
            decision.reason,
            "none",
            "keymaker-execution-host-local-desktop",
            tuple(probe.to_dict() for probe in remote_probes),
            decision.workload_class,
        )
    kind = str(selected["kind"])
    selected_probe = next(
        (probe for probe in remote_probes if probe.name == selected["name"]),
        None,
    )
    return ExecutionTarget(
        SCHEDULER_SCHEMA,
        kind,
        str(selected["name"]),
        str(selected.get("host", "")),
        int(selected["cpu_cores"]),
        float(selected["memory_gb"]),
        0 if selected_probe is None else selected_probe.active_jobs,
        int(selected["max_jobs"]),
        decision.reason,
        "keymaker-staged-ssh" if kind == "remote" else "local-process",
        "execution-host-local-desktop",
        tuple(probe.to_dict() for probe in remote_probes),
        decision.workload_class,
    )


__all__ = [
    "ExecutionTarget",
    "MachineProbe",
    "SCHEDULER_SCHEMA",
    "choose_execution_target",
    "configured_machine_probes",
]
