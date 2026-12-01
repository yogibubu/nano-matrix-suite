from __future__ import annotations

import json

from matrix_core import (
    EXECUTION_ROUTING_SCHEMA,
    ExecutionRoutingPolicy,
    classify_workload,
    execution_routing_schema_path,
    route_host,
)


def _target(
    name: str,
    kind: str,
    *,
    cpu: int,
    memory: float,
    host: str = "",
    capabilities: tuple[str, ...] = (),
    programs: tuple[str, ...] = (),
    operating_system: str = "linux",
    architecture: str = "x86_64",
) -> dict[str, object]:
    return {
        "name": name,
        "kind": kind,
        "host": host,
        "reachable": True,
        "qualified": True,
        "max_jobs": 4,
        "cpu_cores": cpu,
        "memory_gb": memory,
        "gpu_count": 0,
        "neural_engine_count": 0,
        "packages": [],
        "capabilities": list(capabilities),
        "programs": list(programs),
        "native_backends": [],
        "operating_system": operating_system,
        "architecture": architecture,
    }


def test_heavy_auto_workload_prefers_any_qualified_remote_node():
    targets = (
        _target("laptop", "local", cpu=8, memory=32.0),
        _target(
            "compute-linux",
            "remote",
            host="compute.example",
            cpu=64,
            memory=256.0,
        ),
    )

    decision = route_host(
        targets,
        request={
            "cpu_cores": 4,
            "memory_gb": 8.0,
            "estimated_walltime_seconds": 900.0,
            "execution_preference": "auto",
        },
    )

    assert decision.schema == EXECUTION_ROUTING_SCHEMA
    assert decision.workload_class == "heavy"
    assert decision.target_name == "compute-linux"
    assert "remote target" in decision.reason


def test_heavy_placement_precedes_an_automatic_local_name_preference():
    targets = (
        _target("workstation", "local", cpu=8, memory=32.0),
        _target("compute", "remote", host="compute", cpu=64, memory=256.0),
    )

    decision = route_host(
        targets,
        request={
            "cpu_cores": 1,
            "memory_gb": 1.0,
            "estimated_walltime_seconds": 900.0,
            "preferred_targets": ("workstation",),
        },
    )

    assert decision.target_name == "compute"


def test_routing_decision_matches_bundled_schema():
    decision = route_host(
        (_target("local", "local", cpu=8, memory=32.0),),
        request={"cpu_cores": 1, "memory_gb": 1.0},
    )
    schema = json.loads(execution_routing_schema_path().read_text(encoding="utf-8"))

    assert schema["$id"] == EXECUTION_ROUTING_SCHEMA
    try:
        import jsonschema
    except ModuleNotFoundError:
        jsonschema = None
    if jsonschema is not None:
        jsonschema.validate(decision.to_dict(), schema)


def test_standard_and_interactive_workloads_stay_local_when_eligible():
    targets = (
        _target("workstation", "local", cpu=16, memory=64.0),
        _target("cluster", "remote", host="cluster", cpu=128, memory=512.0),
    )

    standard = route_host(
        targets,
        request={
            "cpu_cores": 1,
            "memory_gb": 1.0,
            "estimated_walltime_seconds": 10.0,
        },
    )
    interactive = route_host(
        targets,
        request={
            "cpu_cores": 1,
            "memory_gb": 1.0,
            "execution_mode": "interactive",
        },
    )

    assert standard.target_name == "workstation"
    assert standard.workload_class == "standard"
    assert interactive.target_name == "workstation"
    assert interactive.workload_class == "interactive"


def test_capability_and_platform_requirements_override_placement_preference():
    targets = (
        _target(
            "macos-arm",
            "local",
            cpu=12,
            memory=64.0,
            operating_system="macos",
            architecture="arm64",
        ),
        _target(
            "linux-qm",
            "remote",
            host="linux-qm",
            cpu=32,
            memory=128.0,
            capabilities=("QM_PROVIDER_ET",),
            programs=("et",),
        ),
    )

    decision = route_host(
        targets,
        request={
            "cpu_cores": 2,
            "memory_gb": 4.0,
            "required_capabilities": ("QM_PROVIDER_ET",),
            "required_programs": ("et",),
            "required_systems": ("linux",),
            "required_architectures": ("amd64",),
        },
    )

    assert decision.target_name == "linux-qm"
    assert "macos-arm" in decision.rejected_targets


def test_no_scientific_requirement_is_silently_dropped_for_fallback():
    targets = (_target("local", "local", cpu=8, memory=32.0),)

    decision = route_host(
        targets,
        request={
            "cpu_cores": 1,
            "memory_gb": 1.0,
            "required_programs": ("missing-qm",),
        },
    )

    assert decision.target is None
    assert "missing programs" in decision.rejected_targets["local"][0]


def test_qm_backend_request_keeps_all_qualified_remote_candidates():
    targets = (
        _target(
            "ORACLE",
            "remote",
            host="oracle.example.invalid",
            cpu=128,
            memory=1007.0,
            programs=("pyscf", "xtb", "mrcc"),
        ),
        _target(
            "MAC-STUDIO",
            "remote",
            host="mac-studio.example.invalid",
            cpu=32,
            memory=512.0,
            programs=("pyscf", "xtb"),
            operating_system="macos",
            architecture="arm64",
        ),
    )

    decision = route_host(
        targets,
        request={
            "cpu_cores": 1,
            "memory_gb": 1.0,
            "required_programs": ("pyscf",),
            "execution_preference": "remote",
        },
    )

    assert decision.target_name in {"ORACLE", "MAC-STUDIO"}
    assert decision.rejected_targets == {}


def test_explicit_execution_target_is_mandatory_not_advisory():
    targets = (
        _target(
            "ORACLE",
            "remote",
            host="oracle.example.invalid",
            cpu=128,
            memory=1007.0,
            programs=("gdv",),
        ),
        _target(
            "MAC-STUDIO",
            "remote",
            host="mac-studio.example.invalid",
            cpu=32,
            memory=512.0,
            programs=("gdv",),
            operating_system="macos",
            architecture="arm64",
        ),
    )

    decision = route_host(
        targets,
        request={
            "cpu_cores": 2,
            "memory_gb": 8.0,
            "required_programs": ("gdv",),
            "execution_preference": "remote",
            "preferred_targets": ("ORACLE",),
            "required_target": "MAC-STUDIO",
        },
    )

    assert decision.target_name == "MAC-STUDIO"
    assert "ORACLE" in decision.rejected_targets
    assert (
        "request requires execution target MAC-STUDIO"
        in decision.rejected_targets["ORACLE"]
    )


def test_qm_backend_request_uses_the_other_qualified_node_when_one_is_busy():
    targets = (
        _target(
            "ORACLE",
            "remote",
            host="oracle.example.invalid",
            cpu=128,
            memory=1007.0,
            programs=("pyscf", "xtb"),
        ),
        _target(
            "MAC-STUDIO",
            "remote",
            host="mac-studio.example.invalid",
            cpu=32,
            memory=512.0,
            programs=("pyscf", "xtb"),
            operating_system="macos",
            architecture="arm64",
        ),
    )
    allocations = (
        {
            "target": "MAC-STUDIO",
            "status": "running",
            "cpu_cores": 31,
            "memory_gb": 500.0,
        },
    )

    decision = route_host(
        targets,
        request={
            "cpu_cores": 4,
            "memory_gb": 16.0,
            "required_programs": ("xtb",),
            "execution_preference": "remote",
        },
        allocations=allocations,
    )

    assert decision.target_name == "ORACLE"
    assert "MAC-STUDIO" in decision.rejected_targets


def test_capacity_accounting_and_thresholds_are_general_policy():
    targets = (
        _target("local", "local", cpu=8, memory=32.0),
        _target("remote-a", "remote", host="remote-a", cpu=8, memory=32.0),
        _target("remote-b", "remote", host="remote-b", cpu=16, memory=64.0),
    )
    allocations = (
        {
            "target": "remote-a",
            "status": "running",
            "cpu_cores": 7,
            "memory_gb": 30.0,
        },
    )
    policy = ExecutionRoutingPolicy(heavy_walltime_seconds=60.0)
    request = {
        "cpu_cores": 4,
        "memory_gb": 8.0,
        "estimated_walltime_seconds": 61.0,
    }

    assert classify_workload(request, targets, policy=policy) == "heavy"
    decision = route_host(
        targets,
        request=request,
        allocations=allocations,
        policy=policy,
    )

    assert decision.target_name == "remote-b"
    assert "remote-a" in decision.rejected_targets
