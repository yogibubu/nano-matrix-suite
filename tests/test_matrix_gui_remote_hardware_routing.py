from __future__ import annotations

from matrix_gui.simulation_scheduler import MachineProbe, choose_execution_target


def test_remote_target_requires_advertised_hardware_capability() -> None:
    remote = MachineProbe(
        "accelerator-node",
        "accelerator.example",
        True,
        processors=32,
        memory_gb=512,
        active_jobs=0,
        max_concurrent_jobs=4,
        capabilities=("GPU_DYNAMICS_ACCELERATION",),
    )
    target = choose_execution_target(
        {"upper_seconds": 10},
        execution_mode="background",
        local_processors=4,
        local_memory_gb=16,
        local_capabilities=(),
        required_capabilities=("GPU_DYNAMICS_ACCELERATION",),
        remotes=(remote,),
    )
    assert target.kind == "remote"


def test_remote_target_falls_back_when_capability_is_missing() -> None:
    remote = MachineProbe(
        "compute-node",
        "compute.example",
        True,
        32,
        512,
        0,
        4,
        "reachable",
        (),
    )
    target = choose_execution_target(
        {"upper_seconds": 10},
        execution_mode="background",
        local_processors=4,
        local_memory_gb=16,
        local_capabilities=(),
        required_capabilities=("NEURAL_ENGINE_DYNAMICS_ACCELERATION",),
        remotes=(remote,),
    )
    assert target.kind == "unavailable"
    assert target.dispatch == "none"
    assert "no eligible execution target" in target.reason
