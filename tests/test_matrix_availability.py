from __future__ import annotations

from matrix_core.availability import discover_execution_combinations
from matrix_core.environment import (
    ExternalProgram,
    MachineLimits,
    MatrixEnvironment,
    ProgramLauncher,
    RemoteMachine,
)


def test_availability_inventory_filters_and_joins_program_machine_resources(tmp_path):
    xtb = tmp_path / "xtb"
    xtb.write_text("#!/bin/sh\n", encoding="utf-8")
    xtb.chmod(0o755)
    local_limits = MachineLimits(processors=8, memory_gb=32.0)
    remote_limits = MachineLimits(processors=64, memory_gb=256.0, max_concurrent_jobs=8)
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(
            ExternalProgram("xtb", "xTB", "qm", str(xtb), True),
            ExternalProgram("orca", "ORCA", "qm", str(tmp_path / "missing"), True),
            ExternalProgram("g16", "Gaussian 16", "qm", str(xtb), False),
        ),
        local_limits=local_limits,
        remote_machines=(
            RemoteMachine("cluster", "user@cluster", engines=("orca", "g16"), limits=remote_limits),
            RemoteMachine("disabled", "disabled", engines=("mrcc",), enabled=False),
        ),
    )

    inventory = discover_execution_combinations(environment)

    assert inventory.backends == (
        "xtb",
        "g16",
        "orca",
        "gaussian",
        "zaff",
        "matrix_gfn2",
        "pyscf",
        "pyfock",
    )
    assert tuple(item.machine for item in inventory.combinations_for("xtb")) == ("local",)
    assert inventory.combinations_for("orca")[0].limits == remote_limits
    assert inventory.remote_machines_for("gaussian") == ("cluster",)
    assert not inventory.combinations_for("mrcc")
    assert all(item.executable for item in inventory.combinations_for("xtb"))


def test_gui_exposes_only_available_backend_combinations(tmp_path):
    from matrix_gui.capabilities import runtime_capabilities_from_environment

    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(ExternalProgram("orca", "ORCA", "qm", "", False),),
        local_limits=MachineLimits(processors=2, memory_gb=8.0),
    )

    capabilities = runtime_capabilities_from_environment(environment)

    assert tuple(item.key for item in capabilities.backends) == (
        "zaff",
        "matrix_gfn2",
        "pyscf",
        "pyfock",
    )
    assert capabilities.backend("orca") is None


def test_remote_structured_launcher_survives_availability_serialization(tmp_path):
    launcher = ProgramLauncher(
        executable="/cluster/envs/nwchem/bin/nwchem",
        runner="/cluster/bin/micromamba",
        arguments=("run", "-n", "nwchem", "mpirun", "-np", "{processes}", "nwchem"),
        clean_environment=True,
        environment={"OMP_NUM_THREADS": "{threads}"},
    )
    environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(),
        local_limits=MachineLimits(processors=2, memory_gb=8.0),
        remote_machines=(
            RemoteMachine(
                "cluster",
                "user@cluster",
                engines=("nwchem",),
                engine_launchers={"nwchem": launcher},
            ),
        ),
    )

    restored = MatrixEnvironment.from_dict(environment.to_dict())
    combination = next(
        item
        for item in discover_execution_combinations(restored).combinations_for("nwchem")
        if item.machine == "cluster"
    )

    assert combination.executable == launcher.executable
    assert combination.launcher == launcher
    assert combination.to_dict()["launcher"]["arguments"] == launcher.arguments


def test_g16_public_backend_uses_qualified_fallback_without_shadowing_native(tmp_path):
    launcher = tmp_path / "matrix-gdv"
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    launcher.chmod(0o755)
    limits = MachineLimits(processors=8, memory_gb=32.0)
    fallback_environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(ExternalProgram("gdv", "G16.C02", "qm", str(launcher), True),),
        local_limits=limits,
    )

    fallback = discover_execution_combinations(fallback_environment).combinations_for("g16")

    assert len(fallback) == 1
    assert fallback[0].provider == "gdv"
    assert fallback[0].executable == str(launcher)

    native = tmp_path / "g16"
    native.write_text("#!/bin/sh\n", encoding="utf-8")
    native.chmod(0o755)
    native_environment = MatrixEnvironment(
        matrix_root=str(tmp_path),
        projects_root=str(tmp_path / "projects"),
        programs=(
            ExternalProgram("gdv", "G16.C02", "qm", str(launcher), True),
            ExternalProgram("g16", "Gaussian 16", "qm", str(native), True),
        ),
        local_limits=limits,
    )

    preferred = discover_execution_combinations(native_environment).combinations_for("g16")

    assert len(preferred) == 1
    assert preferred[0].provider == "g16"
    assert preferred[0].executable == str(native)
