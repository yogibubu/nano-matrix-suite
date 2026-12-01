"""Keymaker system interview invoked by :command:`matrix-build`.

This command records a reviewable capability profile.  It deliberately stops
after configuring the runtime and never creates or starts a scientific project.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import shlex
import sys

from matrix_core.atomic_io import atomic_write_text
from matrix_core.environment import (
    ExternalProgram,
    MachineLimits,
    MatrixEnvironment,
    RemoteMachine,
    default_environment,
    environment_exports,
    load_environment,
    write_environment,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Configure the MATRIX runtime with Keymaker")
    parser.add_argument("--matrix-home", type=Path)
    parser.add_argument("--projects-dir", type=Path)
    parser.add_argument("--config-dir", type=Path, default=_default_config_dir())
    parser.add_argument("--non-interactive", action="store_true")
    parser.add_argument("--terminal", action="store_true", help="Use the terminal interview")
    return parser


def run(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile_path = args.config_dir / "environment.json"
    if profile_path.is_file():
        profile = load_environment(profile_path)
        replacements: dict[str, str] = {}
        if args.matrix_home is not None:
            replacements["matrix_root"] = str(args.matrix_home.expanduser().resolve())
        if args.projects_dir is not None:
            replacements["projects_root"] = str(args.projects_dir.expanduser().resolve())
        if replacements:
            profile = replace(profile, **replacements)
    else:
        matrix_home = args.matrix_home or Path(os.environ.get("MATRIX_HOME", Path.cwd()))
        profile = default_environment(matrix_root=matrix_home, projects_root=args.projects_dir)
    interactive = not args.non_interactive
    if interactive and not args.terminal:
        try:
            from .setup_window import run_setup_wizard

            configured = run_setup_wizard(profile)
        except (ImportError, ModuleNotFoundError) as exc:
            print(f"Keymaker: graphical setup unavailable ({exc}); using the terminal interview.")
            configured = _interview(profile) if sys.stdin.isatty() else None
        if configured is None:
            print("Keymaker: system setup cancelled; the previous environment was not changed.")
            return 1
        profile = configured
    elif interactive and sys.stdin.isatty():
        profile = _interview(profile)
    else:
        print("Keymaker — MATRIX system setup (non-interactive discovery)")
        for line in _capability_lines(profile):
            print(line)
    profile_path = write_environment(profile, profile_path)
    shell_path = _write_shell_environment(profile, profile_path, args.config_dir / "environment.sh")
    print(f"Keymaker: environment recorded in {profile_path}")
    print(f"Keymaker: shell environment written to {shell_path}")
    print("Keymaker: system setup complete; no scientific project was started.")
    return 0


def _default_config_dir() -> Path:
    configured = os.environ.get("MATRIX_CONFIG_DIR")
    return Path(configured).expanduser() if configured else Path.home() / ".config" / "matrix"


def _capability_lines(profile: MatrixEnvironment) -> list[str]:
    lines = [
        f"MATRIX: {profile.matrix_root}",
        f"Projects: {profile.projects_root}",
        "Quantum-chemistry codes:",
    ]
    lines.extend(_program_line(item) for item in profile.programs if item.category == "qm")
    lines.append("Graphics and viewers:")
    lines.extend(_program_line(item) for item in profile.programs if item.category == "viewer")
    local = profile.local_limits
    lines.append("Machines and limits:")
    lines.append(
        f"  [available] local: processors={local.processors}; memory={local.memory_gb} GB; "
        f"GPUs={local.gpu_count}; Neural Engines={local.neural_engine_count}; "
        f"concurrent jobs={local.max_concurrent_jobs}"
    )
    lines.extend(
        f"  [{'available' if item.enabled else 'disabled'}] {item.name}: {item.host}; "
        f"processors={item.limits.processors}; memory={item.limits.memory_gb} GB; "
        f"GPUs={item.limits.gpu_count}; Neural Engines={item.limits.neural_engine_count}; "
        f"concurrent jobs={item.limits.max_concurrent_jobs}; "
        f"checkout={item.remote_root}; QM jobs={item.qm_root}; "
        f"runtime={item.runtime_venv}; "
        f"platform={item.expected_operating_system or 'unpinned'}/"
        f"{item.expected_architecture or 'unpinned'}/"
        f"{item.expected_python_abi or 'unpinned'}; "
        f"codes={', '.join(item.engines) or 'not specified'}"
        for item in profile.remote_machines
    )
    return lines


def _program_line(program: ExternalProgram) -> str:
    status = "available" if program.available else "missing"
    location = program.executable or "not found"
    return f"  [{status}] {program.label}: {location}"


def _interview(profile: MatrixEnvironment) -> MatrixEnvironment:
    print("Keymaker — MATRIX system setup")
    print("I configure the environment and its limits; I do not start a scientific project.")
    for line in _capability_lines(profile):
        print(line)
    matrix_root = _ask("Directory containing MATRIX", profile.matrix_root)
    projects_root = _ask("Default directory for MATRIX projects", profile.projects_root)
    programs = tuple(
        program
        if program.key in {"pyscf", "pyfock"}
        else _ask_program(program)
        for program in profile.programs
    )
    local_limits = _ask_limits("local machine", profile.local_limits)
    remotes = list(profile.remote_machines)
    while _yes(_ask("Add a remote machine? [y/N]", "n")):
        remotes.append(_ask_remote_machine())
    return replace(
        profile,
        matrix_root=str(Path(matrix_root).expanduser().resolve()),
        projects_root=str(Path(projects_root).expanduser().resolve()),
        programs=programs,
        local_limits=local_limits,
        remote_machines=tuple(remotes),
    )


def _ask_program(program: ExternalProgram) -> ExternalProgram:
    current = program.executable or ""
    answer = _ask(f"{program.label} executable (blank if unavailable)", current)
    enabled = bool(answer.strip())
    return replace(program, executable=answer.strip(), enabled=enabled)


def _ask_limits(label: str, current: MachineLimits) -> MachineLimits:
    print(f"Keymaker: limits for {label}")
    return MachineLimits(
        processors=_ask_int("  maximum processors", current.processors, minimum=1),
        memory_gb=_ask_float("  maximum memory in GB", current.memory_gb, minimum=0.1),
        gpu_count=_ask_int("  available GPUs", current.gpu_count, minimum=0),
        neural_engine_count=_ask_int(
            "  available Neural Engines", current.neural_engine_count, minimum=0
        ),
        max_concurrent_jobs=_ask_int(
            "  maximum concurrent jobs", current.max_concurrent_jobs, minimum=1
        ),
    )


def _ask_remote_machine() -> RemoteMachine:
    name = _ask("  machine name", "cluster")
    host = _ask("  SSH host (for example user@cluster)", name)
    root = _ask("  remote MATRIX checkout", "~/MATRIX")
    qm_root = _ask("  remote QM job-service directory", "~/MATRIX")
    runtime_venv = _ask("  remote MATRIX virtualenv", "~/.venvs/matrix")
    runtime_config_dir = _ask("  remote MATRIX configuration directory", "~/.config/matrix")
    operating_system = _ask("  expected operating system (linux/macos, blank if unpinned)", "")
    architecture = _ask("  expected architecture (x86_64/arm64, blank if unpinned)", "")
    python_abi = _ask("  expected Python ABI (for example cpython-312, blank if unpinned)", "")
    limits = _ask_limits(name, MachineLimits())
    engines = tuple(
        item.strip().casefold()
        for item in _ask("  available QM codes (comma-separated)", "").split(",")
        if item.strip()
    )
    requires_vpn = _yes(_ask("  VPN required? [y/N]", "n"))
    notes = _ask("  notes or walltime/queue constraints", "")
    return RemoteMachine(
        name=name,
        host=host,
        remote_root=root,
        qm_root=qm_root,
        runtime_venv=runtime_venv,
        runtime_config_dir=runtime_config_dir,
        expected_operating_system=operating_system,
        expected_architecture=architecture,
        expected_python_abi=python_abi,
        limits=limits,
        engines=engines,
        requires_vpn=requires_vpn,
        notes=notes,
    )


def _ask(prompt: str, default: str | int | float) -> str:
    answer = input(f"{prompt} [{default}]: ").strip()
    return answer or str(default)


def _ask_int(prompt: str, default: int, *, minimum: int) -> int:
    while True:
        try:
            value = int(_ask(prompt, default))
            if value >= minimum:
                return value
        except ValueError:
            pass
        print(f"Keymaker: enter an integer of at least {minimum}.")


def _ask_float(prompt: str, default: float, *, minimum: float) -> float:
    while True:
        try:
            value = float(_ask(prompt, default))
            if value >= minimum:
                return value
        except ValueError:
            pass
        print(f"Keymaker: enter a number of at least {minimum}.")


def _yes(value: str) -> bool:
    return value.strip().casefold() in {"y", "yes", "s", "si", "sì"}


def _write_shell_environment(
    profile: MatrixEnvironment, profile_path: Path, shell_path: Path
) -> Path:
    exports = environment_exports(profile, config_path=profile_path)
    lines = ["# Generated by Keymaker from a reviewable MATRIX capability profile."]
    lines.extend(f"export {key}={shlex.quote(value)}" for key, value in sorted(exports.items()))
    atomic_write_text(shell_path, "\n".join(lines) + "\n")
    return shell_path


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
