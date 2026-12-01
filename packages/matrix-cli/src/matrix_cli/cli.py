"""Installed MATRIX suite command aggregator."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
import os
import subprocess  # noqa: F401 - legacy monkeypatch surface
import sys
from pathlib import Path

from .bootstrap import add_repo_packages_to_path, find_repo_root
from .commands import UNHANDLED, command_dispatchers
from .parser import build_parser


def _normalize_lock_legacy_aliases(command_args: list[str]) -> list[str]:
    """Accept retired LOCK spellings without advertising them in public help."""
    if not command_args or command_args[0] != "lock":
        return command_args
    aliases = {
        "sonic-scan": "esalc-scan",
        "wmsrot-input": "rotor-input",
        "wmsrot-run": "rotor-spectrum",
        "--sonic-coordinate": "--esalc-coordinate",
    }
    return [aliases.get(token, token) for token in command_args]


def main(
    argv: list[str] | None = None,
    *,
    repo_root: Path | None = None,
    prog: str = "matrix",
) -> int:
    command_args = list(sys.argv[1:] if argv is None else argv)
    command_args = _normalize_lock_legacy_aliases(command_args)
    if command_args and command_args[0] == "oracle":
        from matrix_oracle.cli import matrix_main as oracle_matrix_main

        return oracle_matrix_main(command_args[1:])
    if command_args and command_args[0] == "apoc":
        from matrix_apoc.cli import matrix_main as apoc_matrix_main

        return apoc_matrix_main(command_args[1:])
    if command_args and command_args[0] == "switch":
        from matrix_switch.cli import main as switch_main

        return switch_main(command_args[1:])
    if command_args and command_args[0] == "architect":
        from matrix_architect.cli import main as architect_main

        return architect_main(command_args[1:])
    root = find_repo_root() if repo_root is None else Path(repo_root)
    add_repo_packages_to_path(root)
    if command_args and command_args[0] == "maintenance":
        maintenance_parser = argparse.ArgumentParser(
            prog=f"{prog} maintenance", description="Run safe MATRIX maintenance checks"
        )
        maintenance_parser.add_argument("--output", type=Path, help="Runtime manifest/report path")
        maintenance_parser.add_argument(
            "--skip-nodes", action="store_true", help="Skip SSH reachability preflight"
        )
        maintenance_args = maintenance_parser.parse_args(command_args[1:])
        from .maintenance import run_maintenance

        return run_maintenance(
            root, output=maintenance_args.output, check_nodes=not maintenance_args.skip_nodes
        )
    parser = build_parser(repo_root=root, prog=prog)
    args = parser.parse_args(command_args)
    if (
        args.command == "link"
        and args.link_command in {"optimize", "optimize-chain"}
        and args.background
    ):
        child_argv = list(sys.argv[1:] if argv is None else argv)
        child_argv.remove("--background")
        run_dir = Path(args.run_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "matrix_background.log"
        status_path = run_dir / "matrix_background.json"
        env = os.environ.copy()
        package_paths = [str(path) for path in sorted((root / "packages").glob("*/src"))]
        env["PYTHONPATH"] = os.pathsep.join(
            package_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        command = [
            sys.executable,
            "-c",
            "from matrix_cli.cli import matrix_main; raise SystemExit(matrix_main())",
            *child_argv,
        ]
        with log_path.open("ab") as stream:
            from .process import spawn_background

            process = spawn_background(command, cwd=Path.cwd(), env=env, stdout=stream)
        status_path.write_text(
            json.dumps(
                {
                    "schema": "matrix.background_job.v1",
                    "pid": process.pid,
                    "command": command,
                    "log": str(log_path),
                    "run_dir": str(run_dir),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"background_pid: {process.pid}")
        print(f"background_log: {log_path}")
        print(f"background_status: {status_path}")
        return 0
    for dispatch in command_dispatchers(args.command):
        result = dispatch(args, parser, root)
        if result is not UNHANDLED:
            return result
    parser.print_help()
    return 0


def matrix_main(argv: list[str] | None = None) -> int:
    """Console-script alias for the MATRIX framework CLI."""
    return main(argv, prog="matrix")


def link_main(argv: list[str] | None = None) -> int:
    """Console-script entry point for LINK workflows."""
    command_args = sys.argv[1:] if argv is None else argv
    return main(["link", *command_args], prog="matrix")


def smith_main(argv: list[str] | None = None) -> int:
    """Console-script alias for SMITH, the SONIC coordinate tool."""
    command_args = sys.argv[1:] if argv is None else argv
    return main(["smith", *command_args], prog="SMITH")


def __getattr__(name: str):
    """Preserve private helper access during the internal module transition."""
    if name.startswith("_"):
        helpers = import_module("matrix_cli.command_helpers")
        try:
            value = getattr(helpers, name)
        except AttributeError:
            pass
        else:
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "build_parser",
    "link_main",
    "main",
    "matrix_main",
    "smith_main",
]
