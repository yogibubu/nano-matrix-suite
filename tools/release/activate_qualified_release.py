#!/usr/bin/env python3
"""Atomically activate one registry-qualified release on every MATRIX host."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from matrix_core import DEFAULT_CONFIG_PATH

try:
    from .remote_execution import run_ssh
except ImportError:
    from remote_execution import run_ssh

try:
    from .release_registry import require_qualified
except ImportError:
    from release_registry import require_qualified


def _git(root: Path, *arguments: str) -> str:
    return subprocess.check_output(("git", *arguments), cwd=root, text=True).strip()


def _remote(host: str, script: str) -> str:
    result = run_ssh(host, script)
    return result.stdout.strip()


def _prepare_host(machine: dict[str, object], tag: str, commit: str) -> dict[str, str]:
    expand = "import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))"
    source = str(machine["remote_root"])
    host = str(machine["host"])
    script = "\n".join(
        (
            "set -eu",
            f"source=$(python3 -c {shlex.quote(expand)} {shlex.quote(source)})",
            f'target="$HOME/nano-MATRIX-releases/{tag}"',
            'mkdir -p "$HOME/nano-MATRIX-releases"',
            'if test ! -e "$target"; then git -C "$source" worktree add --detach "$target" '
            + shlex.quote(tag)
            + "; fi",
            'test "$(git -C "$target" rev-parse HEAD)" = ' + shlex.quote(commit),
            'test -z "$(git -C "$target" status --porcelain)"',
            'git -C "$target" verify-tag ' + shlex.quote(tag),
            'python3 - "$target" "$HOME/nano-MATRIX-current" <<\'PY\'',
            "import json,os,pathlib,sys",
            "target,link=map(pathlib.Path,sys.argv[1:])",
            "previous=os.readlink(link) if link.is_symlink() else ''",
            "if link.exists() and not link.is_symlink(): raise SystemExit(f'refusing non-symlink {link}')",
            "print(json.dumps({'target':str(target),'previous':previous},sort_keys=True))",
            "PY",
        )
    )
    return json.loads(_remote(host, script).splitlines()[-1])


def _switch_host(
    machine: dict[str, object], *, target: str, expected_previous: str
) -> dict[str, str]:
    host = str(machine["host"])
    script = "\n".join(
        (
            "set -eu",
            'python3 - "$HOME/nano-MATRIX-current" '
            + shlex.quote(target)
            + " "
            + shlex.quote(expected_previous)
            + " <<'PY'",
            "import json,os,pathlib,sys",
            "link=pathlib.Path(sys.argv[1]); target=pathlib.Path(sys.argv[2]); expected=sys.argv[3]",
            "current=os.readlink(link) if link.is_symlink() else ''",
            "if link.exists() and not link.is_symlink(): raise SystemExit(f'refusing non-symlink {link}')",
            "if current != expected: raise SystemExit(f'active release changed during prepare: {current!r}')",
            "temp=link.with_name(f'.{link.name}.{os.getpid()}')",
            "os.symlink(target,temp); os.replace(temp,link)",
            "print(json.dumps({'current':str(target),'previous':current},sort_keys=True))",
            "PY",
        )
    )
    return json.loads(_remote(host, script).splitlines()[-1])


def _rollback_host(
    machine: dict[str, object], *, activated: str, previous: str
) -> dict[str, str]:
    host = str(machine["host"])
    script = "\n".join(
        (
            "set -eu",
            'python3 - "$HOME/nano-MATRIX-current" '
            + shlex.quote(activated)
            + " "
            + shlex.quote(previous)
            + " <<'PY'",
            "import json,os,pathlib,sys",
            "link=pathlib.Path(sys.argv[1]); activated=sys.argv[2]; previous=sys.argv[3]",
            "current=os.readlink(link) if link.is_symlink() else ''",
            "if current != activated: raise SystemExit(f'refusing rollback of unexpected target: {current!r}')",
            "if previous:",
            "    temp=link.with_name(f'.{link.name}.{os.getpid()}')",
            "    os.symlink(previous,temp); os.replace(temp,link)",
            "else:",
            "    link.unlink()",
            "print(json.dumps({'current':previous,'rolled_back_from':activated},sort_keys=True))",
            "PY",
        )
    )
    return json.loads(_remote(host, script).splitlines()[-1])


def _post_activation_script(machine: dict[str, object], *, tag: str, commit: str) -> str:
    expand = "import os,sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))"
    runtime_venv = str(machine["runtime_venv"])
    modules = (
        "matrix_apoc",
        "matrix_core",
        "matrix_epoc",
        "matrix_link",
        "matrix_oracle",
        "matrix_smith",
        "matrix_switch",
    )
    probe = "\n".join(
        (
            "import importlib,json,pathlib,sys",
            "root=pathlib.Path(sys.argv[1]).resolve()",
            f"names={modules!r}",
            "origins={}",
            "for name in names:",
            "    module=importlib.import_module(name)",
            "    origin=pathlib.Path(module.__file__).resolve()",
            "    if not origin.is_relative_to(root): raise SystemExit(f'{name} escaped active release: {origin}')",
            "    origins[name]=str(origin)",
            "print(json.dumps(origins,sort_keys=True))",
        )
    )
    return "\n".join(
        (
            "set -eu",
            'current=$(python3 -c '
            + shlex.quote(expand)
            + ' "$HOME/nano-MATRIX-current")',
            f"venv=$(python3 -c {shlex.quote(expand)} {shlex.quote(runtime_venv)})",
            f'base="$HOME/matrix-release-activations/{tag}"',
            'mkdir -p "$base"',
            'test "$(git -C "$current" rev-parse HEAD)" = ' + shlex.quote(commit),
            'test -z "$(git -C "$current" status --porcelain)"',
            'sources=$(find "$current/packages" -mindepth 2 -maxdepth 2 -type d -name src -print | sort | paste -sd: -)',
            'test -n "$sources"',
            'run=$(mktemp -d "$base/post-activation-smoke.XXXXXX")',
            'PYTHONPATH="$sources" "$venv/bin/python" -c '
            + shlex.quote(probe)
            + ' "$current" >"$run/import-origins.json"',
            'PYTHONPATH="$sources" MATRIX_SMOKE_INSTALLED_RUNTIME=1 "$venv/bin/python" '
            '"$current/tools/benchmarks/run_golden_matrix_workflow.py" --output "$run" >"$run/workflow.log"',
            'python3 - "$current" "$run" "$run/import-origins.json" "$run/matrix-golden-workflow.json" <<\'PY\'',
            "import json,sys",
            "current,run,origins_path,workflow_path=sys.argv[1:]",
            "origins=json.load(open(origins_path)); workflow=json.load(open(workflow_path))",
            "if workflow.get('passed') is not True: raise SystemExit('post-activation workflow failed')",
            "print(json.dumps({'current':current,'run':run,'imports':origins,'workflow_passed':True},sort_keys=True))",
            "PY",
        )
    )


def _verify_host(
    machine: dict[str, object], *, tag: str, commit: str
) -> dict[str, object]:
    result = _remote(
        str(machine["host"]),
        _post_activation_script(machine, tag=tag, commit=commit),
    )
    return json.loads(result.splitlines()[-1])


def _update_environment(path: Path) -> Path:
    payload = json.loads(path.read_text(encoding="utf-8"))
    for machine in payload["remote_machines"]:
        if machine.get("enabled", True):
            machine["remote_root"] = "~/nano-MATRIX-current"
            machine["qm_root"] = "~/nano-MATRIX-current"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
    return path


def activate_hosts(
    machines: list[dict[str, object]],
    *,
    tag: str,
    commit: str,
    environment_path: Path,
) -> dict[str, dict[str, object]]:
    """Prepare every host, then switch all or roll back every completed switch."""

    prepared = {
        str(machine["name"]): _prepare_host(machine, tag, commit)
        for machine in machines
    }
    switched: list[tuple[dict[str, object], dict[str, str]]] = []
    hosts: dict[str, dict[str, object]] = {}
    try:
        for machine in machines:
            name = str(machine["name"])
            preparation = prepared[name]
            result = _switch_host(
                machine,
                target=preparation["target"],
                expected_previous=preparation["previous"],
            )
            switched.append((machine, result))
            hosts[name] = result
        for machine in machines:
            name = str(machine["name"])
            hosts[name]["verification"] = _verify_host(
                machine,
                tag=tag,
                commit=commit,
            )
        _update_environment(environment_path)
    except Exception as exc:
        rollback_errors = []
        for machine, result in reversed(switched):
            try:
                _rollback_host(
                    machine,
                    activated=result["current"],
                    previous=result["previous"],
                )
            except Exception as rollback_exc:
                rollback_errors.append(f"{machine['name']}: {rollback_exc}")
        detail = "; ".join(rollback_errors) or "all completed switches rolled back"
        raise RuntimeError(f"multi-host activation failed; {detail}") from exc
    return hosts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--environment", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path.home() / ".config/matrix/release-index.json",
    )
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9._-]+", arguments.tag) is None:
        raise ValueError(f"unsafe release tag: {arguments.tag!r}")
    root = Path(__file__).resolve().parents[2]
    record = require_qualified(arguments.registry.expanduser(), arguments.tag)
    if _git(root, "rev-parse", f"{arguments.tag}^{{}}") != record["commit"]:
        raise RuntimeError("qualified release commit does not match the local signed tag")
    if _git(root, "rev-parse", arguments.tag) != record["tag_object"]:
        raise RuntimeError("qualified release tag object does not match the local registry")
    environment_path = arguments.environment.expanduser().resolve()
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    if arguments.dry_run:
        print(json.dumps({"status": "DRY_RUN", "tag": arguments.tag}, indent=2))
        return 0
    machines = [
        machine
        for machine in environment["remote_machines"]
        if machine.get("enabled", True)
    ]
    hosts = activate_hosts(
        machines,
        tag=arguments.tag,
        commit=record["commit"],
        environment_path=environment_path,
    )
    print(
        json.dumps(
            {"schema": "matrix.release-activation.v1", "status": "PASS", "hosts": hosts},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
