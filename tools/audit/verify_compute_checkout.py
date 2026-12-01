#!/usr/bin/env python3
"""Qualify a commit and optional hashed patch on an explicitly identified compute host.

Invoke over SSH with the host's MATRIX Python. One per-user host lock covers
snapshot creation, private native builds and every child process. No push,
production checkout update or electronic acquisition is performed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


NATIVE_PACKAGES = ("matrix-chem", "matrix-gfn2", "matrix-link", "matrix-mifune", "matrix-rovib", "matrix-zaff")


def verify_host(hostname, system, machine, expected_model=None):
    expected = (hostname, system, machine, expected_model)
    if system == "Darwin" and not expected_model:
        raise RuntimeError("an explicit hardware model is required for a macOS compute host")
    model = (subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.model"], text=True).strip()
             if platform.system() == "Darwin" else None)
    actual = (socket.gethostname(), platform.system(), platform.machine(), model)
    if actual != expected:
        raise RuntimeError(f"compute host mismatch: expected {expected!r}, got {actual!r}")
    return dict(hostname=actual[0], system=actual[1], machine=actual[2], model=model)


@contextmanager
def host_lock(path):
    """Never unlink the lock inode; children inherit it until their work exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another MATRIX checkout verification is running on this host") from None
        yield stream.fileno()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def apply_overlay(root, overlay, manifest):
    records = json.loads(manifest.read_text())
    names = set()
    for row in records:
        name = row["path"]
        relative = PurePosixPath(name)
        if (not name or relative.is_absolute() or ".." in relative.parts
                or ".git" in relative.parts or name in names):
            raise ValueError(f"unsafe or duplicate overlay path: {name!r}")
        names.add(name)
        source, target = overlay / name, root / name
        if (not source.resolve().is_relative_to(overlay.resolve())
                or not target.resolve().is_relative_to(root.resolve())):
            raise ValueError(f"overlay path escapes its root: {name}")
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"overlay fingerprint mismatch: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return records


def reuse_native_modules(source, target):
    """Reuse only this host's ABI after checking every tracked build input."""
    import sysconfig
    records = []
    for package in NATIVE_PACKAGES:
        relative = Path("packages") / package
        for path in (target / relative).rglob("*"):
            if path.is_file() and (path.name in ("setup.py", "pyproject.toml")
                                   or path.suffix in (".c", ".cpp", ".h", ".hpp")):
                if path.read_bytes() != (source / path.relative_to(target)).read_bytes():
                    raise ValueError(f"native build inputs differ: {path}")
        libraries = list((source / relative / "src").rglob("*" + sysconfig.get_config_var("EXT_SUFFIX")))
        if not libraries:
            raise ValueError(f"no installed native module for this ABI: {package}")
        for path in libraries:
            destination = target / path.relative_to(source)
            shutil.copy2(path, destination)
            records.append(dict(path=str(destination.relative_to(target)),
                                sha256=hashlib.sha256(destination.read_bytes()).hexdigest()))
    return records


def run_step(name, command, *, cwd, env, output, lock_fd, timeout):
    start = time.monotonic()
    with (output / (name + ".log")).open("w") as stream:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True, pass_fds=(lock_fd,))
        try:
            status = child.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise
    return dict(name=name, command=command, exit_code=status, seconds=round(time.monotonic()-start, 3))


def native_test_counts(path):
    cases = [case for case in ET.parse(path).iter("testcase")
             if case.get("classname", "").endswith("test_vibronic_native")]
    if not cases or any(case.find(tag) is not None for case in cases for tag in ("skipped", "failure", "error")):
        raise RuntimeError("native vibronic qualification is missing, skipped or failed")
    return len(cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-host", required=True)
    parser.add_argument("--expected-system", choices=("Linux", "Darwin"), required=True)
    parser.add_argument("--expected-machine", required=True)
    parser.add_argument("--expected-model")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--compiler", default="c++")
    parser.add_argument("--lapack-flag", action="append", required=True)
    parser.add_argument("--test", action="append", default=[])
    parser.add_argument("--test-list", type=Path)
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args(argv)
    identity = verify_host(args.expected_host, args.expected_system, args.expected_machine,
                           args.expected_model)  # Before creating directories or launching work.
    if bool(args.overlay) != bool(args.manifest):
        parser.error("--overlay and --manifest must be supplied together")
    source, output = args.source.resolve(), args.output.resolve()
    if output.is_relative_to(source):
        parser.error("--output must be outside the source checkout")
    lock = Path.home() / ".cache/nano-matrix/checkout-verification.lock"
    with host_lock(lock) as lock_fd:
        if git(source, "rev-parse", "HEAD") != args.expected_commit:
            raise ValueError("source commit differs from --expected-commit")
        if git(source, "status", "--porcelain", "--untracked-files=all"):
            raise ValueError("source checkout must be clean; use an explicit hashed overlay")
        output.mkdir(parents=True, exist_ok=False)
        report = dict(schema="matrix.compute-checkout-verification.v1", host=identity,
                      base_commit=args.expected_commit, tree=git(source, "rev-parse", "HEAD^{tree}"),
                      python=sys.version, interpreter=sys.executable,
                      dependencies={name: version(name) for name in ("numpy", "scipy", "pytest", "coverage", "ruff")},
                      started_utc=datetime.now(timezone.utc).isoformat(), status="RUNNING", steps=[])
        def save():
            temporary = output / "verification.json.tmp"
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(output / "verification.json")
        save()
        try:
            snapshot = output / "source"
            subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", str(source), str(snapshot)], check=True)
            subprocess.run(["git", "-C", str(snapshot), "checkout", "--quiet", "--detach", args.expected_commit], check=True)
            report["overlay"] = apply_overlay(snapshot, args.overlay.resolve(), args.manifest) if args.overlay else []
            report["native_reuse"] = reuse_native_modules(source, snapshot)
            patch = subprocess.check_output(["git", "-C", str(snapshot), "diff", "--binary", "HEAD"])
            report["tracked_patch_sha256"] = hashlib.sha256(patch).hexdigest()
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", QT_QPA_PLATFORM="offscreen",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
            env.pop("PYTHONHOME", None)
            env.pop("PYTEST_ADDOPTS", None)
            env.pop("COVERAGE_PROCESS_START", None)
            env["PYTHONPATH"] = os.pathsep.join([str(p) for p in sorted((snapshot / "packages").glob("*/src"))] + [str(snapshot)])
            env["COVERAGE_FILE"] = str(output / ".coverage")
            env["MATRIX_VIBRONIC_EXECUTABLE"] = str(output / "bin/vibronic-harmonic")
            selected = args.test_list.read_text().splitlines() if args.test_list else []
            tests = list(dict.fromkeys(["tests/test_vibronic_native.py", "tests/test_checkout_verification.py",
                                       *args.test, *(name for name in selected if name.strip())]))
            python = sys.executable
            build = ("import json,sys; from matrix_trinity.vibronic_native import build_native_harmonic_runner; "
                     "print(json.dumps(build_native_harmonic_runner(sys.argv[1],compiler=sys.argv[2],"
                     "lapack_flags=json.loads(sys.argv[3])),indent=2))")
            commands = [
                ("ruff", [python, "-m", "ruff", "check", "--no-cache", "."]),
                ("hygiene", [python, "tools/audit/check_repository_hygiene.py"]),
                ("dependencies", [python, "tools/audit/check_package_dependencies.py", "--check"]),
                ("schemas", [python, "tools/audit/check_schema_registry.py"]),
                ("native-build", [python, "-c", build, env["MATRIX_VIBRONIC_EXECUTABLE"], args.compiler, json.dumps(args.lapack_flag)]),
                ("tests", [python, "tools/audit/report_test_coverage.py", "-q", "-p", "no:cacheprovider",
                           "--junitxml="+str(output / "tests.xml"), *tests]),
                ("coverage-json", [python, "-m", "coverage", "json", "-o", str(output / "coverage.json")]),
                ("collect-all", [python, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]),
                ("keymaker", [python, "-m", "matrix_core.protocol_library", "--verify-implementations", "--require-complete",
                              "--output", str(output / "keymaker.json")]),
                ("imports", [python, "tools/audit/verify_isolated_package_imports.py"]),
                ("development-imports", [python, "tools/audit/verify_isolated_package_imports.py", "--package", "matrix-fragment-ndo",
                                         "--package", "matrix-geomlearn", "--package", "matrix-pdvci"]),
            ]
            for name, command in commands:
                step = run_step(name, command, cwd=snapshot, env=env, output=output, lock_fd=lock_fd, timeout=args.timeout)
                report["steps"].append(step)
                save()
                print(name, step["exit_code"], step["seconds"], flush=True)
                if step["exit_code"]:
                    raise RuntimeError(f"verification step failed: {name}; see {output / (name+'.log')}")
            report["native_tests_passed"] = native_test_counts(output / "tests.xml")
            if hashlib.sha256(subprocess.check_output(["git", "-C", str(snapshot), "diff", "--binary", "HEAD"])).hexdigest() != report["tracked_patch_sha256"]:
                raise RuntimeError("verification changed tracked source files")
            for row in report["overlay"]:
                if hashlib.sha256((snapshot / row["path"]).read_bytes()).hexdigest() != row["sha256"]:
                    raise RuntimeError("verification changed an overlay file: " + row["path"])
            report["status"] = "PASS"
        except BaseException as exc:
            report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            report["finished_utc"] = datetime.now(timezone.utc).isoformat()
            save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
