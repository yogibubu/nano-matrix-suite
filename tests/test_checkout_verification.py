"""Exercise real coverage, host locks, patch integrity and warning visibility."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import pytest
from scipy.integrate import IntegrationWarning

from tools.audit import report_test_coverage as coverage_tool
from tools.audit import verify_compute_checkout as verification


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("failing", [False, True])
def test_coverage_measures_pytest_code_and_preserves_failure(tmp_path, failing):
    (tmp_path / "arithmetic.py").write_text("def value():\n    return 17\n\ndef unused():\n    return 99\n")
    case = tmp_path / "test_sample.py"
    case.write_text("import sys\nsys.path.insert(0," + repr(str(tmp_path)) + ")\n"
                    "from arithmetic import value\ndef test_value():\n    assert value() == "
                    + ("18" if failing else "17") + "\n")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n")
    env = dict(os.environ, COVERAGE_FILE=str(tmp_path / ".coverage"))
    result = subprocess.run([sys.executable, str(ROOT / "tools/audit/report_test_coverage.py"),
                             "-q", "-c", str(config), "-p", "no:cacheprovider", str(case)],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == (1 if failing else 0), result.stdout + result.stderr
    destination = tmp_path / "coverage.json"
    subprocess.run([sys.executable, "-m", "coverage", "json", "-o", str(destination)],
                   cwd=tmp_path, env=env, check=True, capture_output=True)
    files = json.loads(destination.read_text())["files"]
    source = next(record for name, record in files.items() if name.endswith("arithmetic.py"))
    assert 2 in source["executed_lines"] and 5 in source["missing_lines"]


def test_missing_coverage_is_an_explicit_error(monkeypatch, capsys):
    monkeypatch.setattr(coverage_tool.importlib.util, "find_spec", lambda name: None)
    assert coverage_tool.main(["-q"]) == 2
    assert "install coverage" in capsys.readouterr().err


def test_roundoff_warnings_are_visible_without_overriding_filters():
    # Keep pytest's actual configured filters; the former global rule hid both.
    with warnings.catch_warnings(record=True) as caught:
        warnings.warn("The occurrence of roundoff error is detected: synthetic integration", IntegrationWarning)
        warnings.warn("roundoff error is detected: synthetic independent warning", UserWarning)
    assert [item.category for item in caught] == [IntegrationWarning, UserWarning]


@pytest.mark.parametrize("system,machine,model", [("Linux", "x86_64", None), ("Darwin", "arm64", "test-desktop")])
def test_compute_identity_requires_all_host_fields(monkeypatch, system, machine, model):
    host = "explicit-compute-host"
    monkeypatch.setattr(verification.socket, "gethostname", lambda: host)
    monkeypatch.setattr(verification.platform, "system", lambda: system)
    monkeypatch.setattr(verification.platform, "machine", lambda: machine)
    monkeypatch.setattr(verification.subprocess, "check_output", lambda *a, **k: model + "\n")
    assert verification.verify_host(host, system, machine, model)["hostname"] == host
    monkeypatch.setattr(verification.platform, "machine", lambda: "wrong architecture")
    with pytest.raises(RuntimeError, match="compute host mismatch"):
        verification.verify_host(host, system, machine, model)


def test_wrong_host_cannot_create_work_or_take_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(verification.socket, "gethostname", lambda: "laptop")
    output = tmp_path / "results"
    with pytest.raises(RuntimeError, match="compute host mismatch"):
        verification.main(["--expected-host", "explicit-compute-host", "--expected-system", "Linux",
                           "--expected-machine", "x86_64", "--source", str(tmp_path), "--expected-commit", "abc",
                           "--output", str(output), "--lapack-flag=-lopenblas"])
    assert not output.exists()


def test_macos_requires_explicit_hardware_identity():
    with pytest.raises(RuntimeError, match="explicit hardware model"):
        verification.verify_host("compute", "Darwin", "arm64")


def test_host_lock_excludes_competing_runs_and_retains_inode(tmp_path):
    lock = tmp_path / "verification.lock"
    with verification.host_lock(lock):
        inode = lock.stat().st_ino
        command = ("from pathlib import Path; from tools.audit.verify_compute_checkout import host_lock; "
                   "\nwith host_lock(Path(__import__('sys').argv[1])): pass")
        result = subprocess.run([sys.executable, "-c", command, str(lock)],
                                capture_output=True, text=True)
        assert result.returncode != 0 and "another MATRIX" in result.stderr
    with verification.host_lock(lock):
        assert lock.stat().st_ino == inode


def test_children_retain_lock_if_parent_descriptor_closes(tmp_path):
    lock = tmp_path / "verification.lock"
    with verification.host_lock(lock) as fd:
        child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE, pass_fds=(fd,))
    try:
        with pytest.raises(RuntimeError, match="another MATRIX"):
            with verification.host_lock(lock):
                pytest.fail("child lost the inherited lock")
    finally:
        child.communicate(b"done\n", timeout=10)
    with verification.host_lock(lock):
        pass


def test_timed_out_step_is_reaped_before_lock_release(tmp_path):
    with verification.host_lock(tmp_path / "lock") as fd:
        with pytest.raises(subprocess.TimeoutExpired):
            verification.run_step("timeout", [sys.executable, "-c", "import time; time.sleep(30)"],
                                  cwd=tmp_path, env=dict(os.environ), output=tmp_path,
                                  lock_fd=fd, timeout=.1)
    with verification.host_lock(tmp_path / "lock"):
        pass


@pytest.mark.parametrize("name", ["../outside.py", "/absolute.py", ".git/config"])
def test_overlay_cannot_escape_snapshot(tmp_path, name):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([dict(path=name, sha256="unused")]))
    with pytest.raises(ValueError, match="unsafe"):
        verification.apply_overlay(tmp_path / "target", tmp_path / "overlay", manifest)


def test_overlay_requires_exact_bytes_and_refuses_symlink_escape(tmp_path):
    overlay, target = tmp_path / "overlay", tmp_path / "target"
    overlay.mkdir(); target.mkdir()
    (overlay / "source.py").write_bytes(b"VALUE = 1\n")
    manifest = tmp_path / "manifest.json"
    rows = [dict(path="source.py", sha256=hashlib.sha256(b"VALUE = 1\n").hexdigest())]
    manifest.write_text(json.dumps(rows))
    assert verification.apply_overlay(target, overlay, manifest) == rows
    assert (target / "source.py").read_bytes() == b"VALUE = 1\n"
    (overlay / "source.py").write_bytes(b"altered")
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verification.apply_overlay(target, overlay, manifest)
    outside = tmp_path / "outside.py"; outside.write_bytes(b"VALUE = 1\n")
    (overlay / "source.py").unlink(); (overlay / "source.py").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        verification.apply_overlay(target, overlay, manifest)


@pytest.mark.parametrize("extra", ["", "<skipped/>", "<failure/>", "<error/>"])
def test_native_qualification_cannot_pass_with_missing_or_skipped_cases(tmp_path, extra):
    path = tmp_path / "tests.xml"
    path.write_text('<testsuite><testcase classname="tests.test_vibronic_native">' + extra + '</testcase></testsuite>')
    if extra:
        with pytest.raises(RuntimeError, match="missing, skipped or failed"):
            verification.native_test_counts(path)
    else:
        assert verification.native_test_counts(path) == 1
    path.write_text('<testsuite><testcase classname="tests.other"/></testsuite>')
    with pytest.raises(RuntimeError, match="missing, skipped or failed"):
        verification.native_test_counts(path)
