from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from matrix_core.environment import (
    ENVIRONMENT_SCHEMA,
    MachineLimits,
    RemoteMachine,
    default_environment,
    configured_remote_machine,
    environment_exports,
    load_environment,
    write_environment,
)
from matrix_gui.setup_cli import run as run_setup
from matrix_gui.keymaker_cli import _keymaker_launcher_contract
from matrix_gui.keymaker_cli import run as run_keymaker_cli
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline
from matrix_gui.web_app import APP_SCHEMA, create_server
from matrix_gui.web_app import run as run_web_app


def test_keymaker_discovers_programs_and_records_machine_limits(tmp_path, monkeypatch):
    # Operational launchers must not override this fixture's synthetic PATH.
    for key in ("MATRIX_ORCA_EXE", "MATRIX_XTB_EXE", "MATRIX_PSI4_EXE", "MATRIX_AVOGADRO2_EXE"):
        monkeypatch.delenv(key, raising=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("orca", "xtb", "psi4", "avogadro2"):
        path = bin_dir / name
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    profile = default_environment(
        matrix_root=tmp_path / "MATRIX", projects_root=tmp_path / "projects"
    )

    programs = {item.key: item for item in profile.programs}
    assert programs["orca"].available and Path(programs["orca"].executable).name == "orca"
    assert programs["xtb"].available and Path(programs["xtb"].executable).name == "xtb"
    assert programs["psi4"].available and Path(programs["psi4"].executable).name == "psi4"
    assert programs["avogadro2"].available
    assert profile.local_limits.processors >= 1
    assert profile.local_limits.memory_gb > 0


def test_keymaker_writes_reviewable_json_and_shell_environment(tmp_path):
    profile = default_environment(
        matrix_root=tmp_path / "MATRIX", projects_root=tmp_path / "projects"
    )
    profile = profile.__class__(
        matrix_root=profile.matrix_root,
        projects_root=profile.projects_root,
        programs=profile.programs,
        local_limits=profile.local_limits,
        remote_machines=(
            RemoteMachine(
                "cluster",
                "user@cluster",
                runtime_venv="~/envs/matrix-cluster",
                runtime_config_dir="~/.config/matrix-cluster",
                expected_operating_system="linux",
                expected_architecture="amd64",
                expected_python_abi="cpython-311",
                limits=MachineLimits(
                    processors=64,
                    memory_gb=256.0,
                    gpu_count=4,
                    neural_engine_count=0,
                    max_concurrent_jobs=8,
                ),
                engines=("orca", "molpro"),
            ),
        ),
    )

    profile_path = write_environment(profile, tmp_path / "config" / "environment.json")
    restored = load_environment(profile_path)
    exports = environment_exports(restored, config_path=profile_path)

    assert restored.schema == ENVIRONMENT_SCHEMA
    assert restored.remote_machines[-1].limits.processors == 64
    assert restored.remote_machines[-1].limits.memory_gb == 256.0
    assert restored.remote_machines[-1].expected_architecture == "x86_64"
    assert restored.remote_machines[-1].runtime_venv == "~/envs/matrix-cluster"
    assert exports["MATRIX_REMOTE_HOST"] == "user@cluster"
    assert exports["MATRIX_REMOTE_MACHINE"] == "cluster"
    assert exports["MATRIX_REMOTE_ROOT"] == "~/MATRIX"
    assert exports["MATRIX_REMOTE_QM_ROOT"] == "~/matrix"
    assert exports["MATRIX_REMOTE_VENV"] == "~/envs/matrix-cluster"
    assert exports["MATRIX_REMOTE_CONFIG_DIR"] == "~/.config/matrix-cluster"
    assert exports["MATRIX_REMOTE_EXPECTED_OS"] == "linux"
    assert exports["MATRIX_REMOTE_EXPECTED_ARCHITECTURE"] == "x86_64"
    assert exports["MATRIX_REMOTE_EXPECTED_PYTHON_ABI"] == "cpython-311"
    assert exports["MATRIX_REMOTE_MAX_JOBS"] == "8"
    assert exports["MATRIX_REMOTE_NEURAL_ENGINE_COUNT"] == "0"


def test_remote_machine_resolution_uses_logical_name_or_canonical_ssh_alias(tmp_path):
    profile = default_environment(
        matrix_root=tmp_path / "MATRIX", projects_root=tmp_path / "projects"
    )
    profile = profile.__class__(
        matrix_root=profile.matrix_root,
        projects_root=profile.projects_root,
        programs=profile.programs,
        local_limits=profile.local_limits,
        remote_machines=(
            RemoteMachine(
                "ORACLE",
                "oracle-enzo",
                engines=("gdv", "orca"),
            ),
            RemoteMachine(
                "MAC-STUDIO",
                "mac-studio-homenet",
                engines=("gdv", "orca", "pyscf"),
            ),
        ),
    )
    profile_path = write_environment(profile, tmp_path / "environment.json")

    assert profile.remote_machine("oracle").host == "oracle-enzo"
    assert profile.remote_machine("mac-studio-homenet").name == "MAC-STUDIO"
    assert profile.remote_machine(engine="pyscf").name == "MAC-STUDIO"
    assert configured_remote_machine("MAC-STUDIO", path=profile_path).host == "mac-studio-homenet"
    with pytest.raises(ValueError, match="not an enabled logical name or SSH alias"):
        profile.remote_machine("enzo@oracle")


def test_remote_machine_identifiers_cannot_be_ambiguous(tmp_path):
    profile = default_environment(
        matrix_root=tmp_path / "MATRIX", projects_root=tmp_path / "projects"
    )
    common = {
        "matrix_root": profile.matrix_root,
        "projects_root": profile.projects_root,
        "programs": profile.programs,
        "local_limits": profile.local_limits,
    }
    with pytest.raises(ValueError, match="SSH aliases must be unique"):
        profile.__class__(
            **common,
            remote_machines=(
                RemoteMachine("ORACLE", "compute"),
                RemoteMachine("MAC-STUDIO", "COMPUTE"),
            ),
        )
    with pytest.raises(ValueError, match="must not overlap across machines"):
        profile.__class__(
            **common,
            remote_machines=(
                RemoteMachine("ORACLE", "oracle-enzo"),
                RemoteMachine("oracle-enzo", "mac-studio-homenet"),
            ),
        )


def test_noninteractive_setup_stops_after_environment_configuration(tmp_path, capsys):
    result = run_setup(
        [
            "--matrix-home",
            str(tmp_path / "MATRIX"),
            "--projects-dir",
            str(tmp_path / "projects"),
            "--config-dir",
            str(tmp_path / "config"),
            "--non-interactive",
        ]
    )

    assert result == 0
    data = json.loads((tmp_path / "config" / "environment.json").read_text(encoding="utf-8"))
    assert data["schema"] == ENVIRONMENT_SCHEMA
    shell = (tmp_path / "config" / "environment.sh").read_text(encoding="utf-8")
    assert "MATRIX_CONFIG=" in shell
    assert "MATRIX_PROJECTS_DIR=" in shell
    assert "no scientific project was started" in capsys.readouterr().out


def test_explicit_setup_paths_replace_stale_saved_checkout(tmp_path):
    config_dir = tmp_path / "config"
    old_profile = default_environment(
        matrix_root=tmp_path / "old-MATRIX",
        projects_root=tmp_path / "old-projects",
    )
    write_environment(old_profile, config_dir / "environment.json")

    result = run_setup(
        [
            "--matrix-home",
            str(tmp_path / "canonical-MATRIX"),
            "--projects-dir",
            str(tmp_path / "canonical-projects"),
            "--config-dir",
            str(config_dir),
            "--non-interactive",
        ]
    )

    assert result == 0
    restored = load_environment(config_dir / "environment.json")
    assert restored.matrix_root == str((tmp_path / "canonical-MATRIX").resolve())
    assert restored.projects_root == str((tmp_path / "canonical-projects").resolve())


def test_shell_separates_system_setup_from_project_run():
    root = Path(__file__).resolve().parents[1]
    shell = (root / "scripts" / "matrix_env.sh").read_text(encoding="utf-8")
    run_body = shell.split("matrix-run() {", 1)[1].split("\n}", 1)[0]
    set_body = shell.split("matrix-set() {", 1)[1].split("\n}", 1)[0]
    runtime_body = shell.split("matrix-runtime-set() {", 1)[1].split("\n}", 1)[0]
    build_body = shell.split("matrix-build() {", 1)[1].split("\n}", 1)[0]
    gui_body = shell.split("matrix-gui() {", 1)[1].split("\n}", 1)[0]
    cli_body = shell.split("matrix-cli() {", 1)[1].split("\n}", 1)[0]
    app_body = shell.split("matrix-keymaker-app-command() {", 1)[1].split("\n}", 1)[0]
    background_body = shell.split("matrix-run-bg() {", 1)[1].split("\n}", 1)[0]
    assert "matrix-app" in run_body
    assert "MATRIX_KEYMAKER_FRONTEND" in run_body
    assert "matrix-runtime-set" in set_body
    assert "matrix-prepend-workstation-tool-paths" in runtime_body
    assert "matrix-detect-fortran-compiler" in runtime_body
    assert "matrix-ensure-runtime-deps" not in set_body
    assert "matrix-keymaker-system-setup" not in set_body
    assert "matrix-install-source" in build_body
    assert "matrix-keymaker-system-setup" in build_body
    assert "--keymaker" in gui_body
    assert "matrix-runtime-set" in gui_body
    assert "python -m matrix_gui.app" in gui_body
    assert "matrix_gui.keymaker_cli" in cli_body
    assert "--command" in cli_body
    assert "python -m matrix_gui.web_app" in app_body
    assert "command -v matrix-keymaker" not in app_body
    assert "python -m matrix_gui.web_app" in background_body
    assert "command -v matrix-keymaker" not in background_body
    assert "matrix-verify-keymaker-runtime" in build_body
    assert "reportlab" in shell
    install_body = shell.split("matrix-install-source() {", 1)[1].split("\n}", 1)[0]
    assert 'case "${MATRIX_SOURCE_NO_DEPS:-0}" in' in install_body
    assert '1|true|yes|on) pip_args+=("--no-deps")' in install_body
    assert 'project_extras="[all]"' in install_body
    assert 'project_extras="[fmm]"' in install_body
    assert 'project_extras="[gpu]"' in install_body
    assert "matrix-gpu-runtime-available" in install_body
    assert "matrix-tblite-build-available" not in install_body
    assert "matrix-install-tblite" not in install_body


def test_gpu_runtime_installation_follows_the_machine_capability_profile(tmp_path):
    root = Path(__file__).resolve().parents[1]
    shell = shutil.which("zsh") or shutil.which("bash") or "sh"
    script = f"""
source {shlex.quote(str(root / "scripts" / "matrix_env.sh"))}
export MATRIX_INSTALL_GPU_RUNTIME=auto
export MATRIX_LOCAL_GPU_COUNT=0
export MATRIX_LOCAL_NEURAL_ENGINE_COUNT=0
export MATRIX_PLATFORM_SYSTEM=Linux
export MATRIX_PLATFORM_ARCHITECTURE=x86_64
if matrix-gpu-runtime-available; then exit 10; fi
export MATRIX_LOCAL_GPU_COUNT=1
matrix-gpu-runtime-available || exit 11
export MATRIX_LOCAL_GPU_COUNT=0
export MATRIX_PLATFORM_SYSTEM=Darwin
export MATRIX_PLATFORM_ARCHITECTURE=arm64
matrix-gpu-runtime-available || exit 12
"""

    completed = subprocess.run(
        [shell, "-lc", script],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_headless_matrix_node_imports_keymaker_without_qt():
    script = """
import importlib.abc
import sys

class BlockPySide(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "PySide6" or fullname.startswith("PySide6."):
            raise ModuleNotFoundError("blocked headless Qt import", name=fullname)
        return None

sys.meta_path.insert(0, BlockPySide())
import matrix_gui
assert matrix_gui.normalize_ui_locale("it-IT") == "it"
try:
    matrix_gui.apply_window_locale(object(), "it")
except RuntimeError as exc:
    assert "matrix-gui[qt]" in str(exc)
else:
    raise AssertionError("headless Qt operation was not rejected")
"""

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr


def test_keymaker_launchers_share_the_active_matrix_runtime(tmp_path):
    python = tmp_path / "matrix-venv" / "bin" / "python"
    scripts = python.parent
    scripts.mkdir(parents=True)
    (scripts / "matrix-keymaker").write_text(
        f"#!{python}\nfrom matrix_gui.keymaker_cli import main\n",
        encoding="utf-8",
    )
    (scripts / "matrix-keymaker-app").write_text(
        f"#!{python}\nfrom matrix_gui.web_app import main\n",
        encoding="utf-8",
    )

    contract = _keymaker_launcher_contract(scripts_dir=scripts, executable=python)

    assert contract["status"] == "PASS"
    assert all(
        launcher["status"] == "PASS"
        for launcher in contract["launchers"].values()
    )


def test_keymaker_launcher_contract_rejects_the_legacy_web_cli_collision(tmp_path):
    python = tmp_path / "bin" / "python"
    scripts = python.parent
    scripts.mkdir(parents=True)
    (scripts / "matrix-keymaker").write_text(
        f"#!{python}\nfrom matrix_gui.web_app import main\n",
        encoding="utf-8",
    )

    contract = _keymaker_launcher_contract(scripts_dir=scripts, executable=python)

    assert contract["status"] == "FAIL"
    assert contract["launchers"]["matrix-keymaker"]["target_consistent"] is False


def test_environment_migrates_legacy_keymaker_only_deployments(tmp_path):
    profile = default_environment(
        matrix_root=tmp_path / "MATRIX", projects_root=tmp_path / "projects"
    )
    payload = profile.to_dict()
    payload["matrix_root"] = str(tmp_path / "MATRIX-keymaker")
    payload["remote_machines"] = [
        {
            "name": "ORACLE",
            "host": "oracle-enzo",
            "remote_root": "~/MATRIX-keymaker",
            "qm_root": "~/matrix",
            "runtime_venv": "~/.venvs/matrix-keymaker",
            "runtime_config_dir": "~/.config/matrix-keymaker",
            "limits": asdict(MachineLimits()),
            "engines": [],
        }
    ]

    restored = profile.__class__.from_dict(payload)

    assert restored.matrix_root == str(tmp_path / "MATRIX")
    remote = restored.remote_machines[0]
    assert remote.remote_root == "~/MATRIX"
    assert remote.qm_root == "~/matrix"
    assert remote.runtime_venv == "~/.venvs/matrix"
    assert remote.runtime_config_dir == "~/.config/matrix"


def test_new_keymaker_only_deployments_are_rejected():
    with pytest.raises(ValueError, match="Keymaker-only deployment"):
        RemoteMachine("ORACLE", "oracle-enzo", remote_root="~/MATRIX-keymaker")


def test_shell_runtime_check_reports_all_native_extensions():
    root = Path(__file__).resolve().parents[1]
    shell = (root / "scripts" / "matrix_env.sh").read_text(encoding="utf-8")
    check_body = shell.split("matrix-run-check() {", 1)[1].split("\n}", 1)[0]

    assert "matrix_chem._chem_native" in check_body
    assert "matrix_mifune._mifune_native" in check_body
    assert "matrix_zaff._zaff_native" in check_body
    assert "Run matrix-build" in check_body


def test_shell_matrix_gui_routes_coverage_report_to_gui_entry_point(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = f"""
source {shlex.quote(str(root / "scripts" / "matrix_env.sh"))}
export MATRIX_HOME={shlex.quote(str(root))}
export MATRIX_VENV={shlex.quote(str(Path(sys.prefix)))}
export MATRIX_PROJECTS_DIR={shlex.quote(str(tmp_path))}
export MATRIX_AUTO_CREATE_VENV=0
export MATRIX_AUTO_INSTALL_RUNTIME_DEPS=0
export MATRIX_AUTO_INSTALL_GUI_DEPS=0
matrix-gui --coverage-report
"""
    completed = subprocess.run(
        [shutil.which("zsh") or shutil.which("bash") or "sh", "-lc", script],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Capability coverage complete" in completed.stdout


def test_source_environment_dispatches_without_installed_matrix_entry_point(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = f"""
source {shlex.quote(str(root / "scripts" / "matrix_env.sh"))}
export MATRIX_HOME={shlex.quote(str(root))}
export MATRIX_VENV={shlex.quote(str(Path(sys.prefix)))}
export MATRIX_AUTO_CREATE_VENV=0
export MATRIX_AUTO_INSTALL_RUNTIME_DEPS=0
export MATRIX_AUTO_INSTALL_GUI_DEPS=0
matrix-set
matrix-dispatch --help
"""
    completed = subprocess.run(
        [shutil.which("zsh") or shutil.which("bash") or "sh", "-lc", script],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "MATRIX workflow CLI" in completed.stdout


def test_matrix_set_does_not_install_dependencies_implicitly():
    root = Path(__file__).resolve().parents[1]
    shell = (root / "scripts" / "matrix_env.sh").read_text(encoding="utf-8")
    runtime_body = shell.split("matrix-runtime-set() {", 1)[1].split("\n}", 1)[0]

    assert "matrix-ensure-runtime-deps" not in runtime_body
    assert "python -m pip install" not in runtime_body


def test_matrix_runtime_honours_selected_prefix_without_activate(tmp_path):
    root = Path(__file__).resolve().parents[1]
    selected = tmp_path / "selected-prefix"
    fallback = tmp_path / "fallback-prefix"
    (selected / "bin").mkdir(parents=True)
    (fallback / "bin").mkdir(parents=True)
    (selected / "bin" / "python").symlink_to(sys.executable)
    (fallback / "bin" / "python").symlink_to(sys.executable)
    (fallback / "bin" / "activate").write_text(
        "export MATRIX_FALLBACK_ACTIVATED=1\n", encoding="utf-8"
    )
    script = f"""
source {shlex.quote(str(root / "scripts" / "matrix_env.sh"))}
export MATRIX_HOME={shlex.quote(str(root))}
export VIRTUAL_ENV={shlex.quote(str(selected))}
export MATRIX_VENV={shlex.quote(str(fallback))}
export MATRIX_AUTO_CREATE_VENV=0
export MATRIX_AUTO_INSTALL_RUNTIME_DEPS=0
export MATRIX_AUTO_INSTALL_GUI_DEPS=0
matrix-runtime-set
printf '%s\n' "$VIRTUAL_ENV"
command -v python
printf '%s\n' "${{MATRIX_FALLBACK_ACTIVATED:-0}}"
"""

    completed = subprocess.run(
        [shutil.which("zsh") or shutil.which("bash") or "sh", "-lc", script],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    assert lines[-3] == str(selected)
    assert Path(lines[-2]).resolve() == (selected / "bin" / "python").resolve()
    assert lines[-1] == "0"


def test_keymaker_local_application_serves_protected_presentation_api(tmp_path):
    server = create_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{root}/api/bootstrap") as response:
            bootstrap = json.load(response)
        assert bootstrap["schema"] == APP_SCHEMA
        assert bootstrap["locale"] == "it"
        assert bootstrap["stage"] == "objective"
        assert bootstrap["workflows"]
        assert bootstrap["system"]["resources"]["processors"] >= 1
        assert bootstrap["transcript"][0]["text"].startswith("Descriva il calcolo completo")
        token = bootstrap["session_token"]

        denied = Request(
            f"{root}/api/suggest",
            data=json.dumps({"recipe_key": bootstrap["workflows"][0]["key"]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as denied_error:
            urlopen(denied)
        assert denied_error.value.code == 403

        request = Request(
            f"{root}/api/suggest",
            data=json.dumps({"recipe_key": bootstrap["workflows"][0]["key"]}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Matrix-Session": token,
            },
            method="POST",
        )
        with urlopen(request) as response:
            suggestion = json.load(response)
        assert suggestion["request"].startswith("Ottieni con MORPHEUS")

        preview_request = Request(
            f"{root}/api/exploration/preview",
            data=json.dumps(
                {
                    "sampler": "GENETIC_ALGORITHM",
                    "torsions": 4,
                    "rings": 1,
                    "pose_blocks": 0,
                    "objective_count": 3,
                }
            ).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Matrix-Session": token,
            },
            method="POST",
        )
        with urlopen(preview_request) as response:
            preview = json.load(response)
        assert preview["analysis_backend"] == "CYPHER"
        assert preview["profile"] == "ring-flexible"
        assert preview["population_size"] >= 32

        language_request = Request(
            f"{root}/api/locale",
            data=json.dumps({"locale": "en"}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Matrix-Session": token,
            },
            method="POST",
        )
        with urlopen(language_request) as response:
            english = json.load(response)
        assert english["locale"] == "en"
        assert english["prompt"].startswith("What do you want")
        assert english["transcript"][0]["text"].startswith("Describe the complete calculation")
        assert "Descriva il calcolo completo" not in english["transcript"][0]["text"]

        with urlopen(request) as response:
            english_suggestion = json.load(response)
        assert english_suggestion["request"].startswith("Obtain a validated semiexperimental")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_keymaker_artifact_inspector_displays_qm_text(tmp_path):
    qm_input = tmp_path / "et.inp"
    qm_input.write_text("- method\n   hf\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path)
    state = pipeline.record_artifacts(
        "exploitation",
        outputs=[{"role": "qm_input", "path": str(qm_input)}],
        status="ready",
    )
    artifact_id = state["menus"]["exploitation"]["outputs"][0]["artifact_id"]
    server = create_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{root}/inspect-artifact?artifact_id={artifact_id}") as response:
            body = response.read().decode("utf-8")
            assert response.headers.get_content_type() == "text/html"
        assert "et.inp" in body
        assert "- method" in body
        assert "hf" in body
        assert "color:#17212b" in body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_keymaker_reactivates_an_existing_server(monkeypatch, tmp_path):
    observed = []
    monkeypatch.setattr("matrix_gui.web_app._already_running", lambda _url: True)
    monkeypatch.setattr(
        "matrix_gui.web_app._open_application_url",
        lambda url: observed.append(url) or True,
    )

    assert run_web_app(["--base-dir", str(tmp_path)]) == 0
    assert observed == ["http://127.0.0.1:3012"]


def test_keymaker_macos_launcher_is_native_and_reopens_existing_server():
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "packages" / "matrix-gui" / "macos" / "KEYMAKER.swift").read_text(
        encoding="utf-8"
    )

    assert "applicationShouldHandleReopen" in launcher
    assert "NSWorkspace.shared.open(applicationURL)" in launcher
    assert "KEYMAKER.log" in launcher
    assert "--no-open" in launcher


def test_keymaker_web_shell_exposes_current_nano_matrix_workflow():
    root = Path(__file__).resolve().parents[1] / "packages" / "matrix-gui"
    html = (root / "src" / "matrix_gui" / "web" / "index.html").read_text(encoding="utf-8")
    javascript = (root / "src" / "matrix_gui" / "web" / "app.js").read_text(encoding="utf-8")

    for menu in (
        "input",
        "perception",
        "path",
        "exploration",
        "exploitation",
        "prediction_assignment",
    ):
        assert f'data-stage-panel="{menu}"' in html
    assert 'data-stage-panel="refinement"' not in html
    assert 'data-stage-panel="properties"' not in html
    assert '"prediction_assignment"' in javascript
    assert "/inspect-artifact?artifact_id=" in javascript
    assert "localizedMessage(menu.message)" in javascript
    assert "Computing one final Hessian on optimized geometry" in javascript
    assert "const prefix = locale === 'it' ? '/percorso' : '/path'" in javascript
    assert 'id="ped-threshold"><option value="10">10%</option><option value="20">20%</option>' in html
    assert "const cutoff = maximum * threshold / 100" in javascript
    assert "Cartesian coordinates symmetrized" in javascript
    assert "cartesianStatusLabel" in javascript
    assert "effectivePointGroup" in javascript
    assert "The accepted geometry is C1" in javascript
    assert "and geometry_has_symmetry" in (
        root / "src" / "matrix_gui" / "keymaker_tool_runner.py"
    ).read_text(encoding="utf-8")


def test_keymaker_installer_signs_and_registers_macos_bundle():
    root = Path(__file__).resolve().parents[1]
    installer = (root / "scripts" / "install_keymaker_app.sh").read_text(encoding="utf-8")

    assert 'codesign --force --deep --sign - "$target_app"' in installer
    assert "LaunchServices.framework/Support/lsregister" in installer
    assert "/usr/bin/swiftc -O -framework Cocoa" in installer


def test_cli_action_is_always_presented_by_keymaker_and_requires_approval(monkeypatch, capsys):
    monkeypatch.delenv("MATRIX_KEYMAKER_APPROVED", raising=False)
    assert run_keymaker_cli(["--command", "contracts"]) == 2
    output = capsys.readouterr().out
    assert "Keymaker: requested CLI action: matrix contracts" in output
    assert "execution refused" in output


def test_reviewed_cli_action_is_handed_to_matrix(monkeypatch, capsys):
    monkeypatch.setenv("MATRIX_KEYMAKER_APPROVED", "1")
    observed = {}

    def fake_run(command, *, check):
        observed["command"] = command
        observed["check"] = check
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr("matrix_gui.keymaker_cli.subprocess.run", fake_run)

    assert run_keymaker_cli(["--command", "contracts", "--format", "json"]) == 0
    assert observed["command"][-3:] == ("contracts", "--format", "json")
    assert observed["check"] is False
    assert "confirmed" in capsys.readouterr().out


def test_noninteractive_setup_preserves_existing_remote_profile(tmp_path):
    config_dir = tmp_path / "config"
    profile = default_environment(
        matrix_root=tmp_path / "MATRIX", projects_root=tmp_path / "projects"
    )
    profile = profile.__class__(
        matrix_root=profile.matrix_root,
        projects_root=profile.projects_root,
        programs=profile.programs,
        local_limits=profile.local_limits,
        remote_machines=(
            RemoteMachine(
                "oracle",
                "enzo@oracle.sns.it",
                requires_vpn=True,
                limits=MachineLimits(
                    processors=32,
                    memory_gb=256.0,
                    gpu_count=0,
                    neural_engine_count=0,
                    max_concurrent_jobs=2,
                ),
                engines=("gdv", "orca"),
            ),
        ),
    )
    write_environment(profile, config_dir / "environment.json")

    assert run_setup(["--config-dir", str(config_dir), "--non-interactive"]) == 0

    restored = load_environment(config_dir / "environment.json")
    assert restored.remote_machines == profile.remote_machines


def test_existing_profile_discovers_new_backend_definitions(tmp_path, monkeypatch):
    monkeypatch.delenv("MATRIX_PSI4_EXE", raising=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    psi4 = bin_dir / "psi4"
    psi4.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    psi4.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    profile = default_environment(
        matrix_root=tmp_path / "MATRIX",
        projects_root=tmp_path / "projects",
    )
    payload = profile.to_dict()
    payload["programs"] = [item for item in payload["programs"] if item["key"] != "psi4"]
    profile_path = tmp_path / "environment.json"
    profile_path.write_text(json.dumps(payload), encoding="utf-8")

    restored = load_environment(profile_path)

    assert restored.program("psi4") is not None
    assert restored.program("psi4").available
    assert Path(restored.program("psi4").executable).name == "psi4"


def test_graphical_setup_exposes_all_capability_sections(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from matrix_gui.setup_window import REMOTE_COLUMNS, KeymakerSetupWizard

    matrix_root = tmp_path / "MATRIX"
    (matrix_root / "scripts").mkdir(parents=True)
    (matrix_root / "scripts" / "matrix_env.sh").write_text("# test\n", encoding="utf-8")
    profile = default_environment(matrix_root=matrix_root, projects_root=tmp_path / "projects")
    application = QApplication.instance() or QApplication([])
    wizard = KeymakerSetupWizard(profile)

    assert "Keymaker" in wizard.windowTitle()
    assert wizard.programs.rowCount() == len(profile.programs)
    assert wizard.remotes.columnCount() == len(REMOTE_COLUMNS)
    configured = wizard.configured_profile()
    assert configured.matrix_root == str(matrix_root.resolve())
    assert configured.projects_root == str((tmp_path / "projects").resolve())
    wizard.close()
    assert application is not None
