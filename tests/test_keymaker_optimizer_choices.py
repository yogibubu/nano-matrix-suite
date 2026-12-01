from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from matrix_core import (
    ExternalProgram,
    MachineLimits,
    MatrixEnvironment,
    ProgramLauncher,
    write_environment,
)
from matrix_gui.keymaker_exploitation import (
    _gdv_coordinate_mode,
    _initial_hessian_configuration,
    _initial_hessian_mode,
    _native_gaussian_route,
    prepare_exploitation_input,
)
from matrix_gui.owner_engines.keymaker_pipeline import KeymakerPipeline


def _write_request(tmp_path, **options):
    geometry = tmp_path / "water.xyz"
    geometry.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "inputs": [{"role": "system_geometry", "path": str(geometry)}],
                "species": [{"charge": 0, "multiplicity": 1}],
                "options": {
                    "program": "gdv",
                    "cpu_cores": 1,
                    "memory_gb": 1,
                    **options,
                },
            }
        ),
        encoding="utf-8",
    )
    return request


def test_initial_hessian_defaults_remain_optimizer_specific():
    assert _initial_hessian_mode({}, optimizer="link") == "protocol_default"
    assert _initial_hessian_mode({}, optimizer="native") == "program_default"
    assert _initial_hessian_configuration({}, optimizer="link") == {
        "mode": "protocol_default",
        "backend": "matrix-gfn2",
        "method": "MATRIX-GFN2",
        "provider": "resident_python_calculator",
        "geometry_policy": (
            "unchanged_geometry_after_optional_cartesian_preoptimization"
        ),
    }
    assert (
        _initial_hessian_mode({"use_default_initial_hessian": False}, optimizer="link")
        == "optimizer_default"
    )


def test_explicit_initial_hessian_configuration_is_validated(tmp_path):
    with pytest.raises(ValueError, match="requires initial_hessian_backend"):
        _initial_hessian_configuration({"initial_hessian_mode": "seed"}, optimizer="link")
    with pytest.raises(FileNotFoundError, match="initial Hessian file not found"):
        _initial_hessian_configuration(
            {
                "initial_hessian_mode": "file",
                "initial_hessian_engine": "gdv",
                "initial_hessian_file": str(tmp_path / "missing.log"),
            },
            optimizer="link",
        )


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        ("native", "native"),
        ("redundant", "native"),
        ("readallgic", "readallgic"),
        ("sonic", "readallgic"),
    ),
)
def test_gdv_coordinate_modes_accept_current_and_legacy_names(value, expected):
    assert _gdv_coordinate_mode({"gdv_coordinates": value}) == expected


@pytest.mark.parametrize(
    ("mode", "readallgic", "expected"),
    (
        ("program_default", False, "#p PBE0/def2-SVP Opt"),
        ("calc_fc", False, "#p PBE0/def2-SVP Opt=CalcFC"),
        ("calc_hffc", True, "#p PBE0/def2-SVP Opt=(CalcHFFC,ReadAllGIC)"),
        ("read_fc", True, "#p PBE0/def2-SVP Opt=(ReadFC,ReadAllGIC)"),
    ),
)
def test_native_gdv_route_combines_hessian_and_coordinate_choices(mode, readallgic, expected):
    assert (
        _native_gaussian_route(
            "#p PBE0/def2-SVP",
            stationary_point="minimum",
            readallgic=readallgic,
            hessian_mode=mode,
        )
        == expected
    )


def test_native_gdv_default_generates_plain_native_optimization(tmp_path):
    prepared = prepare_exploitation_input(_write_request(tmp_path, optimizer="native"))
    text = prepared.read_text(encoding="utf-8")
    launch = json.loads((prepared.parent / "launch-spec.json").read_text(encoding="utf-8"))

    assert "Opt" in text
    assert "ReadAllGIC" not in text
    assert launch["optimizer"] == "native"
    assert launch["initial_hessian_mode"] == "program_default"
    assert launch["gdv_coordinates"] == "native"
    assert "%NProcShared=1" in text
    assert "%Mem=1GB" in text


def test_link_hessian_override_is_recorded_without_changing_coordinate_default(tmp_path):
    prepared = prepare_exploitation_input(
        _write_request(tmp_path, optimizer="link", initial_hessian_mode="optimizer_default")
    )
    launch = json.loads((prepared.parent / "launch-spec.json").read_text(encoding="utf-8"))

    assert launch["optimizer"] == "link"
    assert launch["initial_hessian_mode"] == "optimizer_default"
    assert launch["initial_hessian_configuration"] == {"mode": "optimizer_default"}
    assert launch["initial_hessian_model"] == "lindh_swart_special"
    assert launch["line_search_reductions"] == 3
    assert launch["optimizer_controls"] == {
        "hessian_update": "auto",
        "enable_gdiis": True,
            "gdiis_start": 2,
            "gdiis_history": 6,
            "excited_state_gap_control": True,
            "excited_state_small_gap_hartree": 0.015,
            "excited_state_gap_recovery_factor": 1.5,
            "excited_state_small_gap_trust_scale": 0.5,
            "trust_radius": 0.2,
        "max_trust_radius": 0.3,
        "backtransform_method": "hybrid",
    }
    assert launch["gdv_coordinates"] == "native"
    text = prepared.read_text(encoding="utf-8")
    assert "%NProcShared=1" in text
    assert "%Mem=1GB" in text


def test_native_non_gdv_rejects_gaussian_specific_hessian_modes(tmp_path):
    request = _write_request(
        tmp_path,
        program="orca",
        optimizer="native",
        initial_hessian_mode="calc_fc",
    )
    with pytest.raises(ValueError, match="only for GDV"):
        prepare_exploitation_input(request)


def test_keymaker_prepares_nwchem_for_link_with_explicit_model(tmp_path):
    request = _write_request(
        tmp_path,
        program="nwchem",
        optimizer="link",
        method="PBE0",
        basis="def2-SVP",
        executable="/opt/miniconda3/envs/nwchem/bin/nwchem",
    )

    prepared = prepare_exploitation_input(request)
    text = prepared.read_text(encoding="utf-8")
    launch = json.loads((prepared.parent / "launch-spec.json").read_text(encoding="utf-8"))

    assert prepared.name == "nwchem.nw"
    assert "xc pbe0" in text
    assert "* library def2-SVP" in text
    assert "task dft gradient" in text
    assert launch["program"] == "nwchem"
    assert launch["optimizer"] == "link"
    assert launch["executable"] == "/opt/miniconda3/envs/nwchem/bin/nwchem"


def test_keymaker_rejects_native_nwchem_optimization(tmp_path):
    request = _write_request(tmp_path, program="nwchem", optimizer="native")

    with pytest.raises(ValueError, match="through LINK"):
        prepare_exploitation_input(request)


def test_keymaker_resolves_and_propagates_nwchem_executable(tmp_path, monkeypatch):
    executable = tmp_path / "nwchem"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("MATRIX_NWCHEM_EXE", str(executable))
    geometry = tmp_path / "water.xyz"
    geometry.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n",
        encoding="utf-8",
    )
    pipeline = KeymakerPipeline(tmp_path / "session")
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(geometry),
        molecule_count=1,
        open_in_avogadro=False,
    )

    state = pipeline.prepare_menu_request(
        "exploitation",
        options={
            "program": "nwchem",
            "qm_program": "nwchem",
            "optimizer": "link",
            "method": "PBE0",
            "basis": "def2-SVP",
            "cpu_cores": 1,
            "memory_gb": 1,
        },
    )
    request_path = Path(state["menus"]["exploitation"]["request_path"])
    request = json.loads(request_path.read_text(encoding="utf-8"))

    assert request["options"]["executable"] == str(executable.resolve())
    assert request["options"]["backend_configuration"]["backend"] == "nwchem"
    prepared = prepare_exploitation_input(request_path)
    assert "task dft gradient" in prepared.read_text(encoding="utf-8")


def test_keymaker_propagates_structured_nwchem_launcher(tmp_path, monkeypatch):
    executable = tmp_path / "envs" / "nwchem" / "bin" / "nwchem"
    runner = tmp_path / "micromamba"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    runner.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    runner.chmod(0o755)
    launcher = ProgramLauncher(
        executable=str(executable),
        runner=str(runner),
        arguments=("run", "-n", "nwchem", "{executable}"),
        clean_environment=True,
    )
    config = tmp_path / "environment.json"
    write_environment(
        MatrixEnvironment(
            matrix_root=str(tmp_path),
            projects_root=str(tmp_path / "projects"),
            programs=(
                ExternalProgram(
                    "nwchem", "NWChem", "qm", str(executable), True, launcher
                ),
            ),
            local_limits=MachineLimits(processors=4, memory_gb=8),
        ),
        config,
    )
    monkeypatch.setenv("MATRIX_CONFIG", str(config))
    geometry = tmp_path / "water.xyz"
    geometry.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
    pipeline = KeymakerPipeline(tmp_path / "session")
    pipeline.prepare_input(
        source_type="XYZ",
        source=str(geometry),
        molecule_count=1,
        open_in_avogadro=False,
    )

    state = pipeline.prepare_menu_request(
        "exploitation",
        options={
            "program": "nwchem",
            "qm_program": "nwchem",
            "optimizer": "link",
            "method": "PBE0",
            "basis": "def2-SVP",
            "cpu_cores": 4,
            "memory_gb": 8,
        },
    )
    request = json.loads(
        Path(state["menus"]["exploitation"]["request_path"]).read_text(encoding="utf-8")
    )

    assert request["options"]["backend_configuration"]["launcher"] == {
        "executable": str(executable),
        "runner": str(runner),
        "arguments": ["run", "-n", "nwchem", "{executable}"],
        "clean_environment": True,
        "environment": {},
    }


def test_keymaker_link_command_maps_nwchem_resources_and_launcher(tmp_path, monkeypatch):
    from matrix_gui import keymaker_exploitation

    launcher = {
        "executable": "/cluster/envs/nwchem/bin/nwchem",
        "runner": "/cluster/bin/micromamba",
        "arguments": ["run", "-n", "nwchem", "{executable}"],
        "clean_environment": True,
        "environment": {"OMP_NUM_THREADS": "{threads}"},
    }
    request = _write_request(
        tmp_path,
        program="nwchem",
        optimizer="link",
        method="PBE0",
        basis="def2-SVP",
        executable=launcher["executable"],
        cpu_cores=4,
        memory_gb=12,
        backend_configuration={
            "backend": "nwchem",
            "kind": "remote",
            "launcher": launcher,
        },
    )
    payload = json.loads(request.read_text(encoding="utf-8"))
    payload["expected_result"] = str(tmp_path / "result.json")
    request.write_text(json.dumps(payload), encoding="utf-8")
    calls = []

    def fake_run(command, **_kwargs):
        command = tuple(str(value) for value in command)
        calls.append(command)
        optimized = Path(command[command.index("--optimized-xyzin") + 1])
        optimized.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
        run_dir = Path(command[command.index("--run-dir") + 1])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "optimizer_summary.json").write_text(
            '{"optimization_steps": 1}\n', encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(keymaker_exploitation, "matrix_command", lambda: ("matrix",))
    monkeypatch.setattr(keymaker_exploitation.subprocess, "run", fake_run)

    assert keymaker_exploitation.run_exploitation(request) == 0
    command = calls[0]
    assert command[command.index("--backend-workers") + 1] == "4"
    assert command[command.index("--coordinate-workers") + 1] == "4"
    assert command[command.index("--backend-memory-gb") + 1] == "12"
    encoded = command[command.index("--backend-launcher-json") + 1]
    assert json.loads(encoded) == launcher


def test_keymaker_geometry_only_collects_final_matrix_gfn2_mayer(tmp_path, monkeypatch):
    from matrix_gui import keymaker_exploitation

    request = _write_request(
        tmp_path,
        program="xtb",
        xtb_model="GFN-xTB",
        optimizer="link",
        coordinate_system="sycart",
        method="GFN2-xTB",
    )
    result_path = tmp_path / "result.json"
    payload = json.loads(request.read_text(encoding="utf-8"))
    payload["expected_result"] = str(result_path)
    request.write_text(json.dumps(payload), encoding="utf-8")

    def fake_run(command, **_kwargs):
        command = tuple(str(value) for value in command)
        optimized = Path(command[command.index("--optimized-xyzin") + 1])
        optimized.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
        run_dir = Path(command[command.index("--run-dir") + 1])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "optimizer_summary.json").write_text(
            '{"optimization_steps": 1}\n', encoding="utf-8"
        )
        (run_dir / "gfn2_scaling_observables.json").write_text(
            '{"schema":"matrix.gfn2.scaling_observables.v1",'
            '"charges_electron":[-0.4,0.2,0.2],"mayer_bond_orders":[]}\n',
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(keymaker_exploitation, "matrix_command", lambda: ("matrix",))
    monkeypatch.setattr(keymaker_exploitation.subprocess, "run", fake_run)

    assert keymaker_exploitation.run_exploitation(request) == 0
    result = json.loads(result_path.read_text(encoding="utf-8"))
    roles = [item["role"] for item in result["outputs"]]
    assert roles.count("scaling_observables") == 1


@pytest.mark.parametrize(
    ("mode", "expected_seed"),
    ((None, True), ("optimizer_default", False)),
)
def test_link_execution_preserves_default_seed_but_allows_override(
    tmp_path, monkeypatch, mode, expected_seed
):
    from matrix_gui import keymaker_exploitation

    options = {
        "program": "gdv",
        "optimizer": "link",
        "coordinate_system": "cartesian",
        "method": "PBE0",
        "basis": "def2-SVP",
        "cpu_cores": 1,
        "memory_gb": 1,
        "line_search_reductions": 2,
        "initial_hessian_model": "almloef",
        "hessian_update": "bfgs_bofill",
        "enable_gdiis": False,
        "gdiis_start": 4,
        "gdiis_history": 5,
        "trust_radius": 0.15,
        "max_trust_radius": 0.25,
        "backtransform_method": "geodesic",
    }
    if mode is not None:
        options["initial_hessian_mode"] = mode
    request = _write_request(tmp_path, **options)
    payload = json.loads(request.read_text(encoding="utf-8"))
    payload["expected_result"] = str(tmp_path / "result.json")
    request.write_text(json.dumps(payload), encoding="utf-8")
    calls = []

    def fake_run(command, **_kwargs):
        command = tuple(str(value) for value in command)
        calls.append(command)
        optimized = Path(command[command.index("--optimized-xyzin") + 1])
        optimized.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
        run_dir = Path(command[command.index("--run-dir") + 1])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "optimizer_summary.json").write_text(
            '{"optimization_steps": 2}\n', encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(keymaker_exploitation, "matrix_command", lambda: ("matrix",))
    monkeypatch.setattr(keymaker_exploitation.subprocess, "run", fake_run)

    assert keymaker_exploitation.run_exploitation(request) == 0
    command = calls[0]
    assert command[command.index("--line-search-reductions") + 1] == "2"
    assert command[command.index("--initial-hessian-model") + 1] == "almloef"
    assert command[command.index("--hessian-update") + 1] == "bfgs_bofill"
    assert command[command.index("--gdiis-start") + 1] == "4"
    assert command[command.index("--gdiis-history") + 1] == "5"
    assert command[command.index("--trust-radius") + 1] == "0.15"
    assert command[command.index("--max-trust-radius") + 1] == "0.25"
    assert command[command.index("--backtransform-method") + 1] == "geodesic"
    assert "--no-gdiis" in command
    assert ("--initial-hessian-seed-backend" in command) is expected_seed
    if expected_seed:
        assert command[command.index("--initial-hessian-seed-backend") + 1] == "matrix-gfn2"
        assert command[command.index("--initial-hessian-seed-method") + 1] == "MATRIX-GFN2"
        assert "--initial-hessian-seed-basis" not in command


def test_native_optimizer_rejects_link_line_search_option(tmp_path):
    with pytest.raises(ValueError, match="available only with LINK"):
        prepare_exploitation_input(
            _write_request(
                tmp_path,
                optimizer="native",
                line_search_reductions=1,
            )
        )


def test_keymaker_routes_native_gfnff_through_link_with_architect_model(
    tmp_path, monkeypatch
):
    from matrix_gui import keymaker_exploitation

    force_field = tmp_path / "architect-gfnff.json"
    force_field.write_text(
        '{"gfnff_migration":{"schema":"matrix.architect.gfnff_migration.v1",'
        '"calculator_ready":true,"missing_term_families":[]}}\n'
    )
    request = _write_request(
        tmp_path,
        program="gfnff",
        optimizer="link",
        coordinate_system="cartesian",
        force_field=str(force_field),
    )
    payload = json.loads(request.read_text(encoding="utf-8"))
    payload["expected_result"] = str(tmp_path / "result.json")
    request.write_text(json.dumps(payload), encoding="utf-8")
    calls = []

    def fake_run(command, **_kwargs):
        command = tuple(str(value) for value in command)
        calls.append(command)
        optimized = Path(command[command.index("--optimized-xyzin") + 1])
        optimized.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
        run_dir = Path(command[command.index("--run-dir") + 1])
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "optimizer_summary.json").write_text(
            '{"optimization_steps": 1}\n', encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(keymaker_exploitation, "matrix_command", lambda: ("matrix",))
    monkeypatch.setattr(keymaker_exploitation.subprocess, "run", fake_run)

    assert keymaker_exploitation.run_exploitation(request) == 0
    command = calls[0]
    assert command[command.index("--backend") + 1] == "gfnff"
    assert Path(command[command.index("--force-field") + 1]) == force_field
