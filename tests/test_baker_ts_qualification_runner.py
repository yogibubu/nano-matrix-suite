from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path

from matrix_chem import read_xyz
from matrix_link import load_baker_ts_regression_contract


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/qualification/baker_ts_qualification.py"
CONTRACT = ROOT / "benchmarks/smith/baker_ts/link_final_reference/manifest.json"


def _runner_module():
    spec = importlib.util.spec_from_file_location("baker_ts_qualification_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_baker_ts_runner_accepts_the_complete_mac_studio_assignment() -> None:
    runner = _runner_module()
    mac = runner._parse_cases("all")

    assert mac == runner.ALL_CASE_IDS


def test_baker_ts_runner_builds_the_link_command(tmp_path: Path) -> None:
    runner = _runner_module()
    command = runner._optimization_command(
        case_id=20,
        name="20_hconh3_cation",
        charge=1,
        multiplicity=1,
        run_dir=tmp_path / "20_hconh3_cation",
        executable=None,
        timeout=3600.0,
    )

    assert command[:4] == [runner.sys.executable, "-m", "matrix_cli", "link"]
    assert command[4] == "optimize"
    assert command[command.index("--backend") + 1] == "gdv"
    assert command[command.index("--coordinate-kind") + 1] == "sonic"
    assert command[command.index("--stationary-point") + 1] == "transition-state"
    assert command[command.index("--frozen-chart-case") + 1] == "20"
    assert "--initial-hessian-seed-backend" in command


def test_baker_ts_runner_collects_and_merges_a_complete_reference(tmp_path: Path) -> None:
    runner = _runner_module()
    contract = load_baker_ts_regression_contract(CONTRACT, repository_root=ROOT)
    mac_ids = runner.ALL_CASE_IDS
    run_root = tmp_path / "mac"
    by_id = {int(case["case_id"]): case for case in contract.cases}
    repository_commit = runner._repository_commit()
    for case_id, case in by_id.items():
        host = "mac-studio"
        geometry = read_xyz(CONTRACT.parent / case["link_gdv"]["final_geometry_path"])
        run_dir = run_root / case["name"]
        run_dir.mkdir(parents=True)
        summary = {
            "status": "converged_transition_state",
            "converged": True,
            "optimization_steps": case["link_gdv"]["optimization_steps"],
            "qm_evaluations": case["link_gdv"]["qm_evaluations"],
            "final_energy_hartree": case["link_gdv"]["final_energy_hartree"],
            "final_coordinates_angstrom": geometry.coordinates_angstrom.tolist(),
            "final_hessian_index": 1,
        }
        summary_path = run_dir / "optimizer_summary.json"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        runtime_manifest_path = run_dir / "link_runtime_method_manifest.json"
        runtime_manifest_path.write_text(
            json.dumps({"schema": runner.RUNTIME_METHOD_SCHEMA}), encoding="utf-8"
        )
        command = [
            "python",
            "--backend",
            "gdv",
            "--coordinate-kind",
            "sonic",
            "--stationary-point",
            "transition-state",
            "--max-steps",
            "50",
            "--trust-radius",
            "0.3",
            "--max-trust-radius",
            "0.3",
            "--initial-hessian-seed-backend",
            "gdv",
            "--frozen-chart-case",
            str(case_id),
        ]
        attestation = {
            "schema": runner.RUN_ATTESTATION_SCHEMA,
            "repository_commit": repository_commit,
            "host": host,
            "case_id": case_id,
            "command": command,
            "command_sha256": runner._json_sha256(command),
            "returncode": 0,
            "input_xyzin_sha256": case["input_reference"]["xyzin_sha256"],
            "frozen_chart_manifest_sha256": hashlib.sha256(
                runner.FROZEN_CHART_MANIFEST.read_bytes()
            ).hexdigest(),
            "optimizer_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "runtime_method_manifest_sha256": hashlib.sha256(
                runtime_manifest_path.read_bytes()
            ).hexdigest(),
        }
        (run_dir / "qualification_run.json").write_text(json.dumps(attestation), encoding="utf-8")

    mac_report = tmp_path / "mac.json"
    assert runner.collect_shard(
        run_root=run_root,
        cases=mac_ids,
        host="mac-studio",
        output=mac_report,
    )["passed"]
    merged = runner.merge_shards(
        reports=(mac_report,),
        output=tmp_path / "merged.json",
    )

    assert merged["passed"] is True
    assert merged["passed_cases"] == merged["total_cases"] == 25
    assert merged["total_optimization_steps"] == 241

    tampered_path = run_root / by_id[2]["name"] / "qualification_run.json"
    tampered = json.loads(tampered_path.read_text(encoding="utf-8"))
    tampered["repository_commit"] = "0" * 40
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    rejected = runner.collect_shard(
        run_root=run_root,
        cases=mac_ids,
        host="mac-studio",
        output=tmp_path / "tampered.json",
    )
    assert rejected["passed"] is False
    case_two = next(record for record in rejected["cases"] if record["case_id"] == 2)
    assert case_two["checks"]["attested_repository_commit"] is False


def test_baker_ts_merge_rejects_a_shard_from_another_commit(tmp_path: Path) -> None:
    runner = _runner_module()
    shard = {
        "schema": runner.SHARD_SCHEMA,
        "repository_commit": "0" * 40,
        "contract_sha256": hashlib.sha256(CONTRACT.read_bytes()).hexdigest(),
        "host": "mac-studio",
        "case_ids": list(runner.ALL_CASE_IDS),
        "passed": True,
        "launcher_returncodes": {
            str(case_id): 0 for case_id in runner.ALL_CASE_IDS
        },
        "cases": [],
    }
    report = tmp_path / "foreign.json"
    report.write_text(json.dumps(shard), encoding="utf-8")

    try:
        runner.merge_shards(reports=(report,), output=tmp_path / "merged.json")
    except RuntimeError as exc:
        assert "different repository commit" in str(exc)
    else:
        raise AssertionError("foreign-commit shard was accepted")
