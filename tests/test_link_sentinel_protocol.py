from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "tools" / "link_sentinel_v1"
MOCK_SENTINEL = KIT / "mock_sentinel.py"
MOCK_LINK = KIT / "mock_link.py"

pytestmark = pytest.mark.usefixtures("authorized_test_calculation_parent")


def _water_xyzin(tmp_path: Path) -> Path:
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "water.xyz"
    xyzin = tmp_path / "water.xyzin"
    xyz.write_text(
        "3\nwater LINK-SENTINEL test\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.000000 0.000000 0.970000\n"
        "H 0.930000 0.000000 -0.250000\n",
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=False)
    return xyzin


def _driver_command(*options: str) -> str:
    suffix = " ".join(options)
    executable = shlex.quote(sys.executable)
    sentinel = shlex.quote(str(MOCK_SENTINEL))
    return f"{executable} {sentinel} {{request}} {{response}} {suffix}".strip()


@pytest.mark.parametrize("mode", ("scan-1d", "scan-2d", "partial", "batch", "restart"))
def test_standalone_collaborator_kit_modes(tmp_path, mode):
    command = [
        sys.executable,
        str(MOCK_LINK),
        "--run-dir",
        str(tmp_path / mode),
        "--sentinel-command",
        _driver_command("--mode", mode),
    ]
    completed = subprocess.run(command, check=False, text=True, capture_output=True)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "conformant completion" in completed.stdout


def test_link_sentinel_real_cycle_batch_and_checkpoint(tmp_path):
    from matrix_link import run_external_driver_loop

    xyzin = _water_xyzin(tmp_path)
    run_dir = tmp_path / "run"
    result = run_external_driver_loop(
        xyzin,
        run_dir=run_dir,
        driver_command=_driver_command("--mode", "scan-2d", "--driver-owned"),
        initial_evaluation_owner="driver",
        batch_workers=4,
    )
    request = json.loads(
        (run_dir / "cycle_0001" / "request.json").read_text(encoding="utf-8")
    )
    checkpoint = json.loads(
        (run_dir / "link_sentinel_checkpoint.json").read_text(encoding="utf-8")
    )

    assert result.status == "complete"
    assert result.point_count == 5
    assert len(request["points"]) == 4
    assert all(point["properties"]["energy_hartree"] is None for point in request["points"])
    assert checkpoint["status"] == "complete"
    assert checkpoint["completed_point_count"] == 5
    assert request["coordinate_contract_sha256"]
    assert request["coordinate_contract"]["pes_exploration"] == {
        "mode": "PES_EXPLORATION",
        "pointwise_cartesian_symmetrization": True,
        "pointwise_oracle_symmetry": True,
        "retained_group": "C1",
        "separate_exocyclic_torsions": True,
        "sonic_symmetry": "C1_UNSYMMETRIZED",
    }
    assert all(point["point_symmetry"]["point_group"] for point in request["points"])


def test_independent_candidate_policy_skips_pointwise_symmetry(tmp_path):
    from matrix_link import run_external_driver_loop

    xyzin = _water_xyzin(tmp_path)
    run_dir = tmp_path / "independent"
    result = run_external_driver_loop(
        xyzin,
        run_dir=run_dir,
        driver_command=_driver_command("--mode", "scan-2d", "--driver-owned"),
        initial_evaluation_owner="driver",
        batch_workers=2,
        independent_candidates=True,
    )
    request = json.loads(
        (run_dir / "cycle_0001" / "request.json").read_text(encoding="utf-8")
    )
    exploration = request["coordinate_contract"]["pes_exploration"]

    assert result.status == "complete"
    assert exploration["retained_group"] == "C1"
    assert exploration["pointwise_oracle_symmetry"] is False
    assert exploration["pointwise_cartesian_symmetrization"] is False


def test_sentinel_selects_an_advertised_link_calculator_profile(tmp_path):
    from matrix_link import run_external_driver_loop

    xyzin = _water_xyzin(tmp_path)
    evaluator = (
        ROOT
        / "packages"
            / "matrix-link"
        / "examples"
        / "link_sentinel"
        / "water_2d"
        / "analytic_pes.py"
    )
    engine = (
        f"{shlex.quote(sys.executable)} {shlex.quote(str(evaluator))} "
        "{xyz} {result} {index}"
    )
    result = run_external_driver_loop(
        xyzin,
        run_dir=tmp_path / "calculator-profile",
        driver_command=_driver_command(
            "--mode", "partial", "--calculator-id", "analytic"
        ),
        engine_command=engine,
        calculator_engine_commands={"analytic": engine},
    )

    assert result.status == "complete"
    assert result.point_count == 2


def test_link_rejects_an_unadvertised_calculator_before_next_cycle(tmp_path):
    from matrix_link import run_external_driver_loop
    from matrix_link.sentinel_protocol import ProtocolValidationError

    xyzin = _water_xyzin(tmp_path)
    evaluator = (
        ROOT
        / "packages"
            / "matrix-link"
        / "examples"
        / "link_sentinel"
        / "water_2d"
        / "analytic_pes.py"
    )
    engine = (
        f"{shlex.quote(sys.executable)} {shlex.quote(str(evaluator))} "
        "{xyz} {result} {index}"
    )
    with pytest.raises(ProtocolValidationError, match="unadvertised calculator_id"):
        run_external_driver_loop(
            xyzin,
            run_dir=tmp_path / "forbidden-calculator",
            driver_command=_driver_command("--calculator-id", "shell-from-wire"),
            engine_command=engine,
        )


def test_link_sentinel_restart_after_deterministic_interruption(tmp_path):
    from matrix_link import run_external_driver_loop

    xyzin = _water_xyzin(tmp_path)
    run_dir = tmp_path / "restart"
    command = _driver_command(
        "--mode", "restart", "--driver-owned", "--fail-once"
    )
    with pytest.raises(RuntimeError, match="failed in cycle 0"):
        run_external_driver_loop(
            xyzin,
            run_dir=run_dir,
            driver_command=command,
            initial_evaluation_owner="driver",
        )
    failure = json.loads((run_dir / "last_error.json").read_text(encoding="utf-8"))

    result = run_external_driver_loop(
        xyzin,
        run_dir=run_dir,
        driver_command=command,
        initial_evaluation_owner="driver",
        resume=True,
    )

    assert failure["status"] == "error"
    assert result.status == "complete"
    assert result.point_count == 4


def test_link_sentinel_timeout_is_persisted_as_retryable(tmp_path):
    from matrix_link import run_external_driver_loop

    xyzin = _water_xyzin(tmp_path)
    run_dir = tmp_path / "timeout"
    with pytest.raises(subprocess.TimeoutExpired):
        run_external_driver_loop(
            xyzin,
            run_dir=run_dir,
            driver_command=_driver_command("--sleep", "1", "--driver-owned"),
            initial_evaluation_owner="driver",
            timeout=0.05,
        )
    failure = json.loads((run_dir / "last_error.json").read_text(encoding="utf-8"))

    assert failure["retryable"] is True
    assert failure["cycle"] == 0


def test_link_rejects_missing_requested_gradient_and_hessian(tmp_path):
    from matrix_link import run_external_driver_loop

    xyzin = _water_xyzin(tmp_path)
    run_dir = tmp_path / "missing-derivatives"
    with pytest.raises(ValueError, match="missing requested properties: gradient, hessian"):
        run_external_driver_loop(
            xyzin,
            run_dir=run_dir,
            driver_command=_driver_command("--driver-owned"),
            initial_evaluation_owner="driver",
            initial_properties=("energy", "gradient", "hessian"),
        )
    failure = json.loads((run_dir / "last_error.json").read_text(encoding="utf-8"))

    assert failure["error_type"] == "ValueError"


def test_protocol_validator_rejects_mismatched_transaction():
    from matrix_link.sentinel_protocol import validate_response

    with pytest.raises(ValueError, match="transaction_id"):
        validate_response(
            {
                "schema": "matrix.link.sentinel.response.v1",
                "protocol_version": "1.0",
                "run_id": "run",
                "transaction_id": "wrong",
                "cycle": 0,
                "status": "complete",
                "next_points": [],
            },
            request={"run_id": "run", "transaction_id": "right", "cycle": 0},
        )


def test_collaborator_bundle_contains_spec_schemas_examples_and_tools(tmp_path):
    destination = tmp_path / "kit"
    completed = subprocess.run(
        [sys.executable, str(KIT / "make_bundle.py"), str(destination)],
        check=False,
        text=True,
        capture_output=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert (destination / "PROTOCOL.md").is_file()
    schemas = tuple((destination / "schemas").glob("*.schema.json"))
    assert len(schemas) == 5
    assert (destination / "schemas" / "delta_ml_record_v1.schema.json").is_file()
    assert (destination / "schemas" / "remote-job-state-v1.schema.json").is_file()
    assert (destination / "examples" / "active_variables.json").is_file()
    assert (destination / "mock_link.py").is_file()
    assert (destination / "mock_sentinel.py").is_file()
