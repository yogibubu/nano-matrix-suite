"""Automatic, persistent molecular preparation for KEYMAKER simulations."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Any, Mapping, Sequence

from ..atomic_io import atomic_json_write

from matrix_chem import read_xyz_atoms_coords


PREPARATION_ADAPTER_VARIABLE = "MATRIX_KEYMAKER_PREPARATION_ADAPTER"
PREPARATION_RESULT_SCHEMA = "matrix.keymaker.cm5_mayer.v1"


def start_preparation(request_path: Path | str) -> dict[str, Any]:
    """Start a pending L0 + population request without blocking KEYMAKER."""

    path = Path(request_path).expanduser().resolve()
    request = _read_request(path)
    if request.get("status") == "complete":
        return validate_preparation(path)
    command, source = preparation_command()
    execution = dict(request.get("execution", {}))
    if not command:
        execution.update(
            {
                "status": "waiting-for-adapter",
                "message": (
                    "preparazione automatica pronta; configura "
                    f"{PREPARATION_ADAPTER_VARIABLE}"
                ),
                "updated_at_utc": _now(),
            }
        )
        request["execution"] = execution
        _write_json(path, request)
        return execution
    log = path.parent / "preparation.log"
    environment = os.environ.copy()
    environment["MATRIX_MOLECULE_PREPARATION_REQUEST"] = str(path)
    with log.open("ab") as stream:
        process = subprocess.Popen(
            (*command, str(path)),
            cwd=path.parent,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    execution.update(
        {
            "status": "running",
            "pid": process.pid,
            "command": list(command),
            "source": source,
            "log": str(log),
            "started_at_utc": _now(),
            "updated_at_utc": _now(),
        }
    )
    request["execution"] = execution
    _write_json(path, request)
    return execution


def recover_preparation(request_path: Path | str) -> dict[str, Any]:
    """Reconcile an adapter process and strictly validate completed products."""

    path = Path(request_path).expanduser().resolve()
    request = _read_request(path)
    if request.get("status") == "complete":
        return validate_preparation(path)
    execution = dict(request.get("execution", {}))
    if execution.get("status") == "running":
        pid = int(execution.get("pid", 0) or 0)
        if pid > 0 and _pid_alive(pid):
            return execution
        execution.update(
            {
                "status": "failed",
                "message": (
                    "l'adapter di preparazione è terminato senza pubblicare "
                    "geometria L0 e osservabili CM5/Mayer completi"
                ),
                "updated_at_utc": _now(),
            }
        )
        request["execution"] = execution
        request["status"] = "failed"
        _write_json(path, request)
    return execution


def validate_preparation(request_path: Path | str) -> dict[str, Any]:
    """Validate geometry, paired populations and optional fragment assembly."""

    path = Path(request_path).expanduser().resolve()
    request = _read_request(path)
    geometry = Path(
        str(request.get("optimized_geometry") or request.get("geometry") or "")
    ).expanduser()
    observables = Path(
        str(request.get("observables") or request.get("output") or "")
    ).expanduser()
    if not geometry.is_file() or not observables.is_file():
        raise ValueError("completed preparation lacks geometry or CM5/Mayer artifact")
    atoms, coordinates, _comment = read_xyz_atoms_coords(geometry)
    if coordinates.shape != (len(atoms), 3):
        raise ValueError("prepared geometry has an invalid atom contract")
    population = json.loads(observables.read_text(encoding="utf-8"))
    if population.get("schema") != PREPARATION_RESULT_SCHEMA:
        raise ValueError("unsupported CM5/Mayer preparation result")
    charges = population.get("cm5_charges_e", [])
    bonds = population.get("mayer_bond_orders", [])
    if len(charges) != len(atoms):
        raise ValueError("CM5 result must contain one charge for every atom")
    if any(
        not isinstance(item, Sequence)
        or len(item) != 3
        or min(int(item[0]), int(item[1])) < 0
        or max(int(item[0]), int(item[1])) >= len(atoms)
        for item in bonds
    ):
        raise ValueError("Mayer bond-order indices are invalid")
    fragmentation = request.get("fragmentation", {})
    if (
        isinstance(fragmentation, Mapping)
        and fragmentation.get("decision") == "required-after-oracle-topology"
        and fragmentation.get("status") != "assembled-and-validated"
    ):
        raise ValueError("large-molecule fragment populations were not assembled")
    execution = dict(request.get("execution", {}))
    execution.update(
        {
            "status": "complete",
            "validated": True,
            "atom_count": len(atoms),
            "cm5_count": len(charges),
            "mayer_count": len(bonds),
            "updated_at_utc": _now(),
        }
    )
    request["status"] = "complete"
    request["optimized_geometry"] = str(geometry.resolve())
    request["observables"] = str(observables.resolve())
    request["execution"] = execution
    _write_json(path, request)
    return execution


def preparation_command(
    environment: Mapping[str, str] | None = None,
) -> tuple[tuple[str, ...], str]:
    env = os.environ if environment is None else environment
    raw = str(env.get(PREPARATION_ADAPTER_VARIABLE, "")).strip()
    if raw:
        command = tuple(shlex.split(raw))
        if not command:
            raise ValueError("empty molecular preparation adapter command")
        return command, PREPARATION_ADAPTER_VARIABLE
    executable = shutil.which("matrix-keymaker-preparation-adapter")
    return ((executable,), "PATH") if executable else ((), "")


def _read_request(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "matrix.keymaker.molecule_preparation.v1":
        raise ValueError("unsupported molecular preparation request")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_json_write(path, payload)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = [
    "PREPARATION_ADAPTER_VARIABLE",
    "preparation_command",
    "recover_preparation",
    "start_preparation",
    "validate_preparation",
]
