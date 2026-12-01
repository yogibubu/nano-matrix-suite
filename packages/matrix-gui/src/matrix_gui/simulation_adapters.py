"""Automatic backend selection for KEYMAKER simulation requests.

The GUI never asks users to type an executable command.  A sampler selects its
scientific owner and the owner-specific bridge is resolved from a small,
auditable configuration contract.  The bridge itself remains responsible for
realizing coordinates and energies through LINK/ZAFF.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
from typing import Any, Mapping

from .atomic_io import atomic_json_write


ADAPTER_CONFIG_SCHEMA = "matrix.keymaker.adapter_configuration.v1"


@dataclass(frozen=True)
class SimulationAdapter:
    sampler: str
    owner: str
    package: str
    bridge: str
    command: tuple[str, ...] = ()
    source: str = ""
    available: bool = False
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["command"] = list(self.command)
        return payload


_OWNERS: dict[str, tuple[str, str, str]] = {
    "GENETIC_ALGORITHM": (
        "SENTINEL",
        "matrix_sentinel",
        "matrix-keymaker-sentinel-adapter",
    ),
    "MONTE_CARLO": (
        "SENTINEL",
        "matrix_sentinel",
        "matrix-keymaker-sentinel-adapter",
    ),
    "MOLECULAR_DYNAMICS": (
        "MIFUNE",
        "matrix_mifune",
        "matrix-keymaker-mifune-adapter",
    ),
}


def select_simulation_adapter(
    sampler: str,
    *,
    config_path: Path | str | None = None,
    environment: Mapping[str, str] | None = None,
) -> SimulationAdapter:
    """Resolve the real owner bridge for one sampler without shell parsing."""

    normalized = str(sampler).strip().upper()
    try:
        owner, package, bridge = _OWNERS[normalized]
    except KeyError as exc:
        raise ValueError(f"unsupported KEYMAKER sampler: {sampler}") from exc
    env = os.environ if environment is None else environment
    configured, source = _configured_command(
        owner,
        config_path=config_path,
        environment=env,
    )
    command = configured
    if not command:
        executable = shutil.which(bridge)
        if executable:
            command = (executable,)
            source = "PATH"
        elif package_available := _package_available(package):
            command = (
                sys.executable,
                "-m",
                "matrix_gui.simulation_owner_dispatch",
                owner.casefold(),
            )
            source = "MATRIX built-in production bridge"
    package_available = _package_available(package)
    if command and package_available:
        return SimulationAdapter(
            normalized,
            owner,
            package,
            bridge,
            command,
            source,
            True,
            f"{owner} selezionato automaticamente ({source}).",
        )
    missing = []
    if not package_available:
        missing.append(f"pacchetto {package}")
    if not command:
        missing.append(f"bridge {bridge}")
    return SimulationAdapter(
        normalized,
        owner,
        package,
        bridge,
        (),
        source,
        False,
        (
            f"{owner} è il backend corretto, ma manca "
            + " e ".join(missing)
            + ". Configura il bridge una sola volta in "
            "~/.config/MATRIX/adapters.json o tramite "
            f"MATRIX_KEYMAKER_{owner}_ADAPTER."
        ),
    )


def adapter_command_for_request(
    request: Path | str,
    *,
    config_path: Path | str | None = None,
) -> tuple[SimulationAdapter, tuple[str, ...]]:
    payload = json.loads(Path(request).read_text(encoding="utf-8"))
    if payload.get("schema") != "matrix.keymaker.simulation_request.v1":
        raise ValueError("unsupported KEYMAKER simulation request")
    adapter = select_simulation_adapter(
        str(payload.get("sampler", "")),
        config_path=config_path,
    )
    if not adapter.available:
        raise RuntimeError(adapter.message)
    return adapter, adapter.command


def write_adapter_plan(
    request: Path | str,
    adapter: SimulationAdapter,
) -> Path:
    target = Path(request).resolve().parent / "adapter-plan.json"
    payload = {
        "schema": "matrix.keymaker.adapter_plan.v1",
        "request": str(Path(request).resolve()),
        "adapter": adapter.to_dict(),
        "energy_and_geometry_owner": "LINK/ZAFF",
        "synthetic_results_allowed": False,
    }
    atomic_json_write(target, payload)
    return target


def _configured_command(
    owner: str,
    *,
    config_path: Path | str | None,
    environment: Mapping[str, str],
) -> tuple[tuple[str, ...], str]:
    variable = f"MATRIX_KEYMAKER_{owner}_ADAPTER"
    raw = str(environment.get(variable, "")).strip()
    if raw:
        command = tuple(shlex.split(raw))
        if not command:
            raise ValueError(f"{variable} does not contain an executable command")
        return command, variable
    path = (
        Path(config_path).expanduser()
        if config_path is not None
        else Path.home() / ".config" / "MATRIX" / "adapters.json"
    )
    if not path.is_file():
        return (), ""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != ADAPTER_CONFIG_SCHEMA:
        raise ValueError(f"unsupported adapter configuration: {path}")
    commands = payload.get("commands", {})
    raw_command = commands.get(owner) if isinstance(commands, Mapping) else None
    if not isinstance(raw_command, list) or not raw_command:
        return (), ""
    command = tuple(str(value) for value in raw_command)
    if any(not value for value in command):
        raise ValueError(f"invalid {owner} adapter command in {path}")
    return command, str(path)


def _package_available(name: str) -> bool:
    try:
        __import__(name)
    except ImportError:
        return False
    return True


__all__ = [
    "ADAPTER_CONFIG_SCHEMA",
    "SimulationAdapter",
    "adapter_command_for_request",
    "select_simulation_adapter",
    "write_adapter_plan",
]
