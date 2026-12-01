"""TURBOMOLE adapters used by LINK point evaluations."""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
from pathlib import Path
import re
import subprocess
from typing import Sequence

import numpy as np


BOHR_TO_ANGSTROM = 0.52917721092
ANGSTROM_TO_BOHR = 1.0 / BOHR_TO_ANGSTROM


@dataclass(frozen=True)
class TurbomolePointResult:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray | None


def write_turbomole_control(
    path: Path | str,
    atoms: Sequence[str],
    coordinates_angstrom: Sequence[Sequence[float]],
    *,
    template: Path | str,
) -> Path:
    """Copy a validated TURBOMOLE control template with a new $coord block."""
    source = Path(template).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"TURBOMOLE control template does not exist: {source}")
    text = source.read_text(encoding="utf-8")
    match = re.search(r"(?ims)^\$coord\s*$.*?(?=^\$[A-Za-z]|\Z)", text)
    if match is None:
        raise ValueError("TURBOMOLE control template has no $coord section")
    coord_lines = ["$coord"]
    for atom, xyz in zip(atoms, coordinates_angstrom, strict=True):
        values = np.asarray(xyz, dtype=float) * ANGSTROM_TO_BOHR
        coord_lines.append(
            f"{values[0]: .14f} {values[1]: .14f} {values[2]: .14f} {str(atom).lower()}"
        )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text[: match.start()] + "\n".join(coord_lines) + "\n" + text[match.end() :], encoding="utf-8")
    return output


def run_turbomole_job(
    workdir: Path | str,
    *,
    control: Path | str = "control",
    turbodir: Path | str | None = None,
    timeout: float | None = None,
) -> TurbomolePointResult:
    """Run ``ridft`` followed by ``rdgrad`` and parse the canonical ``grad``."""
    root = Path(workdir).resolve()
    environment = dict(os.environ)
    if turbodir is not None:
        environment["TURBODIR"] = str(Path(turbodir).expanduser().resolve())
    td = environment.get("TURBODIR", "")
    if not td:
        raise RuntimeError("TURBOMOLE backend requires TURBODIR")
    config = Path(td) / "Config_turbo_env"
    if not config.is_file():
        raise FileNotFoundError(f"TURBOMOLE Config_turbo_env not found: {config}")
    architecture = platform.machine().casefold()
    platform_bins = {
        "arm64": "arm-apple-darwin",
        "aarch64": "arm-apple-darwin",
        "x86_64": "x86_64-unknown-linux-gnu",
        "amd64": "x86_64-unknown-linux-gnu",
    }
    bin_dir = Path(td) / "bin" / platform_bins.get(architecture, architecture)
    if not bin_dir.is_dir():
        raise FileNotFoundError(
            f"TURBOMOLE binary directory not found for {architecture}: {bin_dir}"
        )
    environment["PATH"] = f"{td}/scripts:{bin_dir}:" + environment.get("PATH", "")
    for executable in ("ridft", "rdgrad"):
        completed = subprocess.run(
            [executable], cwd=root, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=timeout, check=False,
        )
        (root / f"{executable}.out").write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(f"TURBOMOLE {executable} failed in {root}")
    return read_turbomole_gradient(root / "grad")


def run_turbomole_ricc2_job(
    workdir: Path | str,
    *,
    control: Path | str = "control",
    turbodir: Path | str | None = None,
    method: str = "cc2",
    timeout: float | None = None,
) -> TurbomolePointResult:
    """Run a RI-CC2/ADC(2)-family TURBOMOLE point.

    The ``control`` file remains authoritative: it must contain the desired
    ``$ricc2`` and (when derivatives are requested) ``$response`` or
    ``$excitations`` options. DFT inputs use ``ridft``; other references use
    ``dscf`` before invoking ``ricc2``.
    """
    normalized_method = str(method).strip().casefold().replace(" ", "")
    if any(token in normalized_method for token in ("ccsdf12", "ccsd(t)", "ccsdt", "pnoccsd")):
        raise ValueError(
            "TURBOMOLE ricc2 adapter does not run ccsdf12/CCSD(T)/PNO-CCSD(T); "
            "use the Molpro, MRCC, or ORCA backend"
        )
    root, environment, _ = _turbomole_environment(workdir, turbodir)
    control_path = root / control
    control_text = control_path.read_text(encoding="utf-8")
    if "$ricc2" not in control_text.casefold():
        raise ValueError("TURBOMOLE ricc2 adapter requires a $ricc2 section in control")
    reference = "ridft" if "$dft" in control_text.casefold() else "dscf"
    for executable in (reference, "ricc2"):
        completed = subprocess.run(
            [executable], cwd=root, env=environment, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=timeout, check=False,
        )
        (root / f"{executable}.out").write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(f"TURBOMOLE {executable} failed in {root}")

    gradient_path = root / "gradient"
    if not gradient_path.is_file():
        gradient_path = root / "grad"
    output_path = root / "ricc2.out"
    if gradient_path.is_file():
        return read_turbomole_gradient(gradient_path, fallback_output=output_path)
    return read_turbomole_result(output_path)


def _turbomole_environment(
    workdir: Path | str, turbodir: Path | str | None,
) -> tuple[Path, dict[str, str], Path]:
    root = Path(workdir).resolve()
    environment = dict(os.environ)
    if turbodir is not None:
        environment["TURBODIR"] = str(Path(turbodir).expanduser().resolve())
    td = environment.get("TURBODIR", "")
    if not td:
        raise RuntimeError("TURBOMOLE backend requires TURBODIR")
    config = Path(td) / "Config_turbo_env"
    if not config.is_file():
        raise FileNotFoundError(f"TURBOMOLE Config_turbo_env not found: {config}")
    architecture = platform.machine().casefold()
    platform_bins = {
        "arm64": "arm-apple-darwin",
        "aarch64": "arm-apple-darwin",
        "x86_64": "x86_64-unknown-linux-gnu",
        "amd64": "x86_64-unknown-linux-gnu",
    }
    bin_dir = Path(td) / "bin" / platform_bins.get(architecture, architecture)
    if not bin_dir.is_dir():
        raise FileNotFoundError(
            f"TURBOMOLE binary directory not found for {architecture}: {bin_dir}"
        )
    environment["PATH"] = f"{td}/scripts:{bin_dir}:" + environment.get("PATH", "")
    return root, environment, bin_dir


def read_turbomole_result(
    path: Path | str, *, fallback_output: Path | str | None = None,
) -> TurbomolePointResult:
    text = Path(path).read_text(encoding="utf-8")
    energy_match = re.search(
        r"(?:SCF energy|(?:Final\s+)?(?:MP2|CC2|ADC\(2\)|CIS\(D[^)]*\))\s+energy|"
        r"(?:Final\s+)?total energy|total energy)"
        r"\s*[:=]\s*([-+0-9.DEd e]+)", text, re.I,
    )
    if energy_match is None:
        if fallback_output is not None:
            return read_turbomole_result(fallback_output)
        raise ValueError(f"TURBOMOLE result has no recognizable total energy: {path}")
    energy = float(energy_match.group(1).replace("D", "E").replace("d", "e"))
    lines = text.splitlines()
    marker = next((i for i, line in enumerate(lines) if line.strip().lower().startswith("$grad")), None)
    if marker is None:
        return TurbomolePointResult(energy, None)
    values: list[float] = []
    for line in lines[marker + 1 :]:
        if line.strip().lower().startswith("$end"):
            break
        tokens = line.replace("D", "E").replace("d", "e").split()
        if len(tokens) == 3:
            try:
                values.extend(float(token) for token in tokens)
            except ValueError:
                continue
    return TurbomolePointResult(energy, np.asarray(values, dtype=float) if values else None)


def read_turbomole_gradient(
    path: Path | str, *, fallback_output: Path | str | None = None,
) -> TurbomolePointResult:
    """Read a TURBOMOLE ``grad`` or ``gradient`` file."""
    return read_turbomole_result(path, fallback_output=fallback_output)


__all__ = [
    "TurbomolePointResult",
    "read_turbomole_gradient",
    "read_turbomole_result",
    "run_turbomole_job",
    "run_turbomole_ricc2_job",
    "write_turbomole_control",
]
