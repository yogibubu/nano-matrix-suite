"""Automatic BBFS -> PM7 fragment relaxation -> PM7 TS-search pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Sequence

import numpy as np

from matrix_chem import read_xyz

from .events import BondOrderEvent, detect_bbfs_events
from .ts_search import TransitionStateSearchResult, run_link_transition_state_search
from .pm7 import GDVPM7Evaluator


@dataclass(frozen=True)
class PM7EventPipelineResult:
    event: BondOrderEvent
    event_xyz: Path
    relaxed_xyz: Path
    relaxation_stdout: str
    ts_search: TransitionStateSearchResult
    report: Path


def run_bbfs_pm7_pipeline(
    trajectory: str | Path,
    source_xyz: str | Path,
    output_dir: str | Path,
    *,
    sample_interval_fs: float,
    window_fs: float = 20.0,
    matrix_command: str = "matrix",
    relaxation_steps: int = 120,
    ts_steps: int = 120,
    timeout_seconds: float | None = None,
    charge: int = 0,
    multiplicity: int = 1,
) -> PM7EventPipelineResult | None:
    """Run the first persistent BBFS event through GDV/PM7 LINK.

    The event frame is treated as the dissociated endpoint, relaxed in SONIC
    coordinates, and then supplied to a first-order saddle search.  No
    kinetic model is introduced; this is the AutoMeKin-style structural
    hand-off only.
    """

    traj = Path(trajectory).expanduser().resolve()
    source = Path(source_xyz).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with np.load(traj, allow_pickle=False) as archive:
        frames = np.asarray(archive["frames_bohr"], dtype=float)
    geometry = read_xyz(source)
    events = detect_bbfs_events(
        frames,
        geometry.atoms,
        sample_interval_fs=float(sample_interval_fs),
        window_fs=float(window_fs),
    )
    if not events:
        return None
    event = events[0]
    event_xyz = root / f"bbfs_event_{event.step:06d}.xyz"
    _write_xyz(event_xyz, geometry.atoms, frames[event.step] * 0.529177210903)
    relaxed_xyz = root / "relaxed_pm7.xyzin"
    relax_dir = root / "relaxation"
    relax_cmd = [
        matrix_command, "link", "optimize", str(event_xyz),
        "--run-dir", str(relax_dir), "--coordinate-kind", "sonic",
        "--backend", "gdv", "--method", "PM7", "--charge", str(charge),
        "--multiplicity", str(multiplicity), "--max-steps", str(int(relaxation_steps)),
        "--symmetry-group", "C1",
        "--optimized-xyzin", str(relaxed_xyz),
    ]
    relaxed = subprocess.run(
        relax_cmd, capture_output=True, text=True, check=False, timeout=timeout_seconds
    )
    if relaxed.returncode != 0 or not relaxed_xyz.is_file():
        raise RuntimeError("GDV/PM7 fragment relaxation failed:\n" + relaxed.stdout + relaxed.stderr)
    # LINK's optimized XY ZIN carries a frozen ORACLE geometry identity for
    # the pre-optimization structure.  Re-perceive the changed geometry for
    # the TS step instead of reusing that stale provenance contract.
    ts_input_xyz = root / "ts_input.xyz"
    relaxed_geometry = read_xyz(relaxed_xyz)
    _write_xyz(ts_input_xyz, relaxed_geometry.atoms, relaxed_geometry.coordinates_angstrom)
    ts = run_link_transition_state_search(
        ts_input_xyz,
        root / "ts_search",
        matrix_command=matrix_command,
        max_steps=ts_steps,
        timeout_seconds=timeout_seconds,
        backend="gdv",
        method="PM7",
        coordinate_kind="sonic",
        initial_hessian_model="lindh_swart_special",
        charge=charge,
        multiplicity=multiplicity,
    )
    report = root / "pm7_event_pipeline.json"
    report.write_text(
        json.dumps(
            {
                "schema": "matrix.mifune.pm7_event_pipeline.v1",
                "event": event.__dict__,
                "event_xyz": str(event_xyz),
                "relaxed_xyz": str(relaxed_xyz),
                "relaxation_return_code": relaxed.returncode,
                "ts_search_return_code": ts.return_code,
                "ts_converged": ts.converged,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    return PM7EventPipelineResult(event, event_xyz, relaxed_xyz, relaxed.stdout, ts, report)


def _write_xyz(path: Path, atoms: Sequence[str], coordinates_angstrom: np.ndarray) -> None:
    coords = np.asarray(coordinates_angstrom, dtype=float)
    lines = [str(len(atoms)), "MIFUNE BBFS event geometry"]
    lines.extend(
        f"{atom} {xyz[0]:.10f} {xyz[1]:.10f} {xyz[2]:.10f}"
        for atom, xyz in zip(atoms, coords, strict=True)
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def scan_reaction_coordinate_pm7(
    trajectory: str | Path,
    source_xyz: str | Path,
    output_dir: str | Path,
    *,
    points: int = 9,
    use_trajectory_path: bool = True,
):
    """Scan the reactant-to-BBFS-event interpolation and launch TS search."""
    if int(points) < 3:
        raise ValueError("reaction-coordinate scan needs at least three points")
    traj = Path(trajectory).expanduser().resolve()
    source = Path(source_xyz).expanduser().resolve()
    root = Path(output_dir).expanduser().resolve(); root.mkdir(parents=True, exist_ok=True)
    with np.load(traj, allow_pickle=False) as archive:
        frames = np.asarray(archive["frames_bohr"], dtype=float)
    geom = read_xyz(source)
    event = detect_bbfs_events(frames, geom.atoms, sample_interval_fs=5/41.341373335182, window_fs=5.0)[0]
    reactant = frames[0]; product = frames[event.step]
    evaluator = GDVPM7Evaluator({"xyzin": str(source), "run_dir": str(root / "points")})
    energies=[]; paths=[]
    path_indices = np.linspace(0, event.step, int(points)).astype(int)
    for i, lam in enumerate(np.linspace(0.0, 1.0, int(points))):
        coords = frames[path_indices[i]] if use_trajectory_path else (1.0-lam)*reactant + lam*product
        ev = evaluator.energy_gradient(coords)
        path = root / f"scan_{i:03d}.xyz"; _write_xyz(path, geom.atoms, coords*0.529177210903)
        energies.append(float(ev.energy_hartree)); paths.append(path)
    maximum = int(np.argmax(energies[1:-1])) + 1
    ts = run_link_transition_state_search(paths[maximum], root / "ts_search", max_steps=120, backend="gdv", method="PM7", coordinate_kind="sonic", initial_hessian_model="lindh_swart_special", timeout_seconds=1800)
    report = root / "reaction_coordinate_scan.json"
    report.write_text(json.dumps({"event":event.__dict__,"energies_hartree":energies,"maximum_index":maximum,"maximum_lambda":maximum/(int(points)-1),"path_source":"trajectory" if use_trajectory_path else "linear_interpolation","ts_return_code":ts.return_code,"ts_converged":ts.converged},indent=2)+"\n")
    return report, ts


__all__ = ["PM7EventPipelineResult", "run_bbfs_pm7_pipeline", "scan_reaction_coordinate_pm7"]
