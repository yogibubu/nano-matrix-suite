"""Launch LINK's resident MATRIX-GFN2 transition-state optimization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess


@dataclass(frozen=True)
class TransitionStateSearchResult:
    run_dir: Path
    return_code: int
    stdout: str
    stderr: str

    @property
    def converged(self) -> bool:
        return "converged: 1" in self.stdout.lower()


def run_link_transition_state_search(
    xyz_path: str | Path,
    run_dir: str | Path,
    *,
    matrix_command: str = "matrix",
    max_steps: int = 120,
    transition_mode: int = 0,
    timeout_seconds: float | None = None,
    backend: str = "matrix-gfn2",
    method: str = "MATRIX-GFN2",
    coordinate_kind: str = "cartesian",
    initial_hessian_model: str = "gfn2_xtb",
    charge: int = 0,
    multiplicity: int = 1,
) -> TransitionStateSearchResult:
    """Run a first-order-saddle search through the resident LINK CLI."""

    xyz = Path(xyz_path).expanduser().resolve()
    root = Path(run_dir).expanduser().resolve()
    if not xyz.is_file():
        raise FileNotFoundError(xyz)
    if int(max_steps) <= 0 or int(transition_mode) < 0:
        raise ValueError("max_steps must be positive and transition_mode non-negative")
    root.mkdir(parents=True, exist_ok=True)
    command = [
        matrix_command,
        "link", "optimize", str(xyz),
        "--run-dir", str(root),
        "--coordinate-kind", str(coordinate_kind),
        "--backend", str(backend),
        "--method", str(method),
        "--symmetry-group", "C1",
        "--charge", str(int(charge)),
        "--multiplicity", str(int(multiplicity)),
        "--stationary-point", "transition-state",
        # LINK's CLI uses one-based public Hessian mode numbers; the Python
        # helper historically exposed zero as the first mode.
        "--transition-mode", str(max(1, int(transition_mode))),
        "--initial-hessian-model", str(initial_hessian_model),
        "--max-steps", str(int(max_steps)),
    ]
    completed = subprocess.run(
        command, capture_output=True, text=True, check=False,
        timeout=timeout_seconds,
    )
    return TransitionStateSearchResult(root, completed.returncode, completed.stdout, completed.stderr)


__all__ = ["TransitionStateSearchResult", "run_link_transition_state_search"]
