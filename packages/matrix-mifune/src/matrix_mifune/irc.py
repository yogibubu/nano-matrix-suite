"""Guarded IRC launch for validated LINK transition states."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

from .ts_validation import validate_transition_state_summary


@dataclass(frozen=True)
class IRCResult:
    run_dir: Path
    return_code: int
    stdout: str
    stderr: str

    @property
    def verified(self) -> bool:
        return "irc" in self.stdout.lower() and self.return_code == 0


def run_validated_irc(
    summary_path: str | Path,
    xyz_path: str | Path,
    run_dir: str | Path,
    *,
    matrix_command: str = "matrix",
    irc_max_steps: int = 200,
    irc_step_size: float = 0.1,
    timeout_seconds: float | None = None,
) -> IRCResult:
    """Run LINK IRC only when the input summary is a converged first-order TS."""

    validation = validate_transition_state_summary(summary_path)
    if not validation.converged or not validation.first_order_saddle:
        raise ValueError(
            f"IRC requires a converged first-order TS; got {validation.status}"
        )
    xyz = Path(xyz_path).expanduser().resolve()
    root = Path(run_dir).expanduser().resolve()
    if not xyz.is_file():
        raise FileNotFoundError(xyz)
    if int(irc_max_steps) <= 0 or float(irc_step_size) <= 0.0:
        raise ValueError("IRC step count and step size must be positive")
    root.mkdir(parents=True, exist_ok=True)
    command = [
        matrix_command, "link", "optimize", str(xyz),
        "--run-dir", str(root), "--coordinate-kind", "cartesian",
        "--backend", "matrix-gfn2", "--method", "MATRIX-GFN2",
        "--charge", "0", "--multiplicity", "1",
        "--stationary-point", "transition-state", "--transition-mode", "0",
        "--initial-hessian-model", "gfn2_xtb", "--irc-max-steps", str(int(irc_max_steps)),
        "--irc-step-size", str(float(irc_step_size)),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=timeout_seconds)
    return IRCResult(root, completed.returncode, completed.stdout, completed.stderr)


__all__ = ["IRCResult", "run_validated_irc"]
