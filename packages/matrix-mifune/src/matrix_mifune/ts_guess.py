"""Build transition-state guesses from detected connectivity events."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .events import BondOrderEvent


@dataclass(frozen=True)
class TransitionStateGuess:
    """Cartesian TS seed and its normalized reaction mode."""

    coordinates_bohr: np.ndarray
    mode_cartesian: np.ndarray
    event: BondOrderEvent

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates_bohr, dtype=float)
        mode = np.asarray(self.mode_cartesian, dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3 or mode.shape != coordinates.shape:
            raise ValueError("TS guess coordinates and mode must have shape (atoms, 3)")
        if not np.all(np.isfinite(coordinates)) or not np.all(np.isfinite(mode)):
            raise ValueError("TS guess arrays must be finite")
        norm = float(np.linalg.norm(mode))
        if norm <= 1.0e-12:
            raise ValueError("TS reaction mode cannot be zero")
        object.__setattr__(self, "coordinates_bohr", coordinates.copy())
        object.__setattr__(self, "mode_cartesian", mode / norm)


def build_transition_state_guess(
    reactant_coordinates_bohr: np.ndarray,
    event_coordinates_bohr: np.ndarray,
    event: BondOrderEvent,
) -> TransitionStateGuess:
    """Construct a TS seed from the reactant/event displacement.

    The event frame is retained as the geometry because it contains the
    sampled electronic structure; the normalized displacement from reactant
    to event is supplied as LINK's initial transition mode.
    """

    reactant = np.asarray(reactant_coordinates_bohr, dtype=float)
    sampled = np.asarray(event_coordinates_bohr, dtype=float)
    if reactant.shape != sampled.shape:
        raise ValueError("reactant and event coordinates have different shapes")
    return TransitionStateGuess(sampled, sampled - reactant, event)


def write_transition_state_guess(
    path: str | Path,
    atoms: Sequence[str],
    guess: TransitionStateGuess,
    *,
    coordinate_unit: str = "bohr",
) -> Path:
    """Write a conventional XYZ seed and a sidecar reaction mode."""

    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if len(atoms) != len(guess.coordinates_bohr):
        raise ValueError("atom labels and TS guess have different sizes")
    scale = 0.529177210903 if coordinate_unit.casefold() == "angstrom" else 1.0
    if coordinate_unit.casefold() not in {"bohr", "angstrom"}:
        raise ValueError("coordinate_unit must be bohr or angstrom")
    coordinates = guess.coordinates_bohr * scale
    lines = [str(len(atoms)), f"MIFUNE TS guess {guess.event.signature}"]
    lines.extend(
        f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
        for atom, xyz in zip(atoms, coordinates, strict=True)
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.save(target.with_suffix(target.suffix + ".mode.npy"), guess.mode_cartesian)
    return target


def build_bbfs_window_guesses(
    reactant_coordinates_bohr: np.ndarray,
    trajectory_coordinates_bohr: np.ndarray,
    event: BondOrderEvent,
    *,
    sample_interval_fs: float,
    window_fs: float = 20.0,
    count: int = 3,
) -> tuple[TransitionStateGuess, ...]:
    """Build one or three guesses from the BBFS event window."""

    frames = np.asarray(trajectory_coordinates_bohr, dtype=float)
    if frames.ndim != 3 or frames.shape[1:] != np.asarray(reactant_coordinates_bohr).shape:
        raise ValueError("trajectory and reactant coordinates have incompatible shapes")
    if count not in {1, 3} or sample_interval_fs <= 0.0 or window_fs <= 0.0:
        raise ValueError("BBFS guesses require count 1 or 3 and positive time intervals")
    half = max(1, int(round(window_fs / sample_interval_fs / 2.0)))
    center = min(max(int(event.step), 0), len(frames) - 1)
    indices = [center] if count == 1 else [max(0, center - half), center, min(len(frames) - 1, center + half)]
    return tuple(build_transition_state_guess(reactant_coordinates_bohr, frames[index], BondOrderEvent(index, event.broken, event.formed, event.signature)) for index in indices)


def build_path_midpoint_guess(
    trajectory_coordinates_bohr: np.ndarray,
    event: BondOrderEvent,
    *,
    sample_interval_fs: float,
    window_fs: float = 20.0,
) -> TransitionStateGuess:
    """Build a TS seed from the BBFS before/after path direction."""

    frames = np.asarray(trajectory_coordinates_bohr, dtype=float)
    half = max(1, int(round(window_fs / sample_interval_fs / 2.0)))
    center = min(max(int(event.step), half), len(frames) - half - 1)
    before, after = frames[center - half], frames[center + half]
    midpoint = 0.5 * (before + after)
    return TransitionStateGuess(midpoint, after - before, BondOrderEvent(center, event.broken, event.formed, event.signature))


def refine_saddle_guess(
    session: object,
    guess: TransitionStateGuess,
    *,
    displacements_bohr: Sequence[float] = (-0.30, -0.15, 0.0, 0.15, 0.30),
) -> TransitionStateGuess:
    """Select the highest-energy point on a short path-mode scan."""

    mode = np.asarray(guess.mode_cartesian, dtype=float)
    reference = np.asarray(guess.coordinates_bohr, dtype=float)
    energies: list[tuple[float, float, np.ndarray]] = []
    for displacement in displacements_bohr:
        coordinates = reference + float(displacement) * mode
        result = session.evaluate(coordinates * 0.529177210903)
        energies.append((float(result.energy_hartree), float(displacement), coordinates))
    _, displacement, coordinates = max(energies, key=lambda item: item[0])
    return TransitionStateGuess(coordinates, mode, guess.event)


def build_bond_reaction_mode_guess(
    coordinates_bohr: np.ndarray,
    event: BondOrderEvent,
) -> TransitionStateGuess:
    """Build a mode directly from BBFS broken/formed atom pairs."""

    coordinates = np.asarray(coordinates_bohr, dtype=float)
    mode = np.zeros_like(coordinates)
    for left, right in event.broken:
        vector = coordinates[right] - coordinates[left]
        norm = np.linalg.norm(vector)
        if norm > 1.0e-10:
            unit = vector / norm
            mode[left] -= unit
            mode[right] += unit
    for left, right in event.formed:
        vector = coordinates[right] - coordinates[left]
        norm = np.linalg.norm(vector)
        if norm > 1.0e-10:
            unit = vector / norm
            mode[left] += unit
            mode[right] -= unit
    if np.linalg.norm(mode) <= 1.0e-10:
        raise ValueError("BBFS event does not define a non-zero bond reaction mode")
    return TransitionStateGuess(coordinates, mode, event)


__all__ = ["TransitionStateGuess", "build_bbfs_window_guesses", "build_bond_reaction_mode_guess", "build_path_midpoint_guess", "build_transition_state_guess", "refine_saddle_guess", "write_transition_state_guess"]
