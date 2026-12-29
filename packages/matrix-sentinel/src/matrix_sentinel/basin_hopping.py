"""Basin-hopping (Monte Carlo minimization) strategy for homogeneous clusters.

Wales and Doye, J. Phys. Chem. A 101, 5111 (1997).  SENTINEL proposes perturbed
Cartesian geometries; the external calculator relaxes each proposal and returns
the minimum energy (``energy_hartree``) together with the relaxed coordinates
(``active_variable_values``).  SENTINEL applies the Metropolis test between
minima and keeps the distinct ones.  Coordinates are in angstrom.
"""

from __future__ import annotations

from typing import Sequence
from numbers import Integral, Real

import numpy as np

from matrix_cypher.structural import conformer_rmsd

from .strategies import BOLTZMANN_HARTREE_PER_KELVIN, PointEvaluation, PointProposal

__all__ = ["BasinHoppingStrategy"]


class BasinHoppingStrategy:
    def __init__(
        self,
        reference: Sequence[float],
        *,
        walkers: int = 1,
        steps: int = 500,
        temperature_hartree: float = 2000.0 * BOLTZMANN_HARTREE_PER_KELVIN,
        nearest_neighbor_angstrom: float = 2.9,
        restart_after: int = 120,
        energy_resolution_hartree: float = 4.0e-5,
        rmsd_threshold_angstrom: float = 0.1,
        initialization: str = "random",
        calculator_id: str | None = None,
        seed: int = 61453,
    ) -> None:
        points = np.asarray(reference, dtype=float).reshape(-1)
        if points.size % 3 or points.size < 9 or not np.all(np.isfinite(points)):
            raise ValueError("basin hopping needs finite Cartesian coordinates of >= 3 atoms")
        for name, value, minimum in (
            ("walkers", walkers, 1), ("steps", steps, 1),
            ("restart_after", restart_after, 0), ("seed", seed, 0),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or (not isinstance(value, Integral) and not np.isfinite(value))
                or value < minimum
                or int(value) != value
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name, value in (
            ("temperature_hartree", temperature_hartree),
            ("nearest_neighbor_angstrom", nearest_neighbor_angstrom),
            ("energy_resolution_hartree", energy_resolution_hartree),
            ("rmsd_threshold_angstrom", rmsd_threshold_angstrom),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if initialization not in {"random", "reference"}:
            raise ValueError("initialization must be random or reference")
        self.atoms = points.size // 3
        self.reference = points.reshape(-1, 3)
        self.walkers = int(walkers)
        self.steps = int(steps)
        self.temperature_hartree = float(temperature_hartree)
        self.spacing = float(nearest_neighbor_angstrom)
        self.restart_after = int(restart_after)
        self.energy_resolution = float(energy_resolution_hartree)
        self.rmsd_threshold = float(rmsd_threshold_angstrom)
        self.initialization = initialization
        self.calculator_id = calculator_id
        self.rng = np.random.default_rng(int(seed))
        self.step = 0
        self.current: list[np.ndarray | None] = [None] * self.walkers
        self.energies = [float("inf")] * self.walkers
        self.best = [float("inf")] * self.walkers
        self.stall = [0] * self.walkers
        self.minima: list[tuple[float, np.ndarray]] = []
        self.awaiting: dict[str, int] = {}

    @property
    def complete(self) -> bool:
        return self.step > self.steps

    @property
    def requested_properties(self) -> tuple[str, ...]:
        return ("energy",)

    def propose(self) -> tuple[PointProposal, ...]:
        if self.complete or self.awaiting:
            return ()
        proposals = []
        for walker in range(self.walkers):
            current = self.current[walker]
            if current is None:
                trial = (
                    self.reference.copy()
                    if self.initialization == "reference"
                    else self._random_cluster()
                )
            elif self.stall[walker] > self.restart_after:
                trial = self._random_cluster()
                self.current[walker] = None
                self.stall[walker] = 0
            else:
                trial = self._move(current)
            point_id = f"bh-{self.step:06d}-{walker:03d}"
            self.awaiting[point_id] = walker
            proposals.append(
                PointProposal(point_id, tuple(map(float, trial.ravel())), self.calculator_id)
            )
        return tuple(proposals)

    def update(self, evaluations: Sequence[PointEvaluation]) -> None:
        by_id = {item.point_id: item for item in evaluations}
        if not self.awaiting or any(point_id not in by_id for point_id in self.awaiting):
            return
        for point_id, walker in self.awaiting.items():
            item = by_id[point_id]
            if item.active_variable_values is None:
                raise ValueError("basin hopping needs the relaxed coordinates of every proposal")
            relaxed = np.asarray(item.active_variable_values, dtype=float).reshape(self.atoms, 3)
            energy = float(item.energy_hartree)
            if not np.isfinite(energy) or not np.all(np.isfinite(relaxed)):
                continue
            if item.constraint_violation > 0 or not self._connected(relaxed):
                continue
            relaxed = relaxed - relaxed.mean(axis=0)
            self._archive(energy, relaxed)
            delta = energy - self.energies[walker]
            if (
                self.current[walker] is None
                or delta < 0
                or self.rng.random() < np.exp(-delta / self.temperature_hartree)
            ):
                self.current[walker], self.energies[walker] = relaxed, energy
            if energy < self.best[walker] - self.energy_resolution:
                self.best[walker], self.stall[walker] = energy, 0
            else:
                self.stall[walker] += 1
        self.awaiting = {}
        self.step += 1

    def state_dict(self) -> dict[str, object]:
        return {
            "strategy": "basin-hopping",
            "reference": self.reference.tolist(),
            "step": self.step,
            "current": [None if x is None else x.tolist() for x in self.current],
            "energies": [e if np.isfinite(e) else None for e in self.energies],
            "best": [e if np.isfinite(e) else None for e in self.best],
            "stall": list(self.stall),
            "minima": [[energy, x.tolist()] for energy, x in self.minima],
            "awaiting": dict(self.awaiting),
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if state.get("strategy") != "basin-hopping":
            raise ValueError("not a basin-hopping checkpoint")
        self.step = int(state["step"])
        if "reference" in state:
            self.reference = np.asarray(state["reference"], dtype=float).reshape(self.atoms, 3)
        self.current = [None if x is None else np.asarray(x) for x in state["current"]]
        self.energies = [float("inf") if e is None else float(e) for e in state["energies"]]
        self.best = [float("inf") if e is None else float(e) for e in state["best"]]
        self.stall = list(state["stall"])
        self.minima = [(float(e), np.asarray(x)) for e, x in state["minima"]]
        self.awaiting = dict(state["awaiting"])
        self.rng.bit_generator.state = state["rng"]

    # Identity of two minima: CYPHER RMSD over all permutations of equal atoms.
    def _archive(self, energy: float, x: np.ndarray) -> None:
        everything = [list(range(1, self.atoms + 1))]
        for index, (other_energy, other) in enumerate(self.minima):
            if abs(energy - other_energy) > 25 * self.energy_resolution:
                continue
            rmsd = conformer_rmsd(
                {"coordinates_angstrom": x},
                {"coordinates_angstrom": other},
                atom_indices=range(1, self.atoms + 1),
                equivalent_atom_groups=everything,
            )
            if rmsd < self.rmsd_threshold:
                if energy < other_energy:
                    self.minima[index] = (energy, x)
                return
        self.minima.append((energy, x))

    def _connected(self, x: np.ndarray) -> bool:
        near = np.linalg.norm(x[:, None] - x[None, :], axis=-1) < 1.3 * self.spacing
        seen, stack = {0}, [0]
        while stack:
            for j in np.flatnonzero(near[stack.pop()]):
                if int(j) not in seen:
                    seen.add(int(j))
                    stack.append(int(j))
        return len(seen) == self.atoms

    def _unit(self) -> np.ndarray:
        u = self.rng.normal(size=3)
        return u / np.linalg.norm(u)

    def _random_cluster(self) -> np.ndarray:
        points = [np.zeros(3)]
        while len(points) < self.atoms:
            trial = points[self.rng.integers(len(points))] + 0.98 * self.spacing * self._unit()
            if min(np.linalg.norm(trial - p) for p in points) > 0.86 * self.spacing:
                points.append(trial)
        return np.asarray(points)

    def _move(self, x: np.ndarray) -> np.ndarray:
        """Shake all atoms, hop poorly coordinated atoms, or twist one half."""

        y = x.copy()
        kind = self.rng.integers(4)
        if kind == 0:
            y += self.rng.normal(scale=self.spacing * self.rng.uniform(0.1, 0.3), size=y.shape)
        elif kind in (1, 2):
            distances = np.linalg.norm(y[:, None] - y[None, :], axis=-1)
            weight = np.exp(-((distances < 1.2 * self.spacing).sum(axis=1) - 1.0))
            for _ in range(int(self.rng.integers(1, 4))):
                i = self.rng.choice(self.atoms, p=weight / weight.sum())
                for _attempt in range(200):
                    anchor = self.rng.integers(self.atoms)
                    trial = y[anchor] + 0.95 * self.spacing * self._unit()
                    if np.linalg.norm(np.delete(y, i, 0) - trial, axis=1).min() > 0.86 * self.spacing:
                        y[i] = trial
                        break
        else:
            n = self._unit()
            upper = (y @ n) > np.median(y @ n)
            angle = self.rng.uniform(0.4, 2.7)
            k = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
            rotation = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
            y[upper] = y[upper] @ rotation.T
        return y
