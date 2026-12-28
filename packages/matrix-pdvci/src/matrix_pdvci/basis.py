"""Contracted one-dimensional modal bases and their saved integrals."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np


_METRIC_WORDS = (
    "p", "q", "p_p", "p_q", "q_p", "q_q", "p_q_p", "p_q_q",
    "q_p_q", "q_q_p", "p_q_q_p",
)


def _word_operators(coordinate: np.ndarray, momentum: np.ndarray) -> dict[str, np.ndarray]:
    basic = {"q": coordinate, "p": momentum}
    return {
        name: np.linalg.multi_dot([basic[token] for token in name.split("_")])
        if "_" in name else basic[name]
        for name in _METRIC_WORDS
    }


def _validated_operators(
    operators: Mapping[str, np.ndarray], dimension: int,
) -> Mapping[str, np.ndarray]:
    checked: dict[str, np.ndarray] = {}
    for name, values in operators.items():
        if not name or "/" in name:
            raise ValueError("operator names must be nonempty archive-safe strings")
        matrix = np.asarray(values)
        if matrix.shape != (dimension, dimension):
            raise ValueError(f"operator {name!r} has the wrong modal dimension")
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"operator {name!r} contains non-finite values")
        copy = np.array(matrix, copy=True)
        copy.setflags(write=False)
        checked[name] = copy
    if "identity" not in checked or not np.allclose(
        checked["identity"], np.eye(dimension), atol=1e-13, rtol=0.0,
    ):
        raise ValueError("the one-mode archive requires an identity operator")
    return MappingProxyType(checked)


@dataclass(frozen=True)
class ContractedModeBasis:
    """Low-energy one-mode functions retained from a larger primitive basis.

    ``active_size`` bounds functions admitted directly to the variational
    product space.  Functions up to ``virtual_size`` remain available to the
    perturbative external space.  The primitive DVR or oscillator dimension
    is recorded independently and never becomes a many-mode basis size.
    """

    label: str
    basis_kind: str
    energies_cm: np.ndarray
    active_size: int
    virtual_size: int
    primitive_dimension: int
    operators: Mapping[str, np.ndarray]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        energies = np.asarray(self.energies_cm, dtype=float).reshape(-1)
        if not self.label or not self.basis_kind:
            raise ValueError("mode label and basis kind are required")
        if not np.all(np.isfinite(energies)) or np.any(np.diff(energies) < -1e-10):
            raise ValueError("one-mode energies must be finite and ordered")
        if not 1 <= self.active_size <= self.virtual_size <= len(energies):
            raise ValueError("require 1 <= active_size <= virtual_size <= stored levels")
        if self.primitive_dimension < self.virtual_size:
            raise ValueError("primitive dimension cannot be smaller than the contracted basis")
        frozen_energies = np.array(energies, copy=True)
        frozen_energies.setflags(write=False)
        object.__setattr__(self, "energies_cm", frozen_energies)
        object.__setattr__(self, "operators", _validated_operators(
            self.operators, len(energies),
        ))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def dimension(self) -> int:
        return len(self.energies_cm)


def harmonic_mode(
    frequency_cm: float,
    *,
    label: str,
    active_size: int,
    virtual_size: int,
    maximum_coordinate_power: int = 6,
) -> ContractedModeBasis:
    """Build dimensionless harmonic integrals without assuming them elsewhere."""
    if not np.isfinite(frequency_cm) or frequency_cm <= 0.0:
        raise ValueError("harmonic frequency must be positive and finite")
    if maximum_coordinate_power < 1:
        raise ValueError("maximum coordinate power must be positive")
    from numbers import Integral
    if any(isinstance(value, bool) or not isinstance(value, Integral)
           for value in (active_size, virtual_size, maximum_coordinate_power)):
        raise ValueError("harmonic dimensions and coordinate power must be integers")
    retained = int(virtual_size)
    if not 1 <= active_size <= retained:
        raise ValueError("invalid harmonic active/virtual dimensions")
    # Form products BEFORE projection: P q^k P is not (P q P)^k.
    # Every word has at most maximum_coordinate_power + 2 ladder factors.
    dimension = retained + (max(4, maximum_coordinate_power + 2) + 1) // 2
    annihilation = np.zeros((dimension, dimension))
    for level in range(1, dimension):
        annihilation[level - 1, level] = np.sqrt(level)
    coordinate = (annihilation + annihilation.T) / np.sqrt(2.0)
    momentum = 1j * (annihilation.T - annihilation) / np.sqrt(2.0)
    operators: dict[str, np.ndarray] = {
        "identity": np.eye(dimension),
        "h1d_cm": np.diag(frequency_cm * (np.arange(dimension) + 0.5)),
        **_word_operators(coordinate, momentum),
    }
    power = np.eye(dimension)
    for degree in range(1, maximum_coordinate_power + 1):
        power = power @ coordinate
        operators[f"q{degree}"] = power.copy()
        operators[f"p_q{degree}_p"] = momentum @ power @ momentum
    operators = {name: matrix[:retained, :retained].copy()
                 for name, matrix in operators.items()}
    return ContractedModeBasis(
        label=label,
        basis_kind="harmonic",
        energies_cm=np.diag(operators["h1d_cm"]),
        active_size=active_size,
        virtual_size=virtual_size,
        primitive_dimension=dimension,
        operators=operators,
        metadata={"frequency_cm": float(frequency_cm),
                  "operator_projection": "products_before_projection"},
    )


def contracted_dvr_mode(
    grid: np.ndarray,
    kinetic_cm: np.ndarray,
    potential_cm: np.ndarray,
    *,
    label: str,
    active_size: int,
    virtual_size: int,
    property_values: Mapping[str, np.ndarray] | None = None,
    primitive_momentum: np.ndarray | None = None,
    primitive_operators: Mapping[str, np.ndarray] | None = None,
    maximum_coordinate_power: int = 6,
    store_primitive_vectors: bool = False,
) -> ContractedModeBasis:
    """Diagonalize a primitive DVR and retain only low one-mode eigenstates."""
    if not isinstance(store_primitive_vectors, bool):
        raise ValueError("store_primitive_vectors must be boolean")
    points = np.asarray(grid, dtype=float).reshape(-1)
    kinetic = np.asarray(kinetic_cm, dtype=float)
    potential = np.asarray(potential_cm, dtype=float).reshape(-1)
    size = len(points)
    if size < 2 or kinetic.shape != (size, size) or len(potential) != size:
        raise ValueError("inconsistent DVR grid, kinetic matrix, or potential")
    if not all(np.all(np.isfinite(values)) for values in (points, kinetic, potential)):
        raise ValueError("DVR inputs must be finite")
    if not np.allclose(kinetic, kinetic.T, atol=1e-11, rtol=1e-12):
        raise ValueError("DVR kinetic matrix must be symmetric")
    if not 1 <= active_size <= virtual_size <= size:
        raise ValueError("invalid DVR active/virtual dimensions")
    values, vectors = np.linalg.eigh(kinetic + np.diag(potential))
    transform = vectors[:, :virtual_size]

    def contract(diagonal: np.ndarray) -> np.ndarray:
        return transform.T @ (np.asarray(diagonal)[:, None] * transform)

    operators: dict[str, np.ndarray] = {
        "identity": np.eye(virtual_size),
        "h1d_cm": np.diag(values[:virtual_size]),
        "q": contract(points),
    }
    for degree in range(1, maximum_coordinate_power + 1):
        operators[f"q{degree}"] = contract(points**degree)
    for name, diagonal in (property_values or {}).items():
        diagonal = np.asarray(diagonal)
        if diagonal.shape != (size,) or not np.all(np.isfinite(diagonal)):
            raise ValueError(f"DVR property {name!r} must be finite on every grid point")
        operators[f"property_{name}"] = contract(diagonal)
    if primitive_momentum is not None:
        momentum = np.asarray(primitive_momentum)
        if momentum.shape != (size, size) or not np.all(np.isfinite(momentum)):
            raise ValueError("primitive DVR momentum must be a finite square matrix")
        coordinate = np.diag(points)
        for name, matrix in _word_operators(coordinate, momentum).items():
            operators[name] = transform.conjugate().T @ matrix @ transform
    for name, matrix in (primitive_operators or {}).items():
        matrix = np.asarray(matrix)
        if matrix.shape != (size, size) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"primitive DVR operator {name!r} must be a finite square matrix")
        operators[name] = transform.conjugate().T @ matrix @ transform
    return ContractedModeBasis(
        label=label,
        basis_kind="dvr",
        energies_cm=values[:virtual_size],
        active_size=active_size,
        virtual_size=virtual_size,
        primitive_dimension=size,
        operators=operators,
        metadata={"grid_min": float(points.min()), "grid_max": float(points.max()),
                  **({"primitive_nodes": points.tolist(),
                      "primitive_vectors": transform.tolist(),
                      "normalization": "orthonormal primitive DVR coefficients"}
                     if store_primitive_vectors else {})},
    )
