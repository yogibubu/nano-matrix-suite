"""Native NumPy rotational Hamiltonian used by MATRIX and TRINITY.

This module replaces the mutable-global and DataFrame boundary of the original
browser WMS-Rot engine.  It keeps the Pickett-compatible operator convention
needed by existing MATRIX inputs while exposing reusable matrices for coupled
large-amplitude calculations.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Sequence

import numpy as np


MHZ_TO_KELVIN = 6.62607015e-34 * 1.0e6 / 1.380649e-23
_REPRESENTATIONS = {"ir", "iir", "iiir", "il", "iil", "iiil"}


@dataclass(frozen=True)
class NativeRotorParameters:
    A_MHz: float
    B_MHz: float
    C_MHz: float
    quartic_MHz: tuple[float, float, float, float, float] = (0.0,) * 5
    sextic_MHz: tuple[float, float, float, float, float, float, float] = (0.0,) * 7
    reduction: str = "S"
    representation: str = "Ir"

    def __post_init__(self) -> None:
        values = np.asarray((self.A_MHz, self.B_MHz, self.C_MHz), dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError("positive finite rotational constants are required")
        if len(self.quartic_MHz) != 5 or len(self.sextic_MHz) != 7:
            raise ValueError("five quartic and seven sextic constants are required")
        if not np.all(np.isfinite(self.quartic_MHz + self.sextic_MHz)):
            raise ValueError("distortion constants must be finite")
        if self.reduction.upper() not in {"A", "S"}:
            raise ValueError("Watson reduction must be A or S")
        normalize_representation(self.representation)


@dataclass(frozen=True)
class NativeRotorBlock:
    J: int
    energies_MHz: np.ndarray
    vectors: np.ndarray
    assignments: tuple[tuple[int, int, str], ...]


def native_rotor_parameters_from_section(
    rotational: object,
    *,
    reduction: str | None = None,
    representation: str | None = None,
) -> NativeRotorParameters:
    """Promote a normalized rotational section to native LOCK parameters."""
    abc = tuple(getattr(rotational, name, None) for name in ("A_MHz", "B_MHz", "C_MHz"))
    if any(value is None for value in abc):
        raise ValueError("the rotational section must define A_MHz, B_MHz and C_MHz")
    quartic = tuple(float(value) for value in getattr(rotational, "quartic_distortion_MHz", ()))
    sextic = tuple(float(value) for value in getattr(rotational, "sextic_distortion_MHz", ()))
    return NativeRotorParameters(
        A_MHz=float(abc[0]),
        B_MHz=float(abc[1]),
        C_MHz=float(abc[2]),
        quartic_MHz=quartic or (0.0,) * 5,
        sextic_MHz=sextic or (0.0,) * 7,
        reduction=(
            reduction
            or getattr(rotational, "watson_reduction", None)
            or "S"
        ),
        representation=(
            representation
            or getattr(rotational, "representation", None)
            or "Ir"
        ),
    )


def normalize_representation(value: str) -> str:
    token = str(value).strip().replace(" ", "")
    if token.lower() not in _REPRESENTATIONS:
        raise ValueError("representation must be Ir, IIr, IIIr, Il, IIl or IIIl")
    roman = token[:-1].upper().replace("III", "III").replace("II", "II").replace("I", "I")
    return roman + token[-1].lower()


@lru_cache(maxsize=128)
def angular_momentum_operators(
    J: int, representation: str = "Ir"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return body-fixed ``Ja,Jb,Jc`` matrices in the selected Pickett family."""
    if int(J) != J or J < 0:
        raise ValueError("J must be a nonnegative integer")
    J = int(J)
    rep = normalize_representation(representation)
    K = np.arange(-J, J + 1, dtype=float)
    raising = np.zeros((len(K), len(K)), dtype=complex)
    for index, value in enumerate(K[:-1]):
        raising[index + 1, index] = math.sqrt(J * (J + 1) - value * (value + 1))
    lowering = raising.T
    Jz = np.diag(K).astype(complex)
    Jx = 0.5 * (raising + lowering)
    # Body-fixed components obey the reverse angular-momentum commutator.
    Jy = (lowering - raising) / (2.0j)
    axes = ("c", "b", "a") if rep.endswith("l") else ("a", "b", "c")
    by_axis = {axes[0]: Jz, axes[1]: Jx, axes[2]: Jy}
    for value in by_axis.values():
        value.setflags(write=False)
    return by_axis["a"], by_axis["b"], by_axis["c"]


@lru_cache(maxsize=512)
def rotational_hamiltonian(parameters: NativeRotorParameters, J: int) -> np.ndarray:
    """Build a Watson A/S rotational block without mutable engine state."""
    Ja, Jb, Jc = angular_momentum_operators(J, parameters.representation)
    Ja2, Jb2, Jc2 = Ja @ Ja, Jb @ Jb, Jc @ Jc
    J2 = Ja2 + Jb2 + Jc2
    rep = normalize_representation(parameters.representation)
    z_axis, x_axis, y_axis = ("c", "b", "a") if rep.endswith("l") else ("a", "b", "c")
    operators = {"a": Ja, "b": Jb, "c": Jc}
    K2 = operators[z_axis] @ operators[z_axis]
    Jx, Jy = operators[x_axis], operators[y_axis]
    asymmetry = Jy @ Jy - Jx @ Jx
    fourth = 0.5 * (
        np.linalg.matrix_power(Jx + 1.0j * Jy, 4)
        + np.linalg.matrix_power(Jx - 1.0j * Jy, 4)
    )
    sixth = -0.5 * (
        np.linalg.matrix_power(Jx + 1.0j * Jy, 6)
        + np.linalg.matrix_power(Jx - 1.0j * Jy, 6)
    )
    A, B, C = parameters.A_MHz, parameters.B_MHz, parameters.C_MHz
    DJ, DJK, DK, delta1, delta2 = parameters.quartic_MHz
    HJ, HJK, HKJ, HK, h1, h2, h3 = parameters.sextic_MHz
    H = A * Ja2 + B * Jb2 + C * Jc2
    H += DJ * (J2 @ J2) + DJK * (J2 @ K2) + DK * (K2 @ K2)
    H += -2.0 * delta1 * (J2 @ asymmetry)
    if parameters.reduction.upper() == "S":
        H += 2.0 * delta2 * fourth
        H += 2.0 * h1 * (J2 @ fourth) + 2.0 * h2 * _symmetrize(K2, fourth)
        H += -2.0 * h3 * sixth
    else:
        H += -2.0 * delta2 * _symmetrize(K2, asymmetry)
        H += -2.0 * h1 * (J2 @ J2 @ asymmetry)
        H += -2.0 * h2 * (J2 @ _symmetrize(K2, asymmetry))
        H += -2.0 * h3 * _symmetrize(K2 @ K2, asymmetry)
    H += HJ * np.linalg.matrix_power(J2, 3)
    H += HJK * (J2 @ J2 @ K2)
    H += HKJ * (J2 @ K2 @ K2)
    H += HK * np.linalg.matrix_power(K2, 3)
    result = _hermitian(H)
    result.setflags(write=False)
    return result


@lru_cache(maxsize=512)
def diagonalize_rotor(parameters: NativeRotorParameters, J: int) -> NativeRotorBlock:
    energies, vectors = np.linalg.eigh(rotational_hamiltonian(parameters, J))
    Ja, _Jb, Jc = angular_momentum_operators(J, parameters.representation)
    assignments = tuple(
        assign_asymmetric_top(vector, J, Ja @ Ja, Jc @ Jc)[:3] for vector in vectors.T
    )
    return NativeRotorBlock(J, energies.real, vectors, assignments)


@lru_cache(maxsize=512)
def dipole_transition_matrix(
    J_lower: int, J_upper: int, axis: str, representation: str = "Ir"
) -> np.ndarray:
    """Return reduced body-fixed dipole amplitudes in the raw K basis."""
    axis = str(axis).lower()
    if axis not in {"a", "b", "c"}:
        raise ValueError("dipole axis must be a, b or c")
    rep = normalize_representation(representation)
    roles = {"a": "z", "b": "x", "c": "y"}
    if rep.endswith("l"):
        roles = {"c": "z", "b": "x", "a": "y"}
    role = roles[axis]
    lower = np.arange(-J_lower, J_lower + 1, dtype=int)
    upper = np.arange(-J_upper, J_upper + 1, dtype=int)
    matrix = np.zeros((len(lower), len(upper)), dtype=complex)
    for i, Kl in enumerate(lower):
        for j, Ku in enumerate(upper):
            q = int(Kl - Ku)
            if abs(q) > 1:
                continue
            if role == "z":
                factor = 1.0 if q == 0 else 0.0
            elif role == "x":
                factor = -q / math.sqrt(2.0) if abs(q) == 1 else 0.0
            else:
                factor = 1.0j / math.sqrt(2.0) if abs(q) == 1 else 0.0
            if factor == 0.0:
                continue
            matrix[i, j] = (
                (-1.0) ** Kl
                * math.sqrt((2 * J_lower + 1) * (2 * J_upper + 1))
                * _wigner_3j(J_lower, 1, J_upper, -Kl, q, Ku)
                * factor
            )
    matrix.setflags(write=False)
    return matrix


def simulate_native_rotor(
    parameters: NativeRotorParameters,
    *,
    temperature_K: float,
    dipole_debye: Sequence[float],
    j_min: int = 0,
    j_max: int = 30,
    frequency_min_MHz: float = 0.0,
    frequency_max_MHz: float = float("inf"),
    intensity_cut: float = 0.0,
    active_axes: Sequence[bool] = (True, True, True),
) -> list[dict[str, object]]:
    """Generate a typed-list-compatible rigid-rotor line catalogue."""
    if temperature_K <= 0.0 or not 0 <= j_min <= j_max:
        raise ValueError("temperature and J range are invalid")
    dipole = np.asarray(dipole_debye, dtype=float)
    active = np.asarray(active_axes, dtype=bool)
    if dipole.shape != (3,) or active.shape != (3,):
        raise ValueError("dipole and active_axes must each have three components")
    blocks = {J: diagonalize_rotor(parameters, J) for J in range(j_min, j_max + 1)}
    ground = min(float(block.energies_MHz[0]) for block in blocks.values())
    beta = MHZ_TO_KELVIN / temperature_K
    partition = sum(
        (2 * J + 1) * float(np.sum(np.exp(-(block.energies_MHz - ground) * beta)))
        for J, block in blocks.items()
    )
    rows: list[dict[str, object]] = []
    for Jl in range(j_min, j_max):
        Ju = Jl + 1
        lower, upper = blocks[Jl], blocks[Ju]
        amplitude = np.zeros((len(lower.energies_MHz), len(upper.energies_MHz)), dtype=complex)
        for index, axis in enumerate(("a", "b", "c")):
            if active[index] and dipole[index] != 0.0:
                raw = dipole_transition_matrix(Jl, Ju, axis, parameters.representation)
                amplitude += dipole[index] * (lower.vectors.conj().T @ raw @ upper.vectors)
        for il, (energy_l, label_l) in enumerate(zip(lower.energies_MHz, lower.assignments, strict=True)):
            for iu, (energy_u, label_u) in enumerate(zip(upper.energies_MHz, upper.assignments, strict=True)):
                frequency = float(energy_u - energy_l)
                strength = float(abs(amplitude[il, iu]) ** 2)
                if not frequency_min_MHz <= frequency <= frequency_max_MHz or strength <= 1.0e-18:
                    continue
                intensity = (
                    strength
                    * frequency
                    * (-math.expm1(-frequency * beta))
                    * math.exp(-(float(energy_l) - ground) * beta)
                    / partition
                )
                if intensity < intensity_cut:
                    continue
                rows.append(
                    {
                        "Frequency (MHz)": frequency,
                        "Intensity": intensity,
                        "Relative intensity": 0.0,
                        "Branch": "R",
                        "Jl": Jl,
                        "Ka_l": label_l[0],
                        "Kc_l": label_l[1],
                        "Ju": Ju,
                        "Ka_u": label_u[0],
                        "Kc_u": label_u[1],
                    }
                )
    maximum = max((float(row["Intensity"]) for row in rows), default=1.0)
    for row in rows:
        row["Relative intensity"] = 100.0 * float(row["Intensity"]) / maximum
    return sorted(rows, key=lambda row: float(row["Frequency (MHz)"]))


def assign_asymmetric_top(
    vector: np.ndarray, J: int, Ja2: np.ndarray, Jc2: np.ndarray
) -> tuple[int, int, str, float, float]:
    EJa2 = max(0.0, float(np.real(np.vdot(vector, Ja2 @ vector))))
    EJc2 = max(0.0, float(np.real(np.vdot(vector, Jc2 @ vector))))
    best: tuple[float, int, int] | None = None
    for Ka in range(J + 1):
        for Kc in (J - Ka, J - Ka + 1):
            if 0 <= Kc <= J:
                error = (EJa2 - Ka * Ka) ** 2 + (EJc2 - Kc * Kc) ** 2
                if best is None or error < best[0]:
                    best = (error, Ka, Kc)
    assert best is not None
    _error, Ka, Kc = best
    return Ka, Kc, "e" if Ka + Kc == J else "o", EJa2, EJc2


@lru_cache(maxsize=None)
def _wigner_3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    from sympy.physics.wigner import wigner_3j

    return float(wigner_3j(j1, j2, j3, m1, m2, m3))


def _symmetrize(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return 0.5 * (left @ right + right @ left)


def _hermitian(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.conj().T)


__all__ = [
    "MHZ_TO_KELVIN",
    "NativeRotorBlock",
    "NativeRotorParameters",
    "angular_momentum_operators",
    "assign_asymmetric_top",
    "diagonalize_rotor",
    "dipole_transition_matrix",
    "native_rotor_parameters_from_section",
    "normalize_representation",
    "rotational_hamiltonian",
    "simulate_native_rotor",
]
