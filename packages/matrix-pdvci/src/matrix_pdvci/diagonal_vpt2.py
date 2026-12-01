"""Closed one-mode VPT2 energies for ordinary stretching coordinates."""

import numpy as np


AMU_TO_ELECTRON_MASS = 1822.888486209


def morse_vpt2_ground(f2: float, f3: float, f4: float, g: float) -> float:
    """Ground-state energy in hartree through first quartic/second cubic order."""
    if f2 <= 0 or g <= 0:
        raise ValueError("stretching curvature and kinetic metric must be positive")
    omega = np.sqrt(g * f2 / AMU_TO_ELECTRON_MASS)
    length2 = g / (2 * AMU_TO_ELECTRON_MASS * omega)
    return float(omega / 2 + f4 * length2**2 / 8
                 - 11 * f3**2 * length2**3 / (36 * omega))


def curvilinear_vpt2_ground(f2: float, f3: float, f4: float,
                            g0: float, g1: float, g2: float) -> float:
    """One-mode VPT2 with explicit coefficients of ordered p G(q) p terms."""
    if f2 <= 0 or g0 <= 0:
        raise ValueError("stretching curvature and kinetic metric must be positive")
    omega = np.sqrt(g0 * f2 / AMU_TO_ELECTRON_MASS)
    length = np.sqrt(g0 / (2 * AMU_TO_ELECTRON_MASS * omega))
    first = f3 * length**3 / 2 + g1 / (8 * AMU_TO_ELECTRON_MASS * length)
    third = f3 * length**3 / 6 - g1 / (8 * AMU_TO_ELECTRON_MASS * length)
    correction = (f4 * length**4 / 8 + 3 * g2 / (16 * AMU_TO_ELECTRON_MASS)
                  - first**2 / omega - 2 * third**2 / omega)
    return float(omega / 2 + correction)
