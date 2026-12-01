"""Build a minimal ESALC-grid -> TRINITY -> LOCK variational handoff."""

from pathlib import Path

import numpy as np

from matrix_trinity import write_lock_variational_rovibronic_handoff


grid = np.linspace(-np.pi, np.pi, 9, endpoint=False)
lam_vectors = np.ones((grid.size, 1), dtype=complex) / np.sqrt(grid.size)
surface = np.zeros((grid.size, 2, 2), dtype=complex)
surface[:, 0, 0] = 20.0 * (1.0 - np.cos(3.0 * grid))
surface[:, 1, 1] = 600.0 + surface[:, 0, 0]
surface[:, 0, 1] = surface[:, 1, 0] = 35.0 * np.cos(grid)
dipole_z = np.zeros_like(surface)
dipole_z[:, 0, 0] = 1.0 + 0.05 * np.cos(grid)
dipole_z[:, 1, 1] = 0.4

zero_lam = tuple(np.zeros((1, 1), dtype=complex) for _ in range(3))
electronic = (
    np.zeros((2, 2), dtype=complex),
    np.zeros((2, 2), dtype=complex),
    np.diag((1.0, -1.0)).astype(complex),
)

write_lock_variational_rovibronic_handoff(
    Path(__file__).with_name("lock-variational-rovibronic.npz"),
    lam_vectors=lam_vectors,
    diabatic_surface_MHz=surface,
    electronic_angular_momentum=electronic,
    lam_angular_momentum=zero_lam,
    two_S=1,
    rotational_metric_MHz=np.diag((9000.0, 8000.0, 7000.0)),
    spin_orbit_MHz=np.diag((0.0, 0.0, 120.0)),
    contracted_internal_hyperfine_MHz=np.diag((-2.0, 2.0, -1.0, 1.0)),
    dipole_surfaces_D=(np.zeros_like(surface), np.zeros_like(surface), dipole_z),
    vibronic_labels=("torsional-ground",),
    electronic_labels=("E+", "E-"),
)
