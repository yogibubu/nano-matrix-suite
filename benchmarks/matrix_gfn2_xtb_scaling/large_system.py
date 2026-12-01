"""Canonical geometries for the sparse large-system timing campaign."""

from __future__ import annotations

import numpy as np


def methane_lattice(fragment_count: int) -> tuple[list[str], np.ndarray]:
    """Return ``fragment_count`` separated CH4 fragments.

    The sequence gives exactly 5*n atoms and 8*n orbitals, matching the
    archived 400--12,800 atom stress campaign.  A single generator is used
    by both serial and threaded measurements so their timings are comparable.
    """
    if fragment_count < 1:
        raise ValueError("fragment count must be positive")
    base = np.asarray(
        ((0.0, 0.0, 0.0), (1.09, 0.0, 0.0), (-0.36, 1.03, 0.0),
         (-0.36, -0.51, 0.89), (-0.36, -0.51, -0.89)),
        dtype=float,
    )
    side = int(np.ceil(fragment_count ** (1.0 / 3.0)))
    origin = np.asarray(np.unravel_index(np.arange(fragment_count), (side,) * 3)).T
    origin = origin.astype(float) * 8.0
    coordinates = (origin[:, None, :] + base[None, :, :]).reshape(-1, 3)
    return ["C", "H", "H", "H", "H"] * fragment_count, coordinates
