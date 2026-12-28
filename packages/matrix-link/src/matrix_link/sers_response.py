"""LINK response along signed mass-weighted displacements in one molecular frame."""

from pathlib import Path
import json

import numpy as np


def read_link_raman_response(path):
    """Return mode IDs, shifts, and central-difference complex Raman tensors.

    Each point supplies its complex Cartesian polarizability in Angstrom**3.
    The signed displacements must be generated along the same LINK mode and
    expressed in Angstrom * sqrt(amu). The electronic backend is independent.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != "matrix.link.complex_raman_displacements.v1":
        raise ValueError("Invalid LINK complex Raman displacement data")
    modes, shifts, tensors = [], [], []
    for mode in sorted(payload["modes"], key=lambda row: row["mode"]):
        identifier = mode["mode"]
        if not isinstance(identifier, int) or identifier < 1:
            raise ValueError("LINK mode IDs must be positive integers")
        displacement = float(mode["step_angstrom_sqrt_amu"])
        points = np.asarray([mode["minus"], mode["plus"]], dtype=float)
        if (not np.isfinite(displacement) or displacement <= 0
                or points.shape != (2, 3, 3, 2) or not np.all(np.isfinite(points))):
            raise ValueError("LINK needs two finite 3x3 complex responses and a positive step")
        derivatives = (points[1] - points[0]) / (2 * displacement)
        modes.append(identifier)
        shifts.append(float(mode["shift_cm"]))
        tensors.append(derivatives[:, :, 0] + 1j * derivatives[:, :, 1])
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("LINK response needs a nonempty set of distinct modes")
    laser = float(payload["laser_nm"])
    damping = float(payload["damping_hartree"])
    if not np.isfinite(laser) or laser <= 0 or not np.isfinite(damping) or damping < 0:
        raise ValueError("Invalid LINK response wavelength or damping")
    return modes, shifts, tensors, laser, damping
