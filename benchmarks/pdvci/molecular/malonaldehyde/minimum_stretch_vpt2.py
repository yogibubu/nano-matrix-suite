"""Diagonal VPT2 correction for the minimum's X--H stretching modes.

This uses only the published PES Hessian at the minimum and at positive and
negative single-mode displacements.  The resulting common-well correction
is a scalar addition to the reduced tunnelling Hamiltonian: symmetry gives
the same value in the partner well, so the doublet splitting is unchanged.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from matrix_pdvci.diagonal_vpt2 import AMU_TO_ELECTRON_MASS, morse_vpt2_ground

from minimum_quartic_dvr import DATA, PublishedPES, SQRT_MASS, geometry
from symmetric_qim_dvr import HARTREE_TO_CM
from decompose_high_level_bath_zpe import BOHR_ANGSTROM


def minimum_modes(pes):
    minimum = geometry(DATA / "minimum.xyz")
    _, hessian = pes.evaluate(minimum, hessian=True)
    rigid = []
    for axis in np.eye(3):
        rigid.extend((np.tile(axis, (9, 1)).ravel() * SQRT_MASS,
                      np.cross(np.tile(axis, (9, 1)), minimum).ravel() * SQRT_MASS))
    vibration = null_space(np.stack(rigid, axis=1).T)
    weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
    values, rotation = np.linalg.eigh(vibration.T @ weighted @ vibration)
    if np.any(values <= 0):
        raise ValueError("the archived minimum is not vibrationally stable")
    return minimum, values, vibration @ rotation


def run(library: Path, *, step_bohr: float = 0.04) -> dict:
    pes = PublishedPES(library)
    minimum, values, modes = minimum_modes(pes)
    frequencies = np.sqrt(values / AMU_TO_ELECTRON_MASS) * HARTREE_TO_CM
    selected = np.flatnonzero(frequencies > 2500)
    if len(selected) != 4:
        raise ValueError("expected four separated X--H stretching modes")
    rows = []
    for index in selected:
        direction = modes[:, index]
        cartesian = (direction / SQRT_MASS).reshape(9, 3)

        def curvature(displacement):
            xyz = minimum + displacement * BOHR_ANGSTROM * cartesian
            _, hessian = pes.evaluate(xyz, hessian=True)
            weighted = hessian / SQRT_MASS[:, None] / SQRT_MASS[None, :]
            return float(direction @ weighted @ direction)

        f2 = float(values[index])
        plus, minus = curvature(step_bohr), curvature(-step_bohr)
        f3 = (plus - minus) / (2 * step_bohr)
        f4 = (plus + minus - 2 * f2) / step_bohr**2
        harmonic = np.sqrt(f2 / AMU_TO_ELECTRON_MASS) / 2
        vpt2 = morse_vpt2_ground(f2, f3, f4, 1.0)
        rows.append({
            "mode": int(index + 1), "harmonic_cm": float(frequencies[index]),
            "f2_hartree": f2, "f3_hartree": f3, "f4_hartree": f4,
            "zero_point_correction_cm": float((vpt2 - harmonic) * HARTREE_TO_CM),
        })
    return {
        "schema": "matrix.pdvci.malonaldehyde.minimum_stretch_vpt2.v1",
        "step_mass_weighted_bohr": step_bohr,
        "treatment": "diagonal VPT2 at the published-PES minimum; no X--H variational states",
        "stretch_modes": rows,
        "common_well_zpe_correction_cm": sum(row["zero_point_correction_cm"] for row in rows),
        "effect_on_tunnelling_splitting_cm": 0.0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--step-bohr", type=float, default=0.04)
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.library, step_bohr=arguments.step_bohr), indent=2))
