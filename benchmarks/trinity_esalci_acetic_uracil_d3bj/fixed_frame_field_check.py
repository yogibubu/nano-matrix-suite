"""Compare a fixed-frame GDV-point Hessian stencil with GDV's printed field."""

from __future__ import annotations

import argparse
from itertools import combinations_with_replacement, permutations
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes

from .gdv_field_validation import _gdv_field, _mode_phase_transport
from .external_gdv_comparison import parse_gdv


def compare(points: Path, reference: Path, gdv_log: Path,
            *, common_reference_hessian: Path | None = None) -> dict:
    data = read_gaussian_fchk(reference)
    xyz = np.asarray(data.cartesian_coordinates_bohr).reshape(-1, 3)
    masses = np.array([
        {1: 1.00782503223, 6: 12.0, 7: 14.00307400443,
         8: 15.99491461957}[int(z)] for z in data.atomic_numbers
    ])
    h0 = lower_to_symmetric(data.cartesian_hessian_lower)
    frequencies, modes = _eckart_projected_cartesian_modes(h0, xyz, masses, 3)
    n = len(frequencies)
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    steps = gamma * 0.01 / BOHR_TO_ANGSTROM
    displacement = modes / gamma[None, :]
    quartic_reference = (
        h0 if common_reference_hessian is None else lower_to_symmetric(
            read_gaussian_fchk(common_reference_hessian).cartesian_hessian_lower,
        )
    )
    modal_h0 = CM_PER_HARTREE * displacement.T @ quartic_reference @ displacement
    raw_cubic = np.zeros((n, n, n))
    raw_quartic = np.zeros((n, n, n, n))
    for k in range(n):
        records = [read_gaussian_fchk(
            points / f"mode_{k + 1:02d}_{sign}" / "point.fchk",
        ) for sign in ("minus", "plus")]
        hm, hp = [lower_to_symmetric(r.cartesian_hessian_lower) for r in records]
        expected = [xyz + sign * 0.01 / BOHR_TO_ANGSTROM
                    * modes[:, k].reshape(-1, 3) for sign in (-1, 1)]
        for r, target in zip(records, expected):
            if np.max(abs(np.asarray(r.cartesian_coordinates_bohr).reshape(-1, 3)
                          - target)) > 1e-8:
                raise ValueError(f"mode {k + 1} point changed Cartesian frame")
        plus = CM_PER_HARTREE * displacement.T @ hp @ displacement
        minus = CM_PER_HARTREE * displacement.T @ hm @ displacement
        raw_cubic[:, :, k] = (plus - minus) / (2 * steps[k])
        raw_quartic[:, :, k, k] = (
            plus - 2 * modal_h0 + minus
        ) / steps[k] ** 2
    cubic = sum(np.transpose(raw_cubic, axes) for axes in (
        (0, 1, 2), (0, 2, 1), (1, 0, 2),
        (1, 2, 0), (2, 0, 1), (2, 1, 0),
    )) / 6
    for k in range(n):
        for i in range(n):
            estimates = [raw_cubic[i, k, k]]
            if i != k:
                estimates.append(raw_cubic[k, k, i])
            for indices in set(permutations((i, k, k))):
                cubic[indices] = np.mean(estimates)
    quartic = np.zeros_like(raw_quartic)
    for indices in combinations_with_replacement(range(n), 4):
        repeated = {mode for mode in indices if indices.count(mode) >= 2}
        if not repeated:
            continue
        estimates = []
        for mode in repeated:
            remaining = list(indices)
            remaining.remove(mode)
            remaining.remove(mode)
            estimates.append(raw_quartic[remaining[0], remaining[1], mode, mode])
        for arrangement in set(permutations(indices)):
            quartic[arrangement] = np.mean(estimates)
    gdv_frequencies, gdv_cubic, gdv_quartic = _gdv_field(gdv_log)
    order = [record["gdv_mode"] - 1 for record in parse_gdv(gdv_log)]
    gdv_frequencies = gdv_frequencies[order]
    gdv_cubic = gdv_cubic[np.ix_(order, order, order)]
    gdv_quartic = gdv_quartic[np.ix_(order, order, order, order)]
    phase = _mode_phase_transport(gdv_cubic, cubic)
    gdv_cubic = np.einsum("ijk,i,j,k->ijk", gdv_cubic, phase, phase, phase)
    gdv_quartic = np.einsum(
        "ijkl,i,j,k,l->ijkl", gdv_quartic, phase, phase, phase, phase,
    )
    cubic_errors = [abs(cubic[i] - gdv_cubic[i])
                    for i in combinations_with_replacement(range(n), 3)]
    quartic_errors = [abs(quartic[i] - gdv_quartic[i])
                      for i in combinations_with_replacement(range(n), 4)
                      if len(set(i)) < 4]
    return {
        "mode_count": n,
        "common_gdv_reference_hessian_diagnostic": common_reference_hessian is not None,
        "maximum_harmonic_difference_cm": float(max(abs(frequencies - gdv_frequencies))),
        "maximum_cubic_difference_cm": float(max(cubic_errors)),
        "median_cubic_difference_cm": float(np.median(cubic_errors)),
        "maximum_semidiagonal_quartic_difference_cm": float(max(quartic_errors)),
        "median_semidiagonal_quartic_difference_cm": float(np.median(quartic_errors)),
        "f1111_cm": float(quartic[0, 0, 0, 0]),
        "gdv_f1111_cm": float(gdv_quartic[0, 0, 0, 0]),
    }


if __name__ == "__main__":
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("points", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("gdv_log", type=Path)
    parser.add_argument("--common-reference-hessian", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(
        args.points, args.reference, args.gdv_log,
        common_reference_hessian=args.common_reference_hessian,
    ), indent=2))
