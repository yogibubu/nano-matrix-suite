#!/usr/bin/env python3
"""Scan sparse direct-SONIC couplings with mandatory ring/substituent terms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_gaussian.parsers import read_gaussian_log_cartesian_hessian, read_gaussian_log_geometry
from matrix_chem import atomic_mass
from matrix_chem.topology.elements import atomic_number

try:
    from .analyze_saccharin_sonic_field import (
        BOHR_TO_ANGSTROM, _electrostatic_hessian, _frequency_set,
        _radial_hessian, _sonic_matrix,
    )
except ImportError:
    from tools.zaff.analyze_saccharin_sonic_field import (
        BOHR_TO_ANGSTROM, _electrostatic_hessian, _frequency_set,
        _radial_hessian, _sonic_matrix,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mp2_log", type=Path)
    p.add_argument("geometry", type=Path)
    p.add_argument("sonic_directory", type=Path)
    p.add_argument("seed", type=Path)
    p.add_argument("cm5", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.001, 0.002, 0.005, 0.01, 0.02])
    args = p.parse_args()

    diagnostics = json.loads((args.sonic_directory / "sonic_diagnostics.json").read_text())
    sonic_x, labels = _sonic_matrix(args.sonic_directory, diagnostics)
    items = diagnostics["coordinates"]
    mp2 = read_gaussian_log_geometry(args.mp2_log)
    xyz = np.asarray(mp2.coordinates_angstrom, dtype=float)
    hessian = np.asarray(read_gaussian_log_cartesian_hessian(args.mp2_log), dtype=float) * BOHR_TO_ANGSTROM**2
    seed_payload = json.loads(args.seed.read_text())
    seed = seed_payload["metadata"]["diagonal_seed_model"]
    bonds = tuple(tuple(int(v) for v in pair) for pair in seed_payload["coordinate_contract"]["topology_bonds"])
    charges = np.asarray(json.loads(args.cm5.read_text())["raw_cm5_charges_e"], dtype=float)
    base = _electrostatic_hessian(xyz, charges, mp2.atoms) + _radial_hessian(xyz, seed, bonds)
    residual = 0.5 * (hessian - base + (hessian - base).T)
    ref_freq, ref_modes, ref_mw = _frequency_set(hessian, mp2)
    q, _ = np.linalg.qr(ref_mw.reshape(len(ref_mw), -1).T, mode="reduced")
    masses = np.asarray([atomic_mass(int(atomic_number(a) or 0)) for a in mp2.atoms])
    sm = np.sqrt(np.repeat(masses, 3))
    sx = (q @ (q.T @ (sm[:, None] * sonic_x))) / sm[:, None]
    b = np.linalg.pinv(sx, rcond=float(diagnostics["b_pseudoinverse_rcond"]))
    fsonic = 0.5 * (sx.T @ residual @ sx + (sx.T @ residual @ sx).T)

    def metrics(field):
        freqs, modes, _ = _frequency_set(base + b.T @ field @ b, mp2)
        oi, ri = np.argsort(freqs), np.argsort(ref_freq)
        delta = freqs[oi] - ref_freq[ri]
        a = modes[oi].reshape(len(oi), -1); c = ref_modes[ri].reshape(len(ri), -1)
        a /= np.linalg.norm(a, axis=1)[:, None]; c /= np.linalg.norm(c, axis=1)[:, None]
        overlap = np.abs(a @ c.T)
        return {
            "frequency_rms_cm-1": float(np.sqrt(np.mean(delta**2))),
            "frequency_mae_cm-1": float(np.mean(np.abs(delta))),
            "frequency_max_abs_cm-1": float(np.max(np.abs(delta))),
            "mean_mode_overlap": float(np.mean(np.max(overlap, axis=1))),
            "minimum_mode_overlap": float(np.min(np.max(overlap, axis=1))),
        }

    scan = []
    diagonal = np.diag(np.diag(fsonic))
    for threshold in args.thresholds:
        field = diagonal.copy(); selected = set()
        degenerate_pairs = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                denominator = abs(fsonic[i, i] - fsonic[j, j])
                if denominator <= 1.0e-14:
                    degenerate_pairs.append([labels[i], labels[j]])
                    selected.add((i, j))
                elif abs(fsonic[i, j]) / denominator >= threshold:
                    selected.add((i, j))
        for i, j in selected:
            field[i, j] = field[j, i] = fsonic[i, j]
        row = {"threshold": threshold, "coupling_count": len(selected), "degenerate_denominator_count": len(degenerate_pairs), "degenerate_denominator_pairs": degenerate_pairs}
        row.update(metrics(field)); scan.append(row)
    args.output.write_text(json.dumps({
        "schema": "matrix.zaff.saccharin_sonic_coupling_scan.v1",
        "sonic_coordinate_count": len(items),
        "sonic_rank": int(np.linalg.matrix_rank(sonic_x, tol=1.0e-10)),
        "definition": "absolute ratio |Kij/(Kii-Kjj)|; zero denominators are retained",
        "scan": scan,
    }, indent=2) + "\n")
    print(json.dumps(scan, indent=2))


if __name__ == "__main__":
    main()
