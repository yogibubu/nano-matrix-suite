"""Re-reduce committed H2S benchmark inputs from the archived moment checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
from matrix_rovib import reduce_watson_series
from matrix_rovib.ram import CM1_TO_MHZ
from matrix_rovib.native_rotor import angular_momentum_operators


def unreduced_levels(grouped, j, scale, taylor_scale):
    axes = angular_momentum_operators(j, "Ir")
    identity = np.eye(2*j+1, dtype=complex)
    matrix = np.zeros_like(identity)
    words = {(): identity}
    for p, blocks in grouped.items():
        for degree, terms in blocks.items():
            for word, c in terms.items():
                if word not in words:
                    op = identity
                    for a in word:
                        op = op @ axes[a]
                    words[word] = op
                matrix += scale**degree * taylor_scale**p * c * words[word]
    return np.linalg.eigvalsh((matrix + matrix.conj().T) / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    host = socket.getfqdn().lower()
    if host not in {"oracle.sns.it", "mac-2.homenet.telecomitalia.it"}:
        raise SystemExit("Run on a verified compute host")
    identity = json.loads((args.archive / "identity.json").read_text())
    if (identity["taylor_order"], identity["angular_order"]) != (6, 8):
        raise ValueError("the archived H2S control requires P=6 and N=8")
    keys = [(coord, state) for coord in ("rectilinear", "curvilinear") for state in ("ground", "bend")]
    results = {}
    series = {}
    report = {"host": host, "identity": identity, "contractions_recomputed": 0, "levels": {}, "contact_error_Hz_at_J5": {}, "states": {}}
    for coord, state in keys:
        case = f"{coord}_{state}"
        raw = args.archive / f"{case}_moments.npz"
        grouped = {}
        with np.load(raw) as checkpoint:
            for p, w, v in zip(checkpoint["orders"], checkpoint["words"], checkpoint["values"], strict=True):
                word = tuple(map(int, w.split(","))) if w else ()
                grouped.setdefault(int(p), {}).setdefault(len(word), {})[word] = complex(v) * CM1_TO_MHZ
        for reduction in ("A", "S"):
            for rep in ("Ir", "IIIr"):
                key = coord, state, reduction, rep
                series[key] = reduce_watson_series(
                    grouped, taylor_order=6, maximum_order=8, tolerance=1e-12,
                    reduction=reduction, representation=rep,
                )
                results[key] = series[key].evaluate()
        prefix = (coord, state)
        baseline = results[prefix + ("A", "Ir")]
        report["states"][case] = {
            "checkpoint_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "coefficients_MHz": {f"{r},{p}": results[prefix + (r, p)].coefficients().tolist()
                                 for r in ("A", "S") for p in ("Ir", "IIIr")},
        }
        report["contact_error_Hz_at_J5"][case] = {}
        for scale in (1., .25, .125):
            independent = unreduced_levels(grouped, 5, scale, scale)
            report["contact_error_Hz_at_J5"][case][str(scale)] = {
                f"{r},{p}": float(1e6 * np.max(abs(
                    np.linalg.eigvalsh(series[prefix + (r, p)].evaluate(taylor_scale=scale).hamiltonian(5, scale=scale))
                    - independent
                ))) for r in ("A", "S") for p in ("Ir", "IIIr")
            }
        report["levels"][case] = {
            f"{r},{p}": {str(j): float(1e6 * np.max(abs(
                np.linalg.eigvalsh(results[prefix + (r, p)].hamiltonian(j))
                - np.linalg.eigvalsh(baseline.hamiltonian(j))
            ))) for j in (0, 1, 2, 5, 10)}
            for r, p in (("A", "IIIr"), ("S", "Ir"), ("S", "IIIr"))
        }
    report["coordinate_maximum_coefficient_difference_cm-1"] = {
        f"{r},{p}": float(max(
            np.max(abs(results["rectilinear", state, r, p].coefficients()[4:]
                       - results["curvilinear", state, r, p].coefficients()[4:]))
            for state in ("ground", "bend")
        ) / CM1_TO_MHZ)
        for r in ("A", "S") for p in ("Ir", "IIIr")
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
