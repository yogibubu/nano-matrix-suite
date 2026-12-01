"""Compare variational local-space limits on one fixed transfer path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from symmetric_qim_dvr import HARTREE_TO_CM, solve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = [json.loads(path.read_text()) for path in args.inputs]
    first = data[0]
    modes = first["active_ts_modes"]
    reference_q = np.array([row["q"] for row in first["rows"]])
    electronic_offset = min(row["electronic_hartree"] for row in first["rows"])
    results = []
    for path, item in zip(args.inputs, data, strict=True):
        q = np.array([row["q"] for row in item["rows"]])
        if item["active_ts_modes"] != modes or not np.array_equal(q, reference_q):
            raise ValueError("models must use identical modes and transfer grid")
        if any(abs(a["electronic_hartree"] - b["electronic_hartree"]) > 1e-9
               for a, b in zip(first["rows"], item["rows"], strict=True)):
            raise ValueError("models must use identical electronic PES points")
        potential = np.array([
            (row["electronic_hartree"] - electronic_offset) * HARTREE_TO_CM
            + row["remaining_harmonic_zpe_cm"]
            + row["local_energies_cm"]["all_pairs"]
            for row in item["rows"]
        ])
        spectrum = solve(q, potential, 1.0, 1200)
        results.append({
            "source": str(path),
            "maximum_total_quanta": item["maximum_total_quanta"],
            "product_basis_size": item["product_basis_size"],
            "adiabatic_path_splitting_cm": spectrum["splitting_cm"],
            "local_energy_cm": [
                row["local_energies_cm"]["all_pairs"] for row in item["rows"]
            ],
        })
    output = {
        "method": "same-PES variational modal-cap comparison on the fixed transfer path",
        "active_ts_modes": modes,
        "q": reference_q.tolist(),
        "limitation": "adiabatic path diagnostic: no transverse-state kinetic transport or three-mode PES increments",
        "results": results,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for result in results:
        print(result["maximum_total_quanta"],
              result["adiabatic_path_splitting_cm"])


if __name__ == "__main__":
    main()
