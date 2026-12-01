#!/usr/bin/env python3
"""Track three identified B3LYP valence states through virtual truncation.

Use twelve candidate roots per window, so a target moving beyond the first
six roots is not mistaken for a missing virtual configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from qualify_imported_ohno_tda import (
    ROOT, np, ImportedTDAReference, ImportedTDASelection, OhnoTDAParameters,
    imported_ohno_tda, expanded, EV,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    targets = []
    for system, root, character in (("formaldehyde", 1, "n_to_pi_star"),
                                     ("ethylene", 5, "bright_pi_to_pi_star"),
                                     ("acrolein", 1, "n_to_pi_star")):
        folder = args.results / f"{system}_b3lyp"
        reference = ImportedTDAReference.from_npz(folder / "reference.npz")
        params = OhnoTDAParameters(.2, extent_exchange_damping=0)
        full = imported_ohno_tda(reference, parameters=params, selection=ImportedTDASelection(2000),
                                 roots=12, tolerance_hartree=1e-9, maximum_iterations=300, maximum_subspace=100)
        vector = expanded(full, reference.coefficients.shape[1])[root - 1]
        case = json.loads((folder / "result.json").read_text())
        assigned = next(m for m in case["backend_tda"]["matched_from_ohno"] if m["root"] == root)
        record = {"system": system, "character": character, "full_root": root,
                  "full_energy_ev": float(full.excitation_energies_hartree[root - 1] * EV),
                  "full_oscillator_strength": float(full.oscillator_strengths[root - 1]),
                  "backend_assignment": assigned,
                  "backend_energy_ev": case["backend_tda"]["roots_ev"][assigned["reference_root"] - 1],
                  "windows": []}
        for window in (10, 15, 20, 30, 50, 75, 100):
            run = imported_ohno_tda(reference, parameters=params, selection=ImportedTDASelection(window),
                                    roots=12, tolerance_hartree=1e-9, maximum_iterations=300, maximum_subspace=100)
            overlaps = np.abs(expanded(run, reference.coefficients.shape[1]) @ vector)
            best = int(np.argmax(overlaps))
            margin = float(overlaps[best] - np.max(np.delete(overlaps, best), initial=0))
            record["windows"].append({"window_ev": window,
                "nvirtual": len(run.retained_virtual_orbitals), "root": best + 1,
                "energy_ev": float(run.excitation_energies_hartree[best] * EV),
                "difference_from_full_ev": float((run.excitation_energies_hartree[best]
                    - full.excitation_energies_hartree[root - 1]) * EV),
                "overlap": float(overlaps[best]), "margin": margin,
                "reliable": bool(overlaps[best] >= .7 and margin >= .1),
                "converged": run.converged})
        targets.append(record)
    result = {"targets": targets, "qualification": "same-reference normalized amplitude overlaps",
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (Path(__file__), ROOT / "packages/matrix-gfn2/src/matrix_gfn2/imported_tda.py")}}
    (args.results / "valence_targets.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(targets, indent=2))


if __name__ == "__main__":
    main()
