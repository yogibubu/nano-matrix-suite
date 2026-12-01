"""Apply the versioned large-amplitude branch to glycine-I's saved DVR."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_trinity.coordinate_gauge import assess_large_amplitude_dvr

ROOT = Path(__file__).resolve().parent


def run() -> dict:
    scan_path = ROOT / "torsion_dvr_relaxed.json"
    comparison_path = ROOT / "comparison_c1_corrected.json"
    scan = json.loads(scan_path.read_text())
    comparison = json.loads(comparison_path.read_text())
    mode = int(scan["mode"]) - 1
    harmonic_saved = float(scan["harmonic_mode_cm"])
    harmonic_final = float(comparison["esalci"]["harmonic_cm"][mode])
    if abs(harmonic_saved - harmonic_final) > 0.01:
        raise ValueError("DVR and final glycine harmonic mode do not agree")
    norms = scan["cubic_cross_mode_norm_cm"]
    assessment = assess_large_amplitude_dvr(
        mode=mode, harmonic_cm=harmonic_final,
        potential_intermode_norm_native_cm=float(norms["esalci"]),
        potential_intermode_norm_reference_cm=float(norms["esalcc"]),
        dvr_levels_relative_cm=np.asarray(scan["dvr_levels_relative_to_ground_cm"]),
        path_mode_overlap=float(scan["mass_weighted_path_overlap"]),
        grid_gap_difference_cm=float(scan["coarse_to_fine_first_gap_difference_cm"]),
        grid_ir_difference_km_mol=float(scan[
            "coarse_to_fine_first_ir_difference_km_mol"]),
    )
    assessment["molecule"] = "glycine I"
    assessment["method"] = scan["method"]
    assessment["source"] = {
        name: {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in (("dvr", scan_path), ("comparison", comparison_path))
    }
    assessment["harmonic_source_difference_cm"] = harmonic_saved - harmonic_final
    return assessment


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    result = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)
    else:
        print(result, end="")
