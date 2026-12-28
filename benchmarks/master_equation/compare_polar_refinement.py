"""Compare archived polar spectra, using the fitted functions exclusively."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys


def main():
    host = subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
    if host != "Mac Studio di Vincenzo":
        raise SystemExit("verified Mac Studio required")
    root = Path(__file__).resolve().parents[2]
    for source in sorted((root / "packages").glob("*/src")):
        sys.path.insert(0, str(source))
    import numpy as np
    from matrix_dvr.rational_periodic_eg import PositiveStiffnessPeriodicEG

    output = root / "molecular/output/master_equation/soft_motions"
    baseline = output.parent / "polar_minimax_reference"
    inputs = []
    data = []
    for folder in (baseline, output):
        model_path = folder / "fit_qualification.json"
        spectrum_path = folder / "fragment_COM_polar_DVR.npz"
        inputs.extend((model_path, spectrum_path))
        fit = next(row for row in json.loads(model_path.read_text())["profiles"]
                   if row["name"] == "fragment_COM_polar")
        data.append((fit, PositiveStiffnessPeriodicEG.from_dict(fit["model"]),
                     dict(np.load(spectrum_path))))
    old, new = data
    if not np.array_equal(old[2]["temperatures_K"], new[2]["temperatures_K"]):
        raise ValueError("matching thermal grids required")
    angles = np.linspace(-np.pi, np.pi, 4097)
    change = new[1].evaluate(angles) - old[1].evaluate(angles)
    result = dict(
        host=host,
        old_check_error_cm=old[0]["held_out_error_cm"],
        new_check_error_cm=new[0]["held_out_error_cm"],
        old_training_max_error_cm=old[0]["training_energy_max_error_cm"],
        new_training_max_error_cm=new[0]["training_energy_max_error_cm"],
        maximum_potential_change_cm=float(max(abs(change))),
        lowest_20_levels_max_change_cm=float(max(abs(
            new[2]["levels_cm"][:20]-old[2]["levels_cm"][:20]))),
        partition_max_relative_change=float(max(abs(np.expm1(
            new[2]["log_partition"]-old[2]["log_partition"])))),
        ground_level_cm=float(new[2]["levels_cm"][0]),
        new_source_evaluations=0,
        new_electronic_jobs=0,
        input_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in inputs},
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (output / "polar_minimax_comparison.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
