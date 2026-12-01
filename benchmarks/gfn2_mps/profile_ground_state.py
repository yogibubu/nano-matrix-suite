"""Bounded, synchronized recurrent ground-state profile on Apple MPS."""
from dataclasses import asdict
import argparse
import cProfile
import hashlib
import io
import json
import os
from pathlib import Path
import pstats
from statistics import median

from qualify import ROOT, calculator, measured_call, water_cluster


def main():
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--waters", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disable-density-selection", action="store_true")
    parser.add_argument("--disable-orbital-transport", action="store_true")
    parser.add_argument("--disable-block-reuse", action="store_true")
    args = parser.parse_args()
    if min(args.waters) < 1 or args.repeats < 1:
        parser.error("sizes and repeats must be positive")
    options = {
        "MATRIX_GFN2_MPS_SELECT_DENSITY": not args.disable_density_selection,
        "MATRIX_GFN2_MPS_TRANSPORT_ORBITALS": not args.disable_orbital_transport,
        "MATRIX_GFN2_MPS_REUSE_BLOCKS": not args.disable_block_reuse,
    }
    for key, enabled in options.items():
        os.environ[key] = "1" if enabled else "0"
    torch.set_num_threads(1)
    records = []
    with threadpool_limits(limits=1):
        for count in args.waters:
            atoms, xyz = water_cluster(count)
            routes = {name: calculator(atoms) for name in ("cpu", "mps")}
            for name, calc in routes.items():
                measured_call(calc, xyz, name)
            samples = []
            for step in range(args.repeats):
                displaced = xyz.copy()
                displaced[:, 2] += 1e-4*(step+1)*np.cos(np.arange(len(atoms)))
                sample = {}
                for name in (routes if step % 2 == 0 else reversed(routes)):
                    value, seconds = measured_call(routes[name], displaced, name)
                    sample[name] = {"seconds": seconds, "telemetry": asdict(value.telemetry)}
                    sample[name]["energy"] = value.energy_hartree
                    sample[name]["gradient"] = value.gradient_hartree_per_bohr
                sample["energy_error"] = abs(sample["cpu"].pop("energy")-sample["mps"].pop("energy"))
                sample["gradient_error"] = float(np.max(np.abs(sample["cpu"].pop("gradient")-sample["mps"].pop("gradient"))))
                samples.append(sample)
            # Separate diagnostic profile: never mix profiled and timed calls.
            profiler = cProfile.Profile()
            displaced[:, 2] += 1e-4
            profiler.enable()
            measured_call(routes["mps"], displaced, "mps")
            profiler.disable()
            stream = io.StringIO()
            pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(45)
            record = {"waters": count, "orbitals": 6*count, "samples": samples,
                      "profile": stream.getvalue(),
                      "median_seconds": {route: median(s[route]["seconds"] for s in samples) for route in routes}}
            records.append(record)
            print(json.dumps({k: v for k, v in record.items() if k not in ("samples", "profile")}), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"records": records, "refinement_options": options, "source_hashes": {
                name: hashlib.sha256((ROOT/"packages/matrix-gfn2/src/matrix_gfn2"/name).read_bytes()).hexdigest()
                for name in ("calculator.py", "resident_mps.py", "density_solver.py", "multipole.py")}}, indent=2))


if __name__ == "__main__":
    main()
