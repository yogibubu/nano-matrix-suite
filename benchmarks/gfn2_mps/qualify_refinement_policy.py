"""Matched persistent CPU/canonical/occupied/automatic complete-call comparison."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import argparse

from qualify import ROOT, calculator, measured_call, nve, water_cluster


@contextmanager
def refinement(mode):
    old = os.environ.get("MATRIX_GFN2_MPS_REFINE_OCCUPIED")
    os.environ["MATRIX_GFN2_MPS_REFINE_OCCUPIED"] = mode
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("MATRIX_GFN2_MPS_REFINE_OCCUPIED", None)
        else:
            os.environ["MATRIX_GFN2_MPS_REFINE_OCCUPIED"] = old


def main():
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from matrix_gfn2.refinement_policy import runtime_fingerprint
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--waters", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.waters) < 1 or args.repeats < 3:
        parser.error("positive sizes and at least three repeats are required")
    torch.set_num_threads(1)
    report = {"schema": "matrix.gfn2.refinement-qualification.v1",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "fingerprint": runtime_fingerprint(), "host_threads": 1,
              "cases": [], "source_hashes": {
                  f: hashlib.sha256((ROOT/"packages/matrix-gfn2/src/matrix_gfn2"/f).read_bytes()).hexdigest()
                  for f in ("calculator.py", "density_solver.py", "resident_mps.py", "refinement_policy.py",
                            "data/mps_refinement_policy.json")}}
    modes = {"cpu": "auto", "canonical": "0", "occupied": "1", "auto": "auto"}

    def call(calc, xyz, route):
        with refinement(modes[route]):
            return measured_call(calc, xyz, "cpu" if route == "cpu" else "mps")

    with threadpool_limits(limits=1):
        for count in args.waters:
            atoms, xyz = water_cluster(count)
            calcs = {route: calculator(atoms) for route in modes}
            cold = {route: call(calc, xyz, route)[0] for route, calc in calcs.items()}
            samples = []
            for step in range(args.repeats):
                coords = xyz.copy()
                coords[:, 2] += 1e-4*(step+1)*np.cos(np.arange(len(atoms)))
                routes = list(modes)
                routes = routes[step % len(routes):]+routes[:step % len(routes)]
                values = {route: call(calcs[route], coords, route) for route in routes}
                reference = values["cpu"][0]
                samples.append({route: {"seconds": seconds,
                    "energy_error_hartree": abs(value.energy_hartree-reference.energy_hartree),
                    "gradient_error_hartree_per_bohr": float(np.max(abs(value.gradient_hartree_per_bohr-reference.gradient_hartree_per_bohr))),
                    "execution": value.telemetry.accelerator_execution,
                } for route, (value, seconds) in values.items()})
            c = {"orbitals": 6*count, "atoms": 3*count, "samples": samples,
                 "cold_energy_errors": {r: abs(v.energy_hartree-cold["cpu"].energy_hartree) for r, v in cold.items()},
                 "cold_gradient_errors": {r: float(np.max(abs(v.gradient_hartree_per_bohr-cold["cpu"].gradient_hartree_per_bohr))) for r, v in cold.items()},
                 "medians": {r: median(s[r]["seconds"] for s in samples) for r in modes}}
            report["cases"].append(c)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2))
            print(json.dumps({"orbitals": c["orbitals"], "medians": c["medians"]}), flush=True)
        with refinement("auto"):
            report["nve"] = [nve(r, 12, .1) for r in ("cpu", "mps")]
            report["nve_half_step"] = [nve(r, 24, .05) for r in ("cpu", "mps")]
    report["accuracy_passed"] = all(
        all(v < 1e-8 for v in c["cold_energy_errors"].values())
        and all(v < 2e-6 for v in c["cold_gradient_errors"].values())
        and all(s[r]["energy_error_hartree"] < 1e-8
                and s[r]["gradient_error_hartree_per_bohr"] < 2e-6 for s in c["samples"] for r in modes)
        for c in report["cases"])
    report["nve_passed"] = all(abs(report[k][0]["energy_span_hartree"]-report[k][1]["energy_span_hartree"]) < 1e-6
                               for k in ("nve", "nve_half_step"))
    report["auto_policy_passed"] = all(s["auto"]["execution"]["fp64_refinement"] == "canonical"
        and s["auto"]["execution"]["fp64_refinement_reason"] == "canonical-cost-preferred"
        for c in report["cases"] for s in c["samples"])
    args.output.write_text(json.dumps(report, indent=2))
    if not (report["accuracy_passed"] and report["nve_passed"] and report["auto_policy_passed"]):
        raise RuntimeError("automatic-refinement qualification failed")


if __name__ == "__main__":
    main()
