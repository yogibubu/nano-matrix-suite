"""Resource-bounded Apple FP32 SCC accuracy, latency and NVE qualification.

Run from the checkout: python benchmarks/gfn2_mps/qualify.py --output report.json
All elapsed times include transfers, synchronization, preparation and the
final FP64 SCF and analytic gradient. Repeated coordinates are displaced so
the calculator result cache cannot produce artificial speedups.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
for package in ("matrix-gfn2", "matrix-numerics", "matrix-qm"):
    sys.path.insert(0, str(ROOT / "packages" / package / "src"))

import numpy as np
from matrix_gfn2 import GFN2Calculator


@contextmanager
def execution(device):
    previous = os.environ.get("MATRIX_GFN2_DEVICE")
    os.environ["MATRIX_GFN2_DEVICE"] = device
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("MATRIX_GFN2_DEVICE", None)
        else:
            os.environ["MATRIX_GFN2_DEVICE"] = previous


def water_cluster(count):
    water = np.asarray(((0., 0., 0.), (.758602, 0., .504284), (-.758602, 0., .504284)))
    side = int(np.ceil(count**(1/3)))
    grid = np.asarray([(i, j, k) for i in range(side) for j in range(side)
                       for k in range(side)], dtype=float)[:count]*3.5
    xyz = np.concatenate([water + center for center in grid])
    return ("O", "H", "H")*count, xyz


def calculator(atoms):
    return GFN2Calculator(
        atoms, density_solver="diagonalization", diagonalizer_backend="numpy",
        scf_energy_tolerance_hartree=1e-10, scf_mixer_tolerance=1e-8,
        maximum_scf_iterations=200,
    )


def measured_call(calc, xyz, device):
    import torch
    previous = os.environ.get("MATRIX_GFN2_MPS_REFINE_OCCUPIED")
    if device == "fresh":
        calc._mps_context = None
        os.environ["MATRIX_GFN2_MPS_REFINE_OCCUPIED"] = "0"
    try:
        with execution("mps" if device == "fresh" else device):
            torch.mps.synchronize()
            start = perf_counter()
            value = calc.evaluate(xyz, compute_bond_orders=False)
            torch.mps.synchronize()
            seconds = perf_counter()-start
    finally:
        if previous is None:
            os.environ.pop("MATRIX_GFN2_MPS_REFINE_OCCUPIED", None)
        else:
            os.environ["MATRIX_GFN2_MPS_REFINE_OCCUPIED"] = previous
    if not value.converged:
        raise RuntimeError("unconverged SCF in qualification")
    return value, seconds


def benchmark_case(count, repeats, *, molecule=None, compare_fresh=False):
    atoms, xyz = water_cluster(count) if molecule is None else molecule
    cpu, gpu = calculator(atoms), calculator(atoms)
    reference, cpu_cold = measured_call(cpu, xyz, "cpu")
    accelerated, gpu_cold = measured_call(gpu, xyz, "mps")
    fresh = calculator(atoms) if compare_fresh else None
    if fresh is not None:
        measured_call(fresh, xyz, "fresh")
    samples = []
    for step in range(repeats):
        displaced = xyz.copy()
        displaced[:, 2] += 1e-4*(step+1)*np.cos(np.arange(len(atoms)))
        # Alternate execution order to reduce systematic thermal bias.
        pair = (("cpu", cpu), ("mps", gpu)) if step % 2 == 0 else (("mps", gpu), ("cpu", cpu))
        if fresh is not None:
            pair = pair+(("fresh", fresh),) if step % 2 == 0 else (("fresh", fresh),)+pair
        values = {name: measured_call(calc, displaced, name) for name, calc in pair}
        c, ct = values["cpu"]
        g, gt = values["mps"]
        samples.append({
            "cpu_seconds": ct, "mps_seconds": gt,
            "energy_error_hartree": abs(g.energy_hartree-c.energy_hartree),
            "gradient_error_hartree_per_bohr": float(np.max(np.abs(
                g.gradient_hartree_per_bohr-c.gradient_hartree_per_bohr))),
            "cpu_iterations": c.iterations, "host_polishing_iterations": g.iterations,
            "execution": g.telemetry.accelerator_execution,
        })
        if fresh is not None:
            samples[-1]["fresh_mps_seconds"] = values["fresh"][1]
            samples[-1]["fresh_execution"] = values["fresh"][0].telemetry.accelerator_execution
            f = values["fresh"][0]
            samples[-1]["fresh_energy_error_hartree"] = abs(f.energy_hartree-c.energy_hartree)
            samples[-1]["fresh_gradient_error_hartree_per_bohr"] = float(np.max(np.abs(
                f.gradient_hartree_per_bohr-c.gradient_hartree_per_bohr)))
    ct, gt = median(s["cpu_seconds"] for s in samples), median(s["mps_seconds"] for s in samples)
    record = {
        "waters": count if molecule is None else None, "atoms": len(atoms),
        "orbitals": len(cpu._basis_template.spherical_atom),
        "cpu_cold_seconds": cpu_cold, "mps_cold_seconds": gpu_cold,
        "cold_execution": accelerated.telemetry.accelerator_execution,
        "cold_energy_error_hartree": abs(accelerated.energy_hartree-reference.energy_hartree),
        "cold_gradient_error_hartree_per_bohr": float(np.max(np.abs(
            accelerated.gradient_hartree_per_bohr-reference.gradient_hartree_per_bohr))),
        "cpu_median_seconds": ct, "mps_median_seconds": gt, "speedup": ct/gt,
        "samples": samples,
    }
    if fresh is not None:
        record["fresh_mps_median_seconds"] = median(s["fresh_mps_seconds"] for s in samples)
        record["persistent_vs_fresh_speedup"] = record["fresh_mps_median_seconds"]/gt
    return record


def nve(device, steps, timestep_fs):
    atoms, xyz = water_cluster(1)
    masses = np.asarray((15.999, 1.008, 1.008))*1822.888486209
    rng = np.random.default_rng(20261020)
    velocity = rng.normal(size=(3, 3))*np.sqrt(3.166811563e-6*300/masses[:, None])
    velocity -= (masses[:, None]*velocity).sum(0)/masses.sum()
    xyz = xyz/0.529177210903
    dt = timestep_fs/0.024188843265857
    calc = calculator(atoms)
    result, _ = measured_call(calc, xyz*0.529177210903, device)
    gradient = result.gradient_hartree_per_bohr
    records = []
    for step in range(steps+1):
        records.append({"step": step, "total_energy_hartree": float(
            result.energy_hartree + 0.5*np.sum(masses[:, None]*velocity**2)),
            "execution": result.telemetry.accelerator_execution})
        if step == steps:
            break
        velocity -= 0.5*dt*gradient/masses[:, None]
        xyz += dt*velocity
        result, _ = measured_call(calc, xyz*0.529177210903, device)
        gradient = result.gradient_hartree_per_bohr
        velocity -= 0.5*dt*gradient/masses[:, None]
    energies = np.asarray([r["total_energy_hartree"] for r in records])
    return {"device": device, "steps": steps, "timestep_fs": timestep_fs,
            "energy_span_hartree": float(np.ptp(energies)), "records": records}


def main():
    import torch
    from threadpoolctl import threadpool_limits
    parser = argparse.ArgumentParser()
    parser.add_argument("--waters", nargs="+", type=int, default=[1, 4, 16, 32])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--nve-steps", type=int, default=12)
    parser.add_argument("--molecules", action="store_true")
    parser.add_argument("--compare-fresh", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="reuse completed cases only with matching sources, hardware and thresholds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.waters) < 1 or args.nve_steps < 0:
        parser.error("positive sizes/repeats and nonnegative NVE steps are required")
    if not torch.backends.mps.is_available():
        raise RuntimeError("qualification requires real Apple MPS")
    torch.set_num_threads(1)
    # Initialize the device before either cold calculator timing.
    _ = (torch.ones((2, 2), device="mps") @ torch.ones((2, 2), device="mps")).cpu()
    report = {
        "schema": "matrix.gfn2.mps.qualification.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
        "python": sys.version,
        "source": str(ROOT), "module": sys.modules["matrix_gfn2"].__file__,
        "resident_kernel_sha256": hashlib.sha256((ROOT/"packages/matrix-gfn2/src/matrix_gfn2/resident_mps.py").read_bytes()).hexdigest(),
        "source_hashes": {name: hashlib.sha256((ROOT/"packages/matrix-gfn2/src/matrix_gfn2"/name).read_bytes()).hexdigest()
                          for name in ("calculator.py", "resident_mps.py", "density_solver.py", "telemetry.py")},
        "host_threads": 1, "temperature_kelvin": 300,
        "scf_energy_tolerance_hartree": 1e-10, "scf_mixer_tolerance": 1e-8,
        "timing_includes": "geometry preparation, transfers, synchronization, GPU predictor, host FP64 SCF and analytic gradient",
        "cases": [],
    }
    from matrix_gfn2 import _gfn2_native
    report["native_extension_sha256"] = hashlib.sha256(Path(_gfn2_native.__file__).read_bytes()).hexdigest()
    report["native_source_sha256"] = hashlib.sha256((ROOT/"packages/matrix-gfn2/src/matrix_gfn2/_gfn2_native.cpp").read_bytes()).hexdigest()
    if args.resume:
        previous = json.loads(args.output.read_text())
        for key in ("hardware", "platform", "torch", "numpy", "python", "source_hashes",
                    "host_threads", "temperature_kelvin", "scf_energy_tolerance_hartree",
                    "scf_mixer_tolerance", "native_extension_sha256", "native_source_sha256"):
            if previous.get(key) != report[key]:
                raise ValueError(f"cannot resume a different qualification: {key}")
        if [case["waters"] for case in previous["cases"]] != args.waters[:len(previous["cases"])]:
            raise ValueError("completed sizes must be a prefix of requested sizes")
        for case in previous["cases"]:
            if len(case["samples"]) != args.repeats or (
                args.compare_fresh and "fresh_mps_median_seconds" not in case
            ):
                raise ValueError("cannot resume different repeats or control routes")
        report["cases"] = previous["cases"]
        report["resumed_from_created_utc"] = previous["created_utc"]

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+"\n")

    with threadpool_limits(limits=1):
        for count in args.waters:
            if any(case["waters"] == count for case in report["cases"]):
                continue
            case = benchmark_case(count, args.repeats, compare_fresh=args.compare_fresh)
            report["cases"].append(case)
            save()
            print(json.dumps({k: case[k] for k in ("atoms", "orbitals", "speedup")}), flush=True)
        if args.molecules:
            angle = np.arange(6)*np.pi/3
            benzene = np.vstack([np.column_stack((radius*np.cos(angle), radius*np.sin(angle),
                                                   np.zeros(6))) for radius in (1.397, 2.480)])
            lines = (ROOT/"tests/fixtures/nn_xtb_tiopronin.xyz").read_text().splitlines()
            fields = [line.split() for line in lines[2:2+int(lines[0])]]
            tiopronin = (tuple(f[0] for f in fields), np.asarray([f[1:4] for f in fields], dtype=float))
            report["molecules"] = []
            for name, molecule in (("benzene", (("C",)*6+("H",)*6, benzene)),
                                    ("tiopronin", tiopronin)):
                case = benchmark_case(0, args.repeats, molecule=molecule, compare_fresh=args.compare_fresh)
                case["name"] = name
                report["molecules"].append(case)
                save()
                print(json.dumps({"name": name, "speedup": case["speedup"]}), flush=True)
        if args.nve_steps:
            report["nve"] = [nve(device, args.nve_steps, 0.1) for device in ("cpu", "mps")]
            report["nve_half_step"] = [nve(device, 2*args.nve_steps, 0.05) for device in ("cpu", "mps")]
    checked_cases = report["cases"] + report.get("molecules", [])
    all_gpu = all(
        s["execution"] and s["execution"]["accepted_predictor"]
        for c in checked_cases for s in c["samples"])
    accelerated = [c["orbitals"] for c in report["cases"] if c["speedup"] > 1]
    report["all_recurrent_predictors_accepted"] = all_gpu
    report["all_predictors_accepted"] = all_gpu and all(c["cold_execution"]["accepted_predictor"] for c in checked_cases)
    report["observed_crossover_orbitals"] = min(accelerated) if accelerated else None
    report["maximum_energy_error_hartree"] = max(
        [s["energy_error_hartree"] for c in checked_cases for s in c["samples"]]
        + [c["cold_energy_error_hartree"] for c in checked_cases])
    report["maximum_gradient_error_hartree_per_bohr"] = max(
        [s["gradient_error_hartree_per_bohr"] for c in checked_cases for s in c["samples"]]
        + [c["cold_gradient_error_hartree_per_bohr"] for c in checked_cases])
    report["accuracy_passed"] = (report["maximum_energy_error_hartree"] < 1e-8
                                 and report["maximum_gradient_error_hartree_per_bohr"] < 2e-6)
    report["accuracy_passed"] = report["accuracy_passed"] and all(
        c["cold_energy_error_hartree"] < 1e-8 and c["cold_gradient_error_hartree_per_bohr"] < 2e-6
        for c in checked_cases)
    times = report["cases"]
    qualified = [c["orbitals"] for i, c in enumerate(times[:-1])
                 if all(x["speedup"] >= 1.1 for x in times[i:i+2])
                 and all(x["speedup"] > 1.0 for x in times[i:])]
    report["qualified_crossover_orbitals"] = min(qualified) if qualified else None
    report["automatic_selection_qualified"] = bool(qualified) and all_gpu and report["accuracy_passed"]
    if "nve" in report:
        report["nve_excess_span_hartree"] = report["nve"][1]["energy_span_hartree"]-report["nve"][0]["energy_span_hartree"]
        report["nve_half_step_excess_span_hartree"] = report["nve_half_step"][1]["energy_span_hartree"]-report["nve_half_step"][0]["energy_span_hartree"]
        report["nve_passed"] = (abs(report["nve_excess_span_hartree"]) < 1e-6
                                and abs(report["nve_half_step_excess_span_hartree"]) < 1e-6)
    save()


if __name__ == "__main__":
    main()
