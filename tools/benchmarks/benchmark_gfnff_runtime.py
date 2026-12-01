#!/usr/bin/env python3
"""Compare resident GFN-FF revisions with identical one-thread workloads.

The default input is the libxtb water parity fixture. Replicas are synthetic
kernel workloads, not a chemically complete cluster force field (no new
inter-water H-bond parameters are inferred). For chemical benchmarks pass a
complete compiled GFN-FF model JSON and its XYZ geometry. Run this script
against each source revision using PYTHONPATH; compare energy/gradient as
well as timings. No optimizer or electronic-structure process is launched.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import inspect
import json
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from matrix_zaff.gfnff_runtime import GFNFFDynamicsRuntime
from matrix_zaff.native_kernels import native_zaff_build_info
from matrix_zaff.nonbonded import BOHR_TO_ANGSTROM


def water_workload(root: Path, copies: int):
    path = root / "tests/test_matrix_gfnff_libxtb_parity.py"
    spec = importlib.util.spec_from_file_location("gfnff_reference_fixture", path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    model = copy.deepcopy(fixture._complete_water_model())
    if copies == 1:
        return model, fixture.XYZ_BOHR.copy()

    def tile(record, keys):
        for key in keys:
            record[key] = np.concatenate([np.asarray(record[key])] * copies).tolist()

    def indices(record, keys):
        for key in keys:
            values = np.asarray(record[key], dtype=int)
            record[key] = np.concatenate([values + 3 * i for i in range(copies)]).tolist()

    model["atoms"] = list(model["atoms"]) * copies
    model["bonds"] = [
        {**bond, "atoms": [atom + 3 * i for atom in bond["atoms"]]}
        for i in range(copies) for bond in model["bonds"]
    ]
    tile(model["gfnff_coordination"], ["covalent_radii_angstrom"])
    eeq = model["gfnff_eeq"]
    tile(eeq, ["electronegativities_hartree", "cn_coefficients_hartree",
               "gaussian_alpha_bohr2", "hardness_hartree", "fragment_charges"])
    eeq["fragment_ids"] = np.repeat(np.arange(copies), 3).tolist()
    tile(model["gfnff_d3_two_body"], ["atomic_numbers", "zeta_factors", "sqrt_z_r4_over_r2"])
    repulsion = model["gfnff_repulsion"]
    indices(repulsion, ["bonded_pairs", "scale_override_pairs"])
    tile(repulsion, ["bonded_amplitudes_hartree_bohr", "bonded_exponents_per_bohr3over2",
                     "nonbonded_amplitude_factors", "nonbonded_exponent_factors",
                     "nonbonded_class_codes", "scale_override_values"])
    indices(model["gfnff_valence"], ["angle_atoms"])
    tile(model["gfnff_valence"], ["angle_parameters"])
    width = int(np.ceil(copies ** (1 / 3)))
    offsets = np.asarray([(i % width, (i // width) % width, i // width**2)
                          for i in range(copies)]) * 10.0
    return model, np.concatenate([fixture.XYZ_BOHR + offset for offset in offsets])


def measure(model, xyz, repeats):
    runtime = GFNFFDynamicsRuntime(model)
    start = time.perf_counter()
    runtime.evaluate(xyz)
    cold = time.perf_counter() - start
    for i in range(2):
        runtime.evaluate(xyz + 1e-3 * np.sin(np.arange(xyz.size).reshape(xyz.shape) + i))
    samples, energies, gradients = [], [], []
    for i in range(repeats):
        point = xyz + 1e-3 * np.sin(np.arange(xyz.size).reshape(xyz.shape) + i)
        start = time.perf_counter()
        result = runtime.evaluate(point)
        samples.append(time.perf_counter() - start)
        energies.append(result.energy_hartree)
        gradients.append(result.gradient_hartree_per_bohr.tolist())
    output = {
        "atoms": len(xyz), "cold_evaluation_seconds": cold,
        "median_seconds": statistics.median(samples), "samples_seconds": samples,
        "energies_hartree": energies, "gradients_hartree_per_bohr": gradients,
        "execution": dict(result.execution),
    }
    if "profile" in inspect.signature(GFNFFDynamicsRuntime).parameters:
        profiled = GFNFFDynamicsRuntime(model, profile=True)
        profiled.evaluate(xyz)
        output["warm_component_seconds"] = profiled.evaluate(xyz).execution["component_seconds"]
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--replicas", type=int, nargs="+", default=[1, 8, 32, 128])
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--xyz", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.replicas):
        parser.error("repeats and replica counts must be positive")
    if bool(args.model) != bool(args.xyz):
        parser.error("--model and --xyz must be supplied together")
    if args.model:
        model = json.loads(args.model.read_text())
        lines = args.xyz.read_text().splitlines()
        rows = [line.split() for line in lines[2:2 + int(lines[0])]]
        if tuple(row[0] for row in rows) != tuple(model["atoms"]):
            parser.error("XYZ atoms do not match the compiled model")
        xyz = np.asarray([row[1:4] for row in rows], dtype=float) / BOHR_TO_ANGSTROM
        workloads = [(model, xyz)]
        label = "compiled_gfnff_model"
    else:
        workloads = [water_workload(args.fixture_root, copies) for copies in args.replicas]
        label = "water_parity_and_synthetic_replica_kernel_workloads"
    with threadpool_limits(limits=1):
        results = [measure(model, xyz, args.repeats) for model, xyz in workloads]
        report = {
            "schema": "matrix.gfnff.runtime-benchmark.v1", "workload": label,
            "host": platform.node(), "python": platform.python_version(),
            "native": native_zaff_build_info(), "threads": 1,
            "numerical_backend": os.environ.get("MATRIX_NUMERICAL_BACKEND", "auto"),
            "threadpools": threadpool_info(), "results": results,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
