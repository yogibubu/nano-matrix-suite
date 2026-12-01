#!/usr/bin/env python3
"""Compile and time a representative energy-gradient network with Core ML."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_mifune import (  # noqa: E402
    CoreMLNeuralEnergyGradientSurrogate,
    ane_acceleration_info,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--atoms", type=int, default=384)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if min(args.atoms, args.hidden, args.repeats) < 1:
        parser.error("benchmark sizes must be positive")

    import coremltools as ct
    import torch

    class Probe(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            width = 3 * args.atoms
            self.trunk = torch.nn.Sequential(
                torch.nn.Linear(width, args.hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(args.hidden, args.hidden),
                torch.nn.SiLU(),
            )
            self.energy = torch.nn.Linear(args.hidden, 1)
            self.gradient = torch.nn.Linear(args.hidden, width)

        def forward(self, coordinates):
            hidden = self.trunk(torch.flatten(coordinates, 1))
            return self.energy(hidden), self.gradient(hidden).reshape(
                -1,
                args.atoms,
                3,
            )

    example = torch.zeros((1, args.atoms, 3), dtype=torch.float32)
    traced = torch.jit.trace(Probe().eval(), example)
    compile_start = time.perf_counter()
    converted = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[
            ct.TensorType(
                name="coordinates",
                shape=example.shape,
                dtype=np.float32,
            )
        ],
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    conversion_seconds = time.perf_counter() - compile_start
    output_names = [
        value.name for value in converted.get_spec().description.output
    ]
    if len(output_names) != 2:
        raise RuntimeError("Core ML probe did not preserve both outputs")
    coordinates = np.zeros((args.atoms, 3), dtype=float)
    with tempfile.TemporaryDirectory(prefix="matrix-ane-audit-") as temporary:
        model_path = Path(temporary) / "probe.mlpackage"
        converted.save(model_path)
        surrogate = CoreMLNeuralEnergyGradientSurrogate(
            model_path,
            args.atoms,
            "coordinates",
            output_names[0],
            output_names[1],
        )
        surrogate.energy_gradient(coordinates)
        timings = []
        for repeat in range(args.repeats):
            trial = coordinates.copy()
            trial[0, 0] = np.float64(repeat + 1) * 1.0e-7
            start = time.perf_counter()
            surrogate.energy_gradient(trial)
            timings.append(time.perf_counter() - start)
    print(
        json.dumps(
            {
                "schema": "matrix.mifune.ane_benchmark.v1",
                "acceleration": ane_acceleration_info(),
                "atoms": args.atoms,
                "hidden_width": args.hidden,
                "conversion_seconds": conversion_seconds,
                "median_inference_seconds": float(np.median(timings)),
                "compute_units": "CPU_AND_NE",
                "correction_policy": (
                    "mandatory float64 ExactMinusSurrogate on a slower "
                    "r-RESPA clock"
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
