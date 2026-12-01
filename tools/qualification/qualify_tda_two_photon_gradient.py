#!/usr/bin/env python3
"""Benchmark the complete molecular global-adjoint TDA 2PA gradient."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "matrix.fast_tda.two_photon_gradient_qualification.v1"
CASES = {
    "water": ROOT / "benchmarks/xtb_hessian_transferability/artifacts/water/optimized.xyzin",
    "formaldehyde": ROOT / "benchmarks/xtb_hessian_transferability/artifacts/formaldehyde/optimized.xyzin",
    "formamide": ROOT / "benchmarks/xtb_hessian_transferability/artifacts/formamide/optimized.xyzin",
    "acetic-acid": ROOT / "benchmarks/xtb_hessian_transferability/artifacts/acetic_acid/optimized.xyzin",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "docs/science/data/fast-tda-two-photon-gradient-qualification-v1.json"
        ),
    )
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        raise SystemExit("repeats must be positive")

    from matrix_chem import read_xyzin_geometry
    from matrix_core import resolve_keymaker_protocol
    from matrix_gfn2 import GFN2Calculator

    protocol = resolve_keymaker_protocol("fast-tda-two-photon-gradient.v1")
    records = []
    for name, path in CASES.items():
        geometry = read_xyzin_geometry(path)
        timings = []
        result = None
        for _ in range(arguments.repeats):
            calculator = GFN2Calculator(geometry.atoms, temperature_kelvin=0.0)
            started = time.perf_counter()
            result = calculator.evaluate_tda_two_photon_gradient(
                geometry.coordinates_angstrom,
                target_state=0,
                spectral_range_ev=20.0,
            )
            timings.append(time.perf_counter() - started)
        assert result is not None
        records.append(
            {
                "system": name,
                "atoms": len(geometry.atoms),
                "cartesian_directions": 3 * len(geometry.atoms),
                "median_seconds": float(np.median(timings)),
                "strength_au": float(result.response.isotropic_strength_au),
                "maximum_response_residual": float(result.maximum_response_residual),
                "maximum_cpscf_residual": float(result.maximum_cpscf_residual),
                "translation_residual_au_per_bohr": float(
                    np.max(
                        np.abs(
                            np.sum(result.strength_gradient_au_per_bohr, axis=0)
                        )
                    )
                ),
                "global_krylov_solves": 12,
                "directional_krylov_solves_avoided": 7 * 3 * len(geometry.atoms),
            }
        )
    document = {
        "schema": SCHEMA,
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "system": platform.system(),
        },
        "keymaker": {
            "protocol_id": protocol.protocol_id,
            "manifest_version": protocol.manifest_version,
            "sha256": protocol.sha256,
        },
        "algorithm": (
            "three physical responses, three shifted adjoints, and six symmetric "
            "root adjoints followed by Cartesian derivative contractions"
        ),
        "records": records,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(arguments.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
