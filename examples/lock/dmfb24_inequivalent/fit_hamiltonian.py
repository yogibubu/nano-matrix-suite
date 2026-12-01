#!/usr/bin/env python3
"""Fit every assigned 24DMFB line with the general two-LAM DVR Hamiltonian."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages" / "matrix-rovib" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from belgi_model import CM1_TO_MHZ, published_parameters  # noqa: E402
from matrix_rovib import (  # noqa: E402
    fit_lam_assigned_spectrum,
    lam_idiag_energy_order_level,
    ram_multi_top_surface,
    solve_lam_rotation,
)

SPECIES = {
    "00": "A/A",
    "10": "E+/A",
    "01": "A/E+",
    "11": "E+/E+",
    "12": "E+/E-",
}


def _selector(reference, row, side):
    J = int(row[f"J_{side}"])
    level = lam_idiag_energy_order_level(
        reference,
        J=J,
        Ka=int(row[f"Ka_{side}"]),
        Kc=int(row[f"Kc_{side}"]),
        lam_symmetry=SPECIES[row["species"]],
        torsional_state=0,
        anchor_symmetry="A/A",
    )
    return {
        "J": J,
        "Ka": level.Ka,
        "Kc": level.Kc,
        "torsional_state": 0,
        "lam_symmetry": level.lam_symmetry,
        "reference_index": level.index,
        "state_id": ":".join(
            (row["species"], str(J), str(level.Ka), str(level.Kc))
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-nfev", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "docs" / "reports" / "lock_dmfb24_full_hamiltonian_20261018.json",
    )
    args = parser.parse_args()
    source = Path(__file__).resolve().parent / "source" / "dmfb24_885_lines.csv"
    with source.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    surface = ram_multi_top_surface(published_parameters(), grid_sizes=(15, 15))
    reference = solve_lam_rotation(
        surface,
        j_values=range(13),
        lam_state_count=81,
        level_count=200,
        workers=args.workers,
    )
    observations = [
        {
            "label": row["line_id"],
            "frequency_MHz": float(row["observed_MHz"]),
            "uncertainty_MHz": float(row["uncertainty_MHz"]),
            "lower": _selector(reference, row, "lower"),
            "upper": _selector(reference, row, "upper"),
        }
        for row in rows
    ]
    initial_residuals = [
        (
            reference.blocks[item["upper"]["J"]].energies_MHz[
                item["upper"]["reference_index"]
            ]
            - reference.blocks[item["lower"]["J"]].energies_MHz[
                item["lower"]["reference_index"]
            ]
            - item["frequency_MHz"]
        )
        for item in observations
    ]
    variables = [
        {"name": "dA", "path": "R.offset.0.0", "initial": 0.0, "scale": 10.0,
         "lower": -500.0, "upper": 500.0},
        {"name": "dB", "path": "R.offset.1.1", "initial": 0.0, "scale": 5.0,
         "lower": -300.0, "upper": 300.0},
        {"name": "dC", "path": "R.offset.2.2", "initial": 0.0, "scale": 5.0,
         "lower": -300.0, "upper": 300.0},
        {"name": "dV31_cm-1", "path": "potential.fourier.one_minus_cos,constant.3,0",
         "initial": 0.0, "scale": 10.0, "lower": -150.0, "upper": 150.0,
         "multiplier": CM1_TO_MHZ},
        {"name": "dV32_cm-1", "path": "potential.fourier.constant,one_minus_cos.0,3",
         "initial": 0.0, "scale": 3.0, "lower": -15.0, "upper": 60.0,
         "multiplier": CM1_TO_MHZ},
        {"name": "dV12_cm-1", "path": "potential.fourier.one_minus_cos,one_minus_cos.3,3",
         "initial": 0.0, "scale": 1.0, "lower": -20.0, "upper": 20.0,
         "multiplier": CM1_TO_MHZ},
        {"name": "F_scale", "path": "F.scale", "initial": 1.0, "scale": 0.02,
         "lower": 0.7, "upper": 1.3},
        {"name": "rho_scale", "path": "rho.scale", "initial": 1.0, "scale": 0.02,
         "lower": 0.7, "upper": 1.3},
    ]
    resumed_from = None
    if args.resume is not None:
        checkpoint = json.loads(args.resume.read_text(encoding="utf-8"))
        checkpoint_values = {
            item["name"]: float(item["value"]) for item in checkpoint["variables"]
        }
        missing = [item["name"] for item in variables if item["name"] not in checkpoint_values]
        if missing:
            raise ValueError(f"fit checkpoint is missing variables: {missing}")
        for item in variables:
            item["initial"] = checkpoint_values[item["name"]]
        resumed_from = str(args.resume.resolve())
    predicates = [
        {"name": "qm-A", "path": "R.offset.0.0", "value": 3001.7 - 3007.7,
         "sigma": 6.0, "source": "B3LYP-D3BJ/6-311++G(d,p)"},
        {"name": "qm-B", "path": "R.offset.1.1", "value": 1282.4 - 1282.88,
         "sigma": 2.6, "source": "B3LYP-D3BJ/6-311++G(d,p)"},
        {"name": "qm-C", "path": "R.offset.2.2", "value": 908.6 - 909.3679,
         "sigma": 1.8, "source": "B3LYP-D3BJ/6-311++G(d,p)"},
        {"name": "qm-V31", "path": "potential.fourier.one_minus_cos,constant.3,0",
         "value": 203.4 - 233.92, "sigma": 20.0,
         "source": "B3LYP-D3BJ/6-311++G(d,p)"},
        {"name": "qm-V32", "path": "potential.fourier.constant,one_minus_cos.0,3",
         "value": 12.1 - 16.86, "sigma": 3.0,
         "source": "B3LYP-D3BJ/6-311++G(d,p)"},
        {"name": "qm-V12", "path": "potential.fourier.one_minus_cos,one_minus_cos.3,3",
         "value": -6.03 - (-6.529), "sigma": 1.0,
         "source": "B3LYP-D3BJ/6-311++G(d,p)"},
    ]
    started = time.perf_counter()
    result = fit_lam_assigned_spectrum(
        surface,
        {
            "schema": "matrix.lock.lam_spectral_fit.v1",
            "lam_states": 81,
            "levels_per_j": 200,
            "variables": variables,
            "predicates": predicates,
            "observations": observations,
            "options": {
                "tracking": "overlap",
                "tracking_degeneracy_tolerance": 1.0e-8,
                "tracking_max_steps": 16,
                "tracking_minimum_principal_overlap": 0.75,
                "jacobian_scheme": "hybrid",
                "basis_response_states": 18,
                "workers": args.workers,
                "jacobian_workers": args.workers,
                "block_workers": 1,
                "max_nfev": args.max_nfev,
                "loss": "soft_l1",
            },
        },
    )
    payload = result.to_dict()
    payload["benchmark"] = {
        "system": "2,4-dimethylfluorobenzene",
        "doi": "10.1039/D3CP04748B",
        "line_count": len(rows),
        "published_BELGI_rms_kHz": 4.5,
        "published_XIAM_rms_kHz": 549.1,
        "requested_max_nfev": args.max_nfev,
        "grid_sizes": [15, 15],
        "lam_states": 81,
        "initial_LOCK_DVR_rms_MHz": math.sqrt(
            sum(value * value for value in initial_residuals) / len(initial_residuals)
        ),
        "wall_seconds": time.perf_counter() - started,
        "resumed_from": resumed_from,
        "qualification": "not_equivalent" if not payload["success"] else "converged",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "metrics": payload["metrics"],
                      "benchmark": payload["benchmark"]}, indent=2))
    return 0 if payload["optimizer"]["status"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
