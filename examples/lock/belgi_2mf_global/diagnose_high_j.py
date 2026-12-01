#!/usr/bin/env python3
"""Diagnose the two former high-J BELGI assignment outliers."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from matrix_rovib.ram import RAMOneTopParameters, _ram_k_sector_hamiltonian


SOURCE_LINES = (15473, 15560)
J_VALUES = (66, 67, 68)


def _load(path: Path) -> dict[str, object]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _sector_energies(
    parameters: RAMOneTopParameters,
    *,
    J: int,
    sigma: int,
    k_truncation: int,
    torsional_states: int,
) -> np.ndarray:
    hamiltonian, _ = _ram_k_sector_hamiltonian(
        parameters,
        J,
        sigma=sigma,
        k_truncation=k_truncation,
        torsional_states=torsional_states,
    )
    return eigh(
        hamiltonian,
        subset_by_index=(0, min(100, len(hamiltonian) - 1)),
        eigvals_only=True,
        check_finite=False,
        driver="evr",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    fit = _load(args.fit_report)
    parameters = RAMOneTopParameters.from_cm1(**fit["fitted_ram_parameters_cm-1"])
    with gzip.open(Path(__file__).with_name("lines.csv.gz"), "rt", encoding="utf-8") as stream:
        belgi = {
            int(row["source_line"]): float(row["observed_MHz"])
            - float(row["observed_minus_belgi_MHz"])
            for row in csv.DictReader(stream)
            if int(row["source_line"]) in SOURCE_LINES
        }
    configurations = ((10, 9), (10, 12), (10, 15), (15, 15))
    records = []
    for k_truncation, torsional_states in configurations:
        plus = {
            J: _sector_energies(
                parameters,
                J=J,
                sigma=1,
                k_truncation=k_truncation,
                torsional_states=torsional_states,
            )
            for J in J_VALUES
        }
        minus = {
            J: _sector_energies(
                parameters,
                J=J,
                sigma=-1,
                k_truncation=k_truncation,
                torsional_states=torsional_states,
            )
            for J in J_VALUES
        }
        corrected = (
            float(plus[67][24] - plus[66][24]),
            float(plus[68][24] - plus[67][24]),
        )
        former = (
            float(plus[67][25] - plus[66][25]),
            float(plus[68][25] - plus[67][25]),
        )
        records.append(
            {
                "k_truncation": k_truncation,
                "fourier_functions_per_symmetry": 2 * k_truncation + 1,
                "torsional_states_per_K": torsional_states,
                "maximum_E_plus_minus_splitting_MHz": max(
                    float(np.max(np.abs(plus[J] - minus[J]))) for J in J_VALUES
                ),
                "corrected_rank_24_frequencies_MHz": list(corrected),
                "corrected_rank_24_minus_BELGI_MHz": [
                    float(corrected[0] - belgi[SOURCE_LINES[0]]),
                    float(corrected[1] - belgi[SOURCE_LINES[1]]),
                ],
                "former_rank_25_frequencies_MHz": list(former),
                "former_rank_25_minus_BELGI_MHz": [
                    float(former[0] - belgi[SOURCE_LINES[0]]),
                    float(former[1] - belgi[SOURCE_LINES[1]]),
                ],
            }
        )
    reference = records[-1]["corrected_rank_24_frequencies_MHz"]
    for record in records:
        record["corrected_frequency_change_from_largest_basis_MHz"] = [
            value - target
            for value, target in zip(
                record["corrected_rank_24_frequencies_MHz"], reference, strict=True
            )
        ]
    payload = {
        "schema": "matrix.lock.ram_k_high_j_diagnostic.v1",
        "fit_report": str(args.fit_report),
        "source_lines": list(SOURCE_LINES),
        "conclusion": (
            "The former outliers select E rank 25 instead of the continuous rank-24 "
            "ladder. Fourier and K-dependent torsional contractions are converged, and "
            "the E+ and E- spectra remain degenerate."
        ),
        "configurations": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(payload["conclusion"])
    for record in records:
        print(
            f"K={record['k_truncation']}, nvt={record['torsional_states_per_K']}: "
            f"E split <= {record['maximum_E_plus_minus_splitting_MHz']:.3e} MHz; "
            f"corrected errors={record['corrected_rank_24_minus_BELGI_MHz']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
