#!/usr/bin/env python3
"""Compare native LOCK frequencies and intensities with an SPCAT catalog."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from matrix_rovib import (
    MHZ_TO_KELVIN,
    assign_calpgm_aggregate_eigenvectors,
    read_calpgm_aggregate_map,
    read_calpgm_parameters,
    solve_calpgm_native,
)
from matrix_rovib.calpgm_coupled import calpgm_coupled_dipole_matrix


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/lock"


def _decode_quantum_number(field: str) -> int:
    token = field.strip()
    if token[0].isalpha():
        value = (ord(token[0].lower()) - 96) * 10 + int(token[1:] or 0)
        return -value if token[0].islower() else value
    return int(token)


def _quantum_numbers(line: str, start: int) -> tuple[int, ...]:
    return tuple(_decode_quantum_number(line[start + i:start + i + 2])
                 for i in range(0, 10, 2))


def _partition_function(path: Path) -> float:
    for raw in path.read_text(encoding="utf-8").splitlines():
        fields = raw.split()
        if len(fields) >= 3 and fields[0] == "0":
            return float(fields[2])
    raise ValueError(f"SPCAT partition function not found in {path}")


def _blend_rows(rows, resolution_MHz: float):
    groups = []
    for row in sorted(rows, key=lambda item: item["SPCAT_frequency_MHz"]):
        if (not groups
                or row["SPCAT_frequency_MHz"]
                - groups[-1][-1]["SPCAT_frequency_MHz"] > resolution_MHz):
            groups.append([row])
        else:
            groups[-1].append(row)
    return [group for group in groups if len(group) > 1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--blend-resolution-mhz", type=float, default=0.1)
    args = parser.parse_args()
    model = read_calpgm_parameters(FIXTURES / "ch3o_2025_spfit.par")
    aggregate = read_calpgm_aggregate_map(FIXTURES / "ch3o_2025_spfit.fit")
    catalog_lines = (
        FIXTURES / "ch3o_2025_spcat.cat"
    ).read_text(encoding="utf-8").splitlines()
    maximum_F = max(
        max(_quantum_numbers(raw, 55)[-1], _quantum_numbers(raw, 67)[-1])
        for raw in catalog_lines
    )
    maximum_N = max(
        max(_quantum_numbers(raw, 55)[0], _quantum_numbers(raw, 67)[0])
        for raw in catalog_lines
    )
    solved = solve_calpgm_native(
        model, F_values=range(maximum_F + 1), aggregate_map=aggregate,
        levels_per_block=None, workers=4, blas_threads=1,
        matrix_free_threshold=2048,
    )
    blocks = {block.J: block for block in solved.blocks}
    lookup = {}
    weights = {}
    energies = {}
    for block in solved.blocks:
        coupled = solved.compiled_blocks[block.J].coupled_block
        for assignment in assign_calpgm_aggregate_eigenvectors(
                block.vectors, coupled.basis_labels, block=block.J):
            lookup[tuple(assignment["state_key"])] = (
                block.J, assignment["eigenvector_index"]
            )
        primitive_weights = np.asarray([
            float(label.get("statistical_weight", 1.0))
            for label in coupled.basis_labels
        ])
        mixed_weights = np.real(np.sum(
            np.abs(block.vectors) ** 2 * primitive_weights[:, None], axis=0
        ))
        for index, energy in enumerate(block.energies_MHz):
            energies[(block.J, index)] = float(energy)
            weights[(block.J, index)] = float(mixed_weights[index])
    ground = min(energies.values())
    temperature = 300.0
    beta = MHZ_TO_KELVIN / temperature
    partition = _partition_function(FIXTURES / "ch3o_2025_spcat.int")
    matrices = {}
    rows = []
    catalog_count = 0
    for raw in catalog_lines:
        catalog_count += 1
        upper = _quantum_numbers(raw, 55)
        lower = _quantum_numbers(raw, 67)
        if upper not in lookup or lower not in lookup:
            continue
        upper_F, upper_index = lookup[upper]
        lower_F, lower_index = lookup[lower]
        pair = (lower_F, upper_F)
        if pair not in matrices:
            matrices[pair] = calpgm_coupled_dipole_matrix(
                solved.compiled_blocks[lower_F].coupled_block,
                solved.compiled_blocks[upper_F].coupled_block,
                (2.12, 0.0, 0.0),
            )
        amplitude = (
            blocks[lower_F].vectors[:, lower_index].conj()
            @ matrices[pair]
            @ blocks[upper_F].vectors[:, upper_index]
        )
        strength = float(abs(amplitude) ** 2)
        frequency = energies[(upper_F, upper_index)] - energies[(lower_F, lower_index)]
        intensity = (
            4.16231e-5 * frequency * strength
            * weights[(lower_F, lower_index)]
            * math.exp(-(energies[(lower_F, lower_index)] - ground) * beta)
            / partition * (-math.expm1(-frequency * beta))
        )
        if intensity <= 0.0:
            continue
        rows.append({
            "SPCAT_frequency_MHz": float(raw[:13]),
            "LOCK_frequency_MHz": frequency,
            "SPCAT_log10_intensity_nm2_MHz": float(raw[21:29]),
            "LOCK_log10_intensity_nm2_MHz": math.log10(intensity),
        })
    frequency_errors = np.asarray([
        row["LOCK_frequency_MHz"] - row["SPCAT_frequency_MHz"] for row in rows
    ])
    intensity_errors = np.asarray([
        row["LOCK_log10_intensity_nm2_MHz"]
        - row["SPCAT_log10_intensity_nm2_MHz"] for row in rows
    ])
    blends = _blend_rows(rows, args.blend_resolution_mhz)
    blend_errors = []
    for group in blends:
        reference = math.fsum(
            10.0 ** row["SPCAT_log10_intensity_nm2_MHz"] for row in group
        )
        calculated = math.fsum(
            10.0 ** row["LOCK_log10_intensity_nm2_MHz"] for row in group
        )
        blend_errors.append(math.log10(calculated) - math.log10(reference))
    payload = {
        "schema": "matrix.lock.ch3o_spcat_intensity_validation.v1",
        "temperature_K": temperature,
        "dipole_debye": [2.12, 0.0, 0.0],
        "partition_function": partition,
        "catalog_maximum_N": maximum_N,
        "catalog_maximum_F": maximum_F,
        "catalog_transition_count": catalog_count,
        "matched_transition_count": len(rows),
        "unmatched_transition_count": catalog_count - len(rows),
        "frequency_rms_MHz": float(np.sqrt(np.mean(frequency_errors ** 2))),
        "frequency_maximum_absolute_error_MHz": float(np.max(np.abs(frequency_errors))),
        "log10_intensity_rms": float(np.sqrt(np.mean(intensity_errors ** 2))),
        "log10_intensity_mean_error": float(np.mean(intensity_errors)),
        "log10_intensity_maximum_absolute_error": float(np.max(np.abs(intensity_errors))),
        "log10_intensity_correlation": float(np.corrcoef(
            [row["SPCAT_log10_intensity_nm2_MHz"] for row in rows],
            [row["LOCK_log10_intensity_nm2_MHz"] for row in rows],
        )[0, 1]),
        "blend_resolution_MHz": args.blend_resolution_mhz,
        "blend_group_count": len(blends),
        "blend_log10_intensity_rms": float(np.sqrt(np.mean(
            np.asarray(blend_errors) ** 2
        ))) if blend_errors else 0.0,
    }
    payload["passed"] = bool(
        len(rows) >= 0.9 * catalog_count
        and payload["frequency_rms_MHz"] < 1.0e-3
        and payload["log10_intensity_rms"] < 1.0e-3
        and payload["blend_log10_intensity_rms"] < 1.0e-3
        and payload["log10_intensity_correlation"] > 0.999999
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"LOCK/SPCAT: {len(rows)}/{catalog_count} lines, "
        f"frequency RMS={payload['frequency_rms_MHz']:.8f} MHz, "
        f"log-intensity RMS={payload['log10_intensity_rms']:.8f}, "
        f"passed={payload['passed']}"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
