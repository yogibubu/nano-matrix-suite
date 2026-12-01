#!/usr/bin/env python3
"""Build the compact LOCK golden fixture from the archived Zenodo materials."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np


DOI = "10.5281/zenodo.23365308"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_module(path: Path) -> ModuleType:
    specification = importlib.util.spec_from_file_location("lock_paper_reference", path)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"cannot load reference engine: {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _pack_coefficients(coefficients: dict[int, np.ndarray]) -> list[list[object]]:
    return [
        [
            int(harmonic),
            np.asarray(value).real.tolist(),
            np.asarray(value).imag.tolist(),
        ]
        for harmonic, value in sorted(coefficients.items())
    ]


def _transition_record(row: dict[str, object]) -> dict[str, object]:
    names = (
        "Frequency (MHz)",
        "Intensity",
        "logS",
        "Branch",
        "Jl",
        "Ka_l",
        "Kc_l",
        "tors_sym_l",
        "vt_l",
        "alpha_l",
        "Ju",
        "Ka_u",
        "Kc_u",
        "tors_sym_u",
        "vt_u",
        "alpha_u",
    )
    return {
        name: value.item() if isinstance(value := row[name], np.generic) else value
        for name in names
    }


def build_fixture(
    narrative_path: Path,
    engine_path: Path,
    *,
    j_max: int,
) -> dict[str, object]:
    reference = _load_module(engine_path)
    configurations = json.loads(narrative_path.read_text())["configurations"]
    models: dict[str, object] = {}
    for name, configuration in configurations.items():
        settings = configuration["settings"]
        order = int(configuration["periodicity"])
        fourier_limit = int(settings["L_limit"])
        contracted_count = int(settings["chi_limit"])
        data = reference.model_data(configuration)
        solved = reference.solve(
            configuration, j_max, fourier_limit, contracted_count
        )
        transitions, partition, population_edge = reference.spectrum(
            configuration,
            solved,
            4.0,
            np.asarray([1.0, 0.0, 0.0]),
            0,
            0.0,
            1.0e9,
        )
        levels = {
            f"J{J}_sector{sector}": np.sort(solved["blocks"][J, sector]["E"])[
                :20
            ].tolist()
            for J in range(j_max + 1)
            for sector in range(order)
        }
        models[name] = {
            "torsional_symmetry_order": order,
            "fourier_limit": fourier_limit,
            "contracted_states_per_sector": contracted_count,
            "torsional_state_max": int(settings["vt_max"]),
            "nuclear_spin_weights": [float(value) for value in settings["weights"]],
            "coefficients": {
                key: _pack_coefficients(data[key]) for key in ("F", "b", "t", "V")
            },
            "reference": {
                "levels_MHz": levels,
                "transitions": [_transition_record(row) for row in transitions],
                "partition_function": float(partition),
                "population_edge": float(population_edge),
            },
        }
    return {
        "schema": "matrix.lock.zenodo_golden.v1",
        "reference": {
            "doi": DOI,
            "narrative_inputs": {
                "name": narrative_path.name,
                "sha256": _sha256(narrative_path),
            },
            "paper_engine": {
                "name": engine_path.name,
                "sha256": _sha256(engine_path),
            },
        },
        "conditions": {
            "J_max": j_max,
            "temperature_K": 4.0,
            "dipole_au": [1.0, 0.0, 0.0],
        },
        "models": models,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("narrative_inputs", type=Path)
    parser.add_argument("reference_engine", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--j-max", type=int, default=2)
    arguments = parser.parse_args()
    fixture = build_fixture(
        arguments.narrative_inputs,
        arguments.reference_engine,
        j_max=arguments.j_max,
    )
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(fixture, indent=2) + "\n")
    print(arguments.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
