#!/usr/bin/env python3
"""Generate the external-oracle parity corpus for resident MATRIX SF-sTDA.

The external ``stda`` executable is used only by this qualification tool.  The
production calculator remains resident and external-free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from matrix_gfn2 import (
    AtomicTransitionChargeResponse,
    GFN2Calculator,
    SFTDASelectionPolicy,
    SelectedSpinFlipTDAOperator,
    SpinFlipExcitationSpace,
    davidson_sf_tda,
    select_grimme_spin_flip_configurations,
    write_wfn_xtb,
)


CASES = {
    "oh-doublet": {
        "symbols": ("O", "H"),
        "coordinates_angstrom": ((0.0, 0.0, 0.0), (0.9697, 0.0, 0.0)),
        "multiplicity": 2,
    },
    "cn-doublet": {
        "symbols": ("C", "N"),
        "coordinates_angstrom": ((0.0, 0.0, -0.585), (0.0, 0.0, 0.585)),
        "multiplicity": 2,
    },
    "ch3-doublet": {
        "symbols": ("C", "H", "H", "H"),
        "coordinates_angstrom": (
            (0.0, 0.0, 0.0),
            (1.079, 0.0, 0.0),
            (-0.5395, 0.934442, 0.0),
            (-0.5395, -0.934442, 0.0),
        ),
        "multiplicity": 2,
    },
    "ch2-triplet": {
        "symbols": ("C", "H", "H"),
        "coordinates_angstrom": ((0.0, 0.0, 0.0), (1.078, 0.0, 0.0), (-0.283, 1.040, 0.0)),
        "multiplicity": 3,
    },
    "o2-triplet": {
        "symbols": ("O", "O"),
        "coordinates_angstrom": ((0.0, 0.0, -0.6037), (0.0, 0.0, 0.6037)),
        "multiplicity": 3,
    },
    "allyl-doublet": {
        "symbols": ("C", "C", "C", "H", "H", "H", "H", "H"),
        "coordinates_angstrom": (
            (-1.40, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (1.40, 0.0, 0.0),
            (-1.90, 0.90, 0.0),
            (-1.90, -0.90, 0.0),
            (0.0, 1.05, 0.0),
            (1.90, 0.90, 0.0),
            (1.90, -0.90, 0.0),
        ),
        "multiplicity": 2,
    },
}

_COUNT_PATTERNS = {
    "primary_configurations": re.compile(r"# CSF included by energy:\s*(\d+)"),
    "pt_candidates": re.compile(r"# CSF considered in PT2:\s*(\d+)"),
    "pt_included": re.compile(r"CSF included by PT:\s*(\d+)"),
    "total_configurations": re.compile(r"CSF in total:\s*(\d+)"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_external_output(text: str) -> dict[str, object]:
    counts = {}
    for name, pattern in _COUNT_PATTERNS.items():
        match = pattern.search(text)
        if match is None:
            raise RuntimeError(f"external stda output lacks {name}")
        counts[name] = int(match.group(1))
    marker = text.rfind("\n SF states:")
    if marker < 0:
        raise RuntimeError("external stda output lacks the SF-state table")
    roots = []
    for line in text[marker:].splitlines()[1:]:
        tokens = line.split()
        if len(tokens) < 3 or not tokens[0].isdigit():
            if roots:
                break
            continue
        roots.append(float(tokens[2]))
    if not roots:
        raise RuntimeError("external stda output contains no SF roots")
    return {**counts, "roots_ev": roots}


def qualify_case(
    name: str,
    case: dict[str, object],
    *,
    executable: Path,
    spectral_range_ev: float,
) -> dict[str, object]:
    coordinates = np.asarray(case["coordinates_angstrom"], dtype=float)
    state = GFN2Calculator(
        case["symbols"],
        charge=int(case.get("charge", 0)),
        multiplicity=int(case["multiplicity"]),
        temperature_kelvin=0.0,
    ).evaluate(coordinates, retain_orbitals=True).orbital_state
    policy = SFTDASelectionPolicy(spectral_range_ev=spectral_range_ev)
    space = SpinFlipExcitationSpace.from_grimme_window(state, policy)
    response = AtomicTransitionChargeResponse.grimme_xtb_spin_flip(state, space)
    selected = select_grimme_spin_flip_configurations(space, response, policy)
    operator = SelectedSpinFlipTDAOperator(selected, response.apply, response.diagonal_hartree)
    roots = selected.size
    resident = davidson_sf_tda(
        operator,
        roots=roots,
        tolerance_hartree=2.0e-10,
        maximum_subspace=max(20, selected.size + 1),
    )
    identity = np.eye(selected.size)
    matrix_free = np.column_stack(
        [operator.apply(identity[:, column]) for column in range(selected.size)]
    )
    parent_dense = response.materialize_for_validation()
    literal = parent_dense[np.ix_(selected.parent_indices, selected.parent_indices)].copy()
    np.fill_diagonal(literal, selected.diagonal_hartree)
    dense_values, _dense_vectors = np.linalg.eigh(literal)
    matrix_residual = float(np.max(np.abs(matrix_free - literal), initial=0.0))
    eigenvalue_residual = float(
        np.max(
            np.abs(resident.excitation_energies_hartree - dense_values),
            initial=0.0,
        )
    )
    vector_residual = float(
        np.max(
            np.linalg.norm(
                literal @ resident.amplitudes.T
                - resident.amplitudes.T * resident.excitation_energies_hartree,
                axis=0,
            ),
            initial=0.0,
        )
    )
    with tempfile.TemporaryDirectory(prefix=f"matrix-sf-parity-{name}-") as directory:
        workdir = Path(directory)
        write_wfn_xtb(workdir / "wfn.xtb", state)
        completed = subprocess.run(
            (str(executable), "-xtb", "-sf", "-e", str(spectral_range_ev)),
            cwd=workdir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=300.0,
        )
        # The reference Fortran calls ``EXIT(STATUS)`` with an uninitialized
        # STATUS after printing its completion marker on some builds.  Accept
        # that historical exit-code defect only when the scientific run has
        # reached the explicit terminal record and can be fully parsed.
        if completed.returncode != 0 and "SF-sTDA done." not in completed.stdout:
            raise RuntimeError(
                f"external stda failed for {name} with code {completed.returncode}\n"
                f"{completed.stdout[-4000:]}"
            )
        external = _parse_external_output(completed.stdout)
    external_roots = np.asarray(external["roots_ev"], dtype=float)
    resident_roots = resident.excitation_energies_hartree * 27.21139
    compared = min(len(external_roots), len(resident_roots))
    residual = resident_roots[:compared] - external_roots[:compared]
    return {
        "case": name,
        "symbols": list(case["symbols"]),
        "multiplicity": int(case["multiplicity"]),
        "active_rectangle": {"occupied_alpha": space.shape[0], "virtual_beta": space.shape[1]},
        "resident": {
            "primary_configurations": selected.primary_count,
            "pt_included": selected.perturbative_count,
            "total_configurations": selected.size,
            "roots_ev": resident_roots[:compared].tolist(),
            "matrix_free_literal_max_abs_hartree": matrix_residual,
            "dense_davidson_eigenvalue_max_abs_hartree": eigenvalue_residual,
            "eigenvector_residual_max_hartree": vector_residual,
        },
        "external": external,
        "compared_roots": compared,
        "maximum_absolute_root_residual_ev": float(np.max(np.abs(residual), initial=0.0)),
        "configuration_counts_match": bool(
            selected.primary_count == external["primary_configurations"]
            and selected.perturbative_count == external["pt_included"]
            and selected.size == external["total_configurations"]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stda", default=shutil.which("stda"))
    parser.add_argument("--spectral-range-ev", type=float, default=7.0)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if not arguments.stda:
        raise SystemExit("stda executable was not found")
    executable = Path(arguments.stda).expanduser().resolve()
    records = [
        qualify_case(
            name,
            case,
            executable=executable,
            spectral_range_ev=arguments.spectral_range_ev,
        )
        for name, case in CASES.items()
    ]
    document = {
        "schema": "matrix.sf_tda.external_parity.v1",
        "model": "SF-TDA-MATRIX-GFN2-R.v1",
        "external_oracle": {
            "path": str(executable),
            "sha256": _sha256(executable),
            "command": ["stda", "-xtb", "-sf", "-e", str(arguments.spectral_range_ev)],
        },
        "tolerances": {
            "root_energy_ev": 2.0e-5,
            "matrix_hartree": 2.0e-13,
            "eigenvalue_hartree": 2.0e-10,
            "eigenvector_residual_hartree": 2.0e-10,
        },
        "cases": records,
        "passed": bool(
            all(
                item["configuration_counts_match"]
                and item["maximum_absolute_root_residual_ev"] <= 2.0e-5
                and item["resident"]["matrix_free_literal_max_abs_hartree"] <= 2.0e-13
                and item["resident"]["dense_davidson_eigenvalue_max_abs_hartree"] <= 2.0e-10
                and item["resident"]["eigenvector_residual_max_hartree"] <= 2.0e-10
                for item in records
            )
        ),
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(document, indent=2))
    return 0 if document["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
