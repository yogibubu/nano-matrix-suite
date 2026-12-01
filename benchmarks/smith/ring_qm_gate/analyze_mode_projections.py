#!/usr/bin/env python3
"""Project transition-state modes onto mass-weighted SONIC ring subspaces."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import (  # noqa: E402
    preprocess_to_enriched_xyz,
    write_validation_section,
    write_xyz,
)
from matrix_gaussian import read_gaussian_fchk, read_gaussian_fchk_geometry  # noqa: E402
from matrix_smith import build_gic_b_matrix, write_gicforge_build_sections  # noqa: E402


HERE = Path(__file__).resolve().parent
MODELS = {
    "balanced_flap": "triangular_flap",
    "charm": "charm",
}
TRANSITION_STATES = ("boat_c2v", "half_chair_c2")


def _orthonormal_row_basis(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    _u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
    tolerance = max(matrix.shape) * np.finfo(float).eps * singular_values[0]
    rank = int(np.count_nonzero(singular_values > tolerance))
    return vh[:rank], rank


def main() -> None:
    protocol = json.loads((HERE / "stationary_protocol.json").read_text(encoding="utf-8"))
    nonzero_overlap_tolerance = float(
        protocol["acceptance"]["mass_weighted_mode_overlap_tolerance"]
    )
    work_root = HERE / "stationary_mode_projection"
    work_root.mkdir(parents=True, exist_ok=True)
    records = []
    for name in TRANSITION_STATES:
        checkpoint = HERE / "stationary_results" / "formatted_checkpoints" / f"{name}.fchk"
        fchk = read_gaussian_fchk(checkpoint)
        geometry = read_gaussian_fchk_geometry(checkpoint)
        frequencies = np.asarray(fchk.harmonic_frequencies_cm, dtype=float)
        modes = np.asarray(fchk.normal_modes, dtype=float).reshape(
            (len(frequencies), 3 * geometry.natoms)
        )
        imaginary_indices = np.flatnonzero(frequencies < -10.0)
        if imaginary_indices.size != 1:
            raise RuntimeError(f"{name} has {imaginary_indices.size} significant imaginary modes")
        mode_index = int(imaginary_indices[0])
        masses = np.repeat(np.asarray(fchk.masses_amu, dtype=float), 3)
        mass_sqrt = np.sqrt(masses)
        mass_weighted_mode = mass_sqrt * modes[mode_index]
        mass_weighted_mode /= np.linalg.norm(mass_weighted_mode)

        molecule_root = work_root / name
        source_xyz = molecule_root / "reference.xyz"
        write_xyz(
            source_xyz,
            geometry.atoms,
            geometry.coordinates_angstrom,
            comment=f"{name}; Gaussian frequency geometry from formatted checkpoint",
        )
        model_bases = {}
        model_records = []
        for label, model in MODELS.items():
            xyzin = molecule_root / f"{label}.xyzin"
            preprocess_to_enriched_xyz(source_xyz, xyzin)
            write_validation_section(xyzin)
            definition = write_gicforge_build_sections(
                xyzin,
                symmetrize=False,
                ring_puckering_model=model,
            )
            b_matrix = build_gic_b_matrix(definition)
            ring_indices = tuple(
                index
                for index, coordinate in enumerate(definition.gics)
                if coordinate.family == "RING_PUCKER_COMPONENT"
            )
            ring_b = np.asarray(b_matrix.rows, dtype=float)[list(ring_indices)]
            mass_weighted_b = ring_b / mass_sqrt[np.newaxis, :]
            row_basis, rank = _orthonormal_row_basis(mass_weighted_b)
            projection = row_basis @ mass_weighted_mode
            overlap_fraction = float(projection @ projection)
            projector = row_basis.T @ row_basis
            projector_idempotency_error = float(
                np.linalg.norm(projector @ projector - projector, ord="fro")
            )
            scaled_basis, scaled_rank = _orthonormal_row_basis(
                np.arange(1, len(ring_indices) + 1, dtype=float)[:, np.newaxis]
                * mass_weighted_b
            )
            scaled_projection = scaled_basis @ mass_weighted_mode
            scaled_overlap = float(scaled_projection @ scaled_projection)
            row_scaling_invariance_error = abs(scaled_overlap - overlap_fraction)
            model_bases[label] = row_basis
            model_records.append(
                {
                    "model": label,
                    "smith_ring_puckering_model": model,
                    "ring_coordinate_count": len(ring_indices),
                    "mass_weighted_ring_rank": rank,
                    "projector_idempotency_error": projector_idempotency_error,
                    "row_scaling_invariance_error": row_scaling_invariance_error,
                    "mass_weighted_mode_overlap_fraction": overlap_fraction,
                    "mass_weighted_mode_overlap_amplitude": float(
                        np.sqrt(max(overlap_fraction, 0.0))
                    ),
                    "accepted_nonzero_overlap": (
                        overlap_fraction > nonzero_overlap_tolerance
                        and rank == len(ring_indices)
                        and scaled_rank == rank
                        and projector_idempotency_error < 1.0e-12
                        and row_scaling_invariance_error < 1.0e-12
                    ),
                    "definition": str(xyzin.relative_to(ROOT)),
                    "definition_sha256": hashlib.sha256(xyzin.read_bytes()).hexdigest(),
                }
            )
        left = model_bases["balanced_flap"]
        right = model_bases["charm"]
        principal_cosines = np.linalg.svd(left @ right.T, compute_uv=False)
        records.append(
            {
                "name": name,
                "imaginary_mode_index_zero_based": mode_index,
                "imaginary_frequency_cm-1": float(frequencies[mode_index]),
                "normal_mode_convention": (
                    "Gaussian Cartesian displacement multiplied by sqrt(atomic mass), "
                    "then normalized"
                ),
                "projector_convention": (
                    "row space of B M^(-1/2), evaluated at the projected frequency geometry"
                ),
                "nonzero_overlap_tolerance": nonzero_overlap_tolerance,
                "models": model_records,
                "subspace_principal_cosines": principal_cosines.tolist(),
                "maximum_principal_angle_degrees": float(
                    np.degrees(np.arccos(np.clip(np.min(principal_cosines), -1.0, 1.0)))
                ),
                "checkpoint": str(checkpoint.relative_to(ROOT)),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            }
        )
    payload = {
        "schema": "matrix.smith.ring-mode-projection.v1",
        "accepted": all(
            model["accepted_nonzero_overlap"]
            for record in records
            for model in record["models"]
        ),
        "records": records,
    }
    target = HERE / "stationary_mode_projection.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
