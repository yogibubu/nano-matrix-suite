"""Frozen scientific and runtime validation for SERAPH."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(package_source))

from matrix_seraph import SeraphBuilder, SeraphRequest, SolventTemplate  # noqa: E402
from matrix_zaff import (  # noqa: E402
    all_pair_candidate_csr,
    batch_candidate_interactions,
)


def water() -> SolventTemplate:
    return SolventTemplate(
        name="water",
        elements=("O", "H", "H"),
        coordinates_angstrom=np.asarray(
            (
                (0.0, 0.0, 0.0),
                (0.9572, 0.0, 0.0),
                (-0.239987, 0.926627, 0.0),
            )
        ),
        charges_e=np.asarray((-0.834, 0.417, 0.417)),
        source="frozen SERAPH validation water",
    )


def request(**updates) -> SeraphRequest:
    template = water()
    values = {
        "solute_elements": template.elements,
        "solute_coordinates_angstrom": template.coordinates_angstrom,
        "solute_charges_e": np.asarray((-0.8, 0.4, 0.4)),
        "solvent": template,
        "target_count": 4,
        "candidates_per_step": 64,
        "quality": "quick",
        "seed": 61453,
        "compute_backend": "cpu",
    }
    values.update(updates)
    return SeraphRequest(**values)


def interaction(distances: tuple[float, ...]):
    candidates = np.asarray([[[distance, 0.0, 0.0]] for distance in distances])
    return batch_candidate_interactions(
        candidates,
        np.asarray([[0.0, 0.0, 0.0]]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([1.0]),
        np.asarray([0.7]),
        np.asarray([0.10]),
        np.asarray([1.5]),
        np.asarray([-1.0]),
        np.asarray([0.7]),
        *all_pair_candidate_csr(len(candidates), 1),
        cutoff_angstrom=np.inf,
        requested_backend="cpu",
    )


def coordinate_hash(build) -> str:
    return hashlib.sha256(
        np.asarray(build.solvent_coordinates_angstrom, dtype="<f8").tobytes()
    ).hexdigest()


def main() -> int:
    curve = interaction((0.1, 2.0, 2.0 + 1.0e-7, 10.0, 100.0))
    electro_continuity = float(abs(curve.electrostatic_kcal_per_mol[2] - curve.electrostatic_kcal_per_mol[1]))
    short_continuity = float(abs(curve.short_range_kcal_per_mol[2] - curve.short_range_kcal_per_mol[1]))
    electro_ratio = float(
        curve.electrostatic_kcal_per_mol[3]
        / curve.electrostatic_kcal_per_mol[4]
    )
    short_asymptote = float(abs(curve.short_range_kcal_per_mol[4]))

    first = SeraphBuilder(request()).build()
    second = SeraphBuilder(request()).build()
    first_hash = coordinate_hash(first)
    second_hash = coordinate_hash(second)

    with tempfile.TemporaryDirectory(prefix="seraph-validation-") as directory:
        checkpoint = Path(directory) / "checkpoint.json"

        def interrupt(record) -> None:
            if record["current"] == 2:
                raise RuntimeError("frozen validation interruption")

        try:
            SeraphBuilder(
                request(checkpoint_path=str(checkpoint)),
                progress=interrupt,
            ).build()
        except RuntimeError as exc:
            if str(exc) != "frozen validation interruption":
                raise
        resumed = SeraphBuilder(
            request(checkpoint_path=str(checkpoint), resume=True)
        ).build()
        restart_hash = coordinate_hash(resumed)

    guided_scores = []
    haar_scores = []
    for seed in (11, 29, 47, 83, 131):
        guided = SeraphBuilder(
            request(target_count=1, seed=seed, placement_policy="charge-guided")
        ).build()
        haar = SeraphBuilder(
            request(target_count=1, seed=seed, placement_policy="haar")
        ).build()
        guided_scores.append(guided.steps[0].interaction_kcal_per_mol)
        haar_scores.append(haar.steps[0].interaction_kcal_per_mol)

    timings = []
    for candidate_count in (64, 192, 768):
        trial = request(target_count=2, candidates_per_step=candidate_count)
        started = time.perf_counter()
        build = SeraphBuilder(trial).build()
        elapsed = time.perf_counter() - started
        timings.append(
            {
                "candidates_per_step": candidate_count,
                "candidate_evaluations": int(
                    sum(step.candidate_count for step in build.steps)
                ),
                "elapsed_seconds": elapsed,
                "candidate_evaluations_per_second": (
                    sum(step.candidate_count for step in build.steps) / elapsed
                ),
                "backend": build.handoff["execution"],
            }
        )

    gates = {
        "electrostatic_local_continuity": electro_continuity < 1.0e-3,
        "short_range_local_continuity": short_continuity < 1.0e-3,
        "coulomb_asymptotic_ratio": abs(electro_ratio - 10.0) < 1.0e-7,
        "short_range_asymptotic_decay": short_asymptote < 1.0e-20,
        "fixed_seed_reproducibility": first_hash == second_hash,
        "checkpoint_stream_identity": restart_hash == first_hash,
        "exact_molecule_count": first.molecule_count == 4,
        "finite_continuous_hbond_diagnostic": all(
            np.isfinite(step.hydrogen_bonds) and step.hydrogen_bonds >= 0.0
            for step in first.steps
        ),
    }
    record = {
        "schema": "matrix.seraph.scientific_validation.v1",
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "protocol": {
            "water_count": 4,
            "candidates_per_step": 64,
            "seed": 61453,
            "placement_comparison_seeds": [11, 29, 47, 83, 131],
        },
        "continuity_and_asymptotes": {
            "electrostatic_delta_at_1e-7_angstrom_kcal_per_mol": electro_continuity,
            "short_range_delta_at_1e-7_angstrom_kcal_per_mol": short_continuity,
            "electrostatic_E10_over_E100": electro_ratio,
            "short_range_abs_E100_kcal_per_mol": short_asymptote,
        },
        "reproducibility": {
            "uninterrupted_hash_sha256": first_hash,
            "repeat_hash_sha256": second_hash,
            "restart_hash_sha256": restart_hash,
        },
        "proposal_comparison": {
            "guided_interaction_kcal_per_mol": guided_scores,
            "haar_interaction_kcal_per_mol": haar_scores,
            "guided_mean_kcal_per_mol": float(np.mean(guided_scores)),
            "haar_mean_kcal_per_mol": float(np.mean(haar_scores)),
            "descriptive_only": True,
        },
        "runtime": timings,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }
    output = Path(__file__).with_name("results.json")
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0 if record["all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
