from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from matrix_cypher import conformer_rmsd
from matrix_core import atomic_json_write

from .features import KCAL_MOL_PER_HARTREE
from .strategies import PointEvaluation


def update_objective_archives(
    root: Path,
    request: Mapping[str, object],
    evaluations: Sequence[PointEvaluation],
    *,
    config: Mapping[str, object],
) -> None:
    """Persist every objective evaluation and maintain a ranked unique archive."""

    if not evaluations:
        return
    points = {
        str(point["point_id"]): point
        for point in request.get("points", [])  # type: ignore[union-attr]
        if isinstance(point, dict) and "point_id" in point
    }
    records = [
        _objective_record(
            points[evaluation.point_id],
            evaluation,
            cycle=int(request.get("cycle", 0)),
            transaction_id=str(request["transaction_id"]),
        )
        for evaluation in evaluations
        if evaluation.point_id in points
    ]
    if not records:
        return
    batch_dir = root / "objective_batches"
    batch_name = str(request["transaction_id"]).replace(":", "_") + ".json"
    _write_json_atomic(
        batch_dir / batch_name,
        {
            "schema": "matrix.sentinel.objective_batch.v1",
            "run_id": request["run_id"],
            "transaction_id": request["transaction_id"],
            "cycle": request.get("cycle", 0),
            "records": records,
        },
    )
    archive_config = config.get("archive", {})
    if archive_config is False:
        return
    if not isinstance(archive_config, dict):
        raise ValueError("archive must be an object or false")
    archive_path = root / "conformer_archive.json"
    existing = (
        json.loads(archive_path.read_text(encoding="utf-8"))
        if archive_path.is_file()
        else {"schema": "matrix.sentinel.conformer_archive.v1", "conformers": []}
    )
    conformers = list(existing.get("conformers", []))
    periodic_labels = _periodic_labels(config, archive_config)
    for record in records:
        if not record["coordinates_angstrom"]:
            continue
        _insert_unique(conformers, record, archive_config, periodic_labels)
    conformers.sort(key=lambda item: float(item["physical_energy_hartree"]))
    if conformers:
        energy_window = float(archive_config.get("energy_window_kcal_mol", 25.0))
        minimum = float(conformers[0]["physical_energy_hartree"])
        conformers = [
            item
            for item in conformers
            if (float(item["physical_energy_hartree"]) - minimum) * KCAL_MOL_PER_HARTREE
            <= energy_window
        ]
    conformers = conformers[: int(archive_config.get("max_size", 256))]
    for rank, conformer in enumerate(conformers, start=1):
        conformer["rank"] = rank
    _write_json_atomic(
        archive_path,
        {
            "schema": "matrix.sentinel.conformer_archive.v1",
            "configuration": {
                "periodic_variables": list(periodic_labels),
                "torsion_threshold_radian": float(
                    archive_config.get("torsion_threshold_radian", 0.25)
                ),
                "rmsd_threshold_angstrom": float(
                    archive_config.get("rmsd_threshold_angstrom", 0.35)
                ),
                "energy_window_kcal_mol": float(archive_config.get("energy_window_kcal_mol", 25.0)),
            },
            "conformers": conformers,
        },
    )
    _write_hierarchical_archive(root, conformers, archive_config, periodic_labels)
    _write_selective_quench_queue(root, conformers, archive_config)



def periodic_coordinate_distance(
    first: Mapping[str, float],
    second: Mapping[str, float],
    labels: Sequence[str],
) -> float:
    if not labels:
        return 0.0
    distances = []
    for label in labels:
        if label not in first or label not in second:
            return float("inf")
        delta = float(first[label]) - float(second[label])
        distances.append(abs((delta + np.pi) % (2.0 * np.pi) - np.pi))
    return max(distances)


def _insert_unique(
    conformers: list[dict[str, object]],
    candidate: dict[str, object],
    config: Mapping[str, object],
    periodic_labels: Sequence[str],
) -> None:
    torsion_threshold = float(config.get("torsion_threshold_radian", 0.25))
    rmsd_threshold = float(config.get("rmsd_threshold_angstrom", 0.35))
    atom_indices = config.get("rmsd_atom_indices")
    groups = config.get("equivalent_atom_groups", [])
    fragment_groups = config.get("equivalent_fragment_groups", [])
    preserve_networks = bool(config.get("preserve_feature_networks", True))
    if atom_indices is not None and not isinstance(atom_indices, list):
        raise ValueError("archive rmsd_atom_indices must be a list")
    if not isinstance(groups, list):
        raise ValueError("archive equivalent_atom_groups must be a list")
    if not isinstance(fragment_groups, list):
        raise ValueError("archive equivalent_fragment_groups must be a list")
    for index, existing in enumerate(conformers):
        member_ids = list(existing.get("member_point_ids", [existing.get("point_id")]))
        if candidate.get("point_id") in member_ids:
            return
        if preserve_networks and (
            existing.get("feature_network_fingerprint")
            != candidate.get("feature_network_fingerprint")
        ):
            continue
        torsion_distance = periodic_coordinate_distance(
            existing["active_variables"],  # type: ignore[arg-type]
            candidate["active_variables"],  # type: ignore[arg-type]
            periodic_labels,
        )
        if periodic_labels and torsion_distance > torsion_threshold:
            continue
        rmsd = conformer_rmsd(
            existing,
            candidate,
            atom_indices=atom_indices,  # type: ignore[arg-type]
            equivalent_atom_groups=groups,  # type: ignore[arg-type]
            equivalent_fragment_groups=fragment_groups,  # type: ignore[arg-type]
            index_base=int(config.get("index_base", 1)),
        )
        if rmsd > rmsd_threshold:
            continue
        member_ids.append(candidate["point_id"])
        occurrences = len(member_ids)
        if float(candidate["physical_energy_hartree"]) < float(existing["physical_energy_hartree"]):
            candidate["occurrences"] = occurrences
            candidate["member_point_ids"] = member_ids
            candidate["replaces_point_id"] = existing["point_id"]
            conformers[index] = candidate
        else:
            existing["occurrences"] = occurrences
            existing["member_point_ids"] = member_ids
        return
    candidate["occurrences"] = 1
    candidate["member_point_ids"] = [candidate["point_id"]]
    conformers.append(candidate)


def _objective_record(
    point: Mapping[str, object],
    evaluation: PointEvaluation,
    *,
    cycle: int,
    transaction_id: str,
) -> dict[str, object]:
    cartesian = point.get("cartesian", {})
    active = point.get("active_variables", {})
    labels = active.get("labels", ()) if isinstance(active, dict) else ()
    values = active.get("values", ()) if isinstance(active, dict) else ()
    feature_values = {
        name: {"value": value, "contribution_hartree": contribution}
        for name, value, contribution in evaluation.features
    }
    return {
        "point_id": evaluation.point_id,
        "cycle": cycle,
        "transaction_id": transaction_id,
        "atoms": list(cartesian.get("atoms", ())) if isinstance(cartesian, dict) else [],
        "coordinates_angstrom": (
            list(cartesian.get("coordinates_angstrom", ())) if isinstance(cartesian, dict) else []
        ),
        "active_variables": {
            str(label): float(value) for label, value in zip(labels, values, strict=True)
        },
        "physical_energy_hartree": evaluation.physical_energy_hartree,
        "feature_energy_hartree": evaluation.feature_energy_hartree,
        "objective_energy_hartree": evaluation.energy_hartree,
        "physical_reweight_log": evaluation.physical_reweight_log,
        "features": feature_values,
        "observables": dict(evaluation.observables),
        "feature_network_fingerprint": "|".join(
            sorted(name for name, record in feature_values.items() if float(record["value"]) >= 0.5)
        )
        or "NONE",
    }


def _write_hierarchical_archive(
    root: Path,
    conformers: Sequence[Mapping[str, object]],
    config: Mapping[str, object],
    periodic_labels: Sequence[str],
) -> None:
    torsion_width = max(float(config.get("torsion_threshold_radian", 0.25)), 1.0e-12)
    networks: dict[str, list[Mapping[str, object]]] = {}
    intramolecular: dict[str, list[Mapping[str, object]]] = {}
    for conformer in conformers:
        network = str(conformer.get("feature_network_fingerprint", "NONE"))
        networks.setdefault(network, []).append(conformer)
        variables = conformer.get("active_variables", {})
        torsion_key = (
            "|".join(
                f"{label}:{int(round(float(variables.get(label, 0.0)) / torsion_width))}"
                for label in periodic_labels
            )
            or "NONE"
        )
        intramolecular.setdefault(torsion_key, []).append(conformer)

    def groups(records: Mapping[str, Sequence[Mapping[str, object]]]) -> list[dict[str, object]]:
        return [
            {
                "fingerprint": fingerprint,
                "representative_point_id": min(
                    members,
                    key=lambda item: float(item["physical_energy_hartree"]),
                )["point_id"],
                "member_point_ids": [item["point_id"] for item in members],
                "minimum_physical_energy_hartree": min(
                    float(item["physical_energy_hartree"]) for item in members
                ),
            }
            for fingerprint, members in sorted(records.items())
        ]

    _write_json_atomic(
        root / "hierarchical_archive.json",
        {
            "schema": "matrix.sentinel.hierarchical_archive.v1",
            "basins": [
                {
                    "representative_point_id": item["point_id"],
                    "member_point_ids": item.get("member_point_ids", [item["point_id"]]),
                    "physical_energy_hartree": item["physical_energy_hartree"],
                }
                for item in conformers
            ],
            "hydrogen_bond_networks": groups(networks),
            "intramolecular_conformers": groups(intramolecular),
        },
    )


def _write_selective_quench_queue(
    root: Path,
    conformers: Sequence[Mapping[str, object]],
    config: Mapping[str, object],
) -> None:
    raw = config.get("selective_quench")
    if raw in (None, False):
        return
    if not isinstance(raw, dict):
        raise ValueError("archive selective_quench must be an object or false")
    maximum = int(raw.get("max_candidates", 32))
    window = float(raw.get("energy_window_kcal_mol", 15.0))
    selected: list[Mapping[str, object]] = []
    if conformers:
        minimum = float(conformers[0]["physical_energy_hartree"])
        selected = [
            item
            for item in conformers
            if (float(item["physical_energy_hartree"]) - minimum) * KCAL_MOL_PER_HARTREE <= window
        ][:maximum]
    _write_json_atomic(
        root / "quench_queue.json",
        {
            "schema": "matrix.sentinel.quench_queue.v1",
            "backend": str(raw.get("backend", "GFN2-xTB")),
            "selection": {
                "max_candidates": maximum,
                "energy_window_kcal_mol": window,
            },
            "candidates": [
                {
                    "point_id": item["point_id"],
                    "physical_energy_hartree": item["physical_energy_hartree"],
                    "status": "pending",
                }
                for item in selected
            ],
        },
    )


def _periodic_labels(
    config: Mapping[str, object],
    archive_config: Mapping[str, object],
) -> tuple[str, ...]:
    explicit = archive_config.get("periodic_variables")
    if explicit is not None:
        if not isinstance(explicit, list):
            raise ValueError("archive periodic_variables must be a list")
        return tuple(str(label) for label in explicit)
    result = []
    blocks = config.get("proposal_blocks", ())
    if isinstance(blocks, list):
        for block in blocks:
            if (
                isinstance(block, dict)
                and str(block.get("kind", "")).lower() in {"periodic", "torsion"}
                and isinstance(block.get("variables"), list)
            ):
                result.extend(str(label) for label in block["variables"])
    return tuple(dict.fromkeys(result))


def _write_json_atomic(path: Path, payload: object) -> None:
    atomic_json_write(path, payload, allow_nan=False)
