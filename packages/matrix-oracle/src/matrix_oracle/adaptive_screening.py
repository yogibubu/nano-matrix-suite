"""Wave planning and replay for graph-based L0 to L1 isomer screening."""

from __future__ import annotations

from collections import defaultdict, deque
from hashlib import sha256
from math import isfinite

HARTREE_TO_KCAL_MOL = 627.5094740631
SCHEMA = "oracle-adaptive-screening.v1"


def plan_screening(candidates, *, energy_window_kcal_mol=6.0, control_batch_size=12):
    """Rank distinct L0 endpoints and reserve independent graph starts for rescue.

    All candidates use one canonical connectivity namespace. Graph starts carry
    a user-supplied stratum based on bond motifs, cycle rank and the L0 outcome.
    Endpoints must already have been deduplicated at L0. A failed single point
    is promoted for review. A geometry requiring repair stays on hold.
    """
    if not isfinite(energy_window_kcal_mol) or energy_window_kcal_mol < 0:
        raise ValueError("the energy window must be finite and nonnegative")
    if not isinstance(control_batch_size, int) or control_batch_size < 1:
        raise ValueError("the control batch size must be a positive integer")
    records = {}
    scored = defaultdict(list)
    graph_starts = []
    primary = []
    reserve = []
    controls = defaultdict(deque)
    for candidate in candidates:
        seed = candidate["id"]
        graph = candidate["connectivity"]
        source = candidate["source"]
        status = candidate["status"]
        if not isinstance(seed, str) or not seed or seed in records:
            raise ValueError(f"invalid or duplicate candidate ID: {seed!r}")
        if not isinstance(graph, str) or not graph:
            raise ValueError(f"candidate {seed} needs a canonical connectivity")
        records[seed] = dict(candidate)
        if source == "graph" and status == "unscored":
            if candidate.get("scope") not in {"core", "expanded"} or not candidate.get("stratum"):
                raise ValueError(f"graph candidate {seed} needs a scope and a stratum")
            graph_starts.append(candidate)
        elif source == "endpoint" and status == "ok":
            if not isfinite(candidate["energy_hartree"]):
                raise ValueError(f"nonfinite single-point energy for {seed}")
            scored[graph].append(candidate)
        elif source == "endpoint" and status == "single_point_failed":
            reserve.append(seed)
            records[seed]["action"] = "review_single_point_failure"
        elif source == "endpoint" and status == "geometry_review":
            records[seed]["action"] = "repair_geometry_and_rescore"
        else:
            raise ValueError(f"unsupported source/status for {seed}: {source}/{status}")

    for graph, rows in sorted(scored.items()):
        rows.sort(key=lambda row: (row["energy_hartree"], row["id"]))
        best = rows[0]["energy_hartree"]
        families = set()
        for rank, row in enumerate(rows, start=1):
            seed = row["id"]
            delta = (row["energy_hartree"] - best) * HARTREE_TO_KCAL_MOL
            records[seed].update(rank=rank, delta_kcal_mol=delta, action="optimize_l1")
            family = row.get("chemistry_family")
            first_in_family = family is not None and family not in families
            families.add(family)
            if rank == 1:
                primary.append(seed)
            elif rank == 2 or delta <= energy_window_kcal_mol or first_in_family:
                reserve.append(seed)
            else:
                controls[("endpoint", graph)].append(seed)

    # Hash ordering makes the audit selection reproducible without assuming
    # that the numerical order of canonical graph IDs ranks chemical merit.
    graph_starts.sort(key=lambda row: sha256(row["id"].encode()).digest())
    covered = set(scored)
    rescued_core = set()
    for row in graph_starts:
        seed, graph = row["id"], row["connectivity"]
        records[seed]["action"] = "prepare_graph_at_l0_then_optimize_l1"
        if row["scope"] == "core" and graph not in covered and graph not in rescued_core:
            reserve.append(seed)
            rescued_core.add(graph)
        else:
            coverage = "covered_graph" if graph in covered else "missing_graph"
            controls[(coverage, row["stratum"])].append(seed)

    waves = []

    def append_wave(kind, seeds):
        if seeds:
            number = len(waves) + 1
            waves.append({"number": number, "kind": kind, "ids": seeds})
            for seed in seeds:
                records[seed]["wave"] = number

    append_wave("primary", primary)
    append_wave("reserve", sorted(reserve))
    strata_by_kind = defaultdict(deque)
    for stratum in sorted(controls):
        strata_by_kind[stratum[0]].append(stratum)
    control_kinds = deque(strata_by_kind)
    while control_kinds:
        batch = []
        while control_kinds and len(batch) < control_batch_size:
            kind = control_kinds.popleft()
            strata = strata_by_kind[kind]
            stratum = strata.popleft()
            batch.append(controls[stratum].popleft())
            if controls[stratum]:
                strata.append(stratum)
            if strata:
                control_kinds.append(kind)
        append_wave("control", batch)
    return {
        "schema": SCHEMA,
        "energy_window_kcal_mol": energy_window_kcal_mol,
        "control_batch_size": control_batch_size,
        "waves": waves,
        "candidates": records,
        "held_ids": sorted(seed for seed, row in records.items() if "wave" not in row),
    }


def replay_screening(
    plan, outcomes, *, reference_complete=False, clean_control_batches=2, inconclusive_ids=(),
):
    """Replay the waves using seed outcomes and harmonic minimum identities.

    An outcome maps a seed to a canonical minimum ID or null. Archived minima
    can be encoded as null when reporting new discoveries. A missing outcome
    leaves a wave unevaluated. Savings are reported only for a complete
    reference and a fully evaluated selection.
    """
    if not isinstance(clean_control_batches, int) or clean_control_batches < 1:
        raise ValueError("clean control batches must be a positive integer")
    if unknown := outcomes.keys() - plan["candidates"].keys():
        raise ValueError(f"unknown reference seeds: {', '.join(sorted(unknown))}")
    if any(value is not None and (not isinstance(value, str) or not value) for value in outcomes.values()):
        raise ValueError("outcomes must map each seed to a minimum ID or null")
    inconclusive = set(inconclusive_ids)
    if any(seed not in outcomes or outcomes[seed] is not None for seed in inconclusive):
        raise ValueError("inconclusive seeds must have a null outcome")

    reference_minima = set(outcomes.values()) - {None}
    seen = set()
    attempted = set()
    audit = []
    clean = 0
    stop_wave = None
    next_wave = None
    first_full_recovery_wave = None
    for wave in plan["waves"]:
        seeds = set(wave["ids"])
        attempted.update(seeds)
        found = {outcomes[seed] for seed in seeds & outcomes.keys()} - {None}
        new = found - seen
        seen.update(found)
        missing = seeds - outcomes.keys()
        failed = seeds & inconclusive
        if missing and next_wave is None:
            next_wave = wave["number"]
        if wave["kind"] == "control":
            clean = clean + 1 if not missing and not new and not failed else 0
            if clean >= clean_control_batches and stop_wave is None and next_wave is None:
                stop_wave = wave["number"]
        unevaluated = attempted - outcomes.keys()
        if reference_complete and not unevaluated and seen == reference_minima and first_full_recovery_wave is None:
            first_full_recovery_wave = wave["number"]
        audit.append({
            "wave": wave["number"],
            "kind": wave["kind"],
            "optimizations": len(attempted),
            "optimizations_saved": len(outcomes) - len(attempted)
            if reference_complete and not unevaluated else None,
            "new_minima": sorted(new),
            "inconclusive_ids": sorted(failed),
            "recovered_minima": sorted(seen),
            "missed_reference_minima": sorted(reference_minima - seen),
            "unevaluated_ids": sorted(unevaluated),
        })
    return {
        "reference_complete": reference_complete,
        "reference_optimizations": len(outcomes),
        "reference_minima": sorted(reference_minima),
        "clean_control_batches": clean_control_batches,
        "stop_wave": stop_wave,
        "first_full_recovery_wave": first_full_recovery_wave,
        "next_wave": next_wave if stop_wave is None else None,
        "waves": audit,
    }
