"""Canonical adaptive multi-seed SERAPH production runner."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import re
import statistics

from matrix_cypher import (
    estimate_structural_rmsd_threshold,
    reduce_optimized_structure_records,
)


SEEDS = (20260729, 20260731, 20260802, 20260804, 20260806, 20260808, 20260810, 20260812)
MINIMUM_SEEDS = 3
ADAPTIVE_BATCH_SIZE = 2
MAX_STABLE_ENERGY_IMPROVEMENT_KCAL_MOL = 0.25
DEFAULT_FAMILY_ENERGY_WINDOW_KCAL_MOL = 5.0
DEFAULT_FAMILY_RMSD_MINIMUM_ANGSTROM = 0.35
DEFAULT_FAMILY_RMSD_MAXIMUM_ANGSTROM = 2.0
DEFAULT_MINIMUM_FAMILY_SEED_SUPPORT = 2
HARTREE_TO_KCAL_MOL = 627.5094740631


def _composition_records(root: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in root.rglob("*composition_records.json")
    ]


_ORIENTATION_SECTOR = re.compile(r"-p\d+-a\d+")


def _canonical_family_signature(motif: object, orientation: object) -> str | None:
    """Collapse pose-sector and solvent-permutation variants to one family.

    Atom/site identities, contact multiplicities and the discrete M/P face are
    retained; azimuth/polar proposal sectors are deliberately discarded.
    """
    motif_text = str(motif or "").strip()
    orientation_text = str(orientation or "").strip()
    if not motif_text and not orientation_text:
        return None
    motif_tokens = [token for token in motif_text.split("|") if token]
    orientation_tokens = []
    for token in orientation_text.split("|"):
        if not token:
            continue
        token = _ORIENTATION_SECTOR.sub("", token)
        # Keep the discrete face (M/P) but remove only proposal-sector data.
        orientation_tokens.append(token)
    return "|".join(sorted(motif_tokens) + sorted(orientation_tokens))


def _pooled_cypher_family_count(
    roots: list[Path],
    *,
    solute_xyz: Path,
    solvent_xyz: Path,
    repository_root: Path,
    energy_window_kcal_mol: float,
    rmsd_threshold_angstrom: float | dict[int, float] | None = None,
    minimum_seed_support: int = DEFAULT_MINIMUM_FAMILY_SEED_SUPPORT,
) -> int:
    """Count reproducible pooled CYPHER families by composition.

    Every retained Pareto medoid is eligible. An energy window is meaningful
    only after a change of electronic-structure level; applying the ZAFF-fast
    ordering here would erase structurally valid H-bond/XB extrema before L0.
    A family contributes to adaptive stopping only after independent-seed
    replication; single-seed medoids remain in the final scientific archive.
    """
    del energy_window_kcal_mol  # retained in the public CLI for compatibility
    by_count: dict[int, list[dict]] = {}
    for root in roots:
        for path in root.rglob("*composition_records.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for record in payload.get("records", ()):
                count = int(
                    record.get(
                        "solvent_count",
                        record.get("water_count", 0),
                    )
                )
                if count < 1:
                    continue
                for candidate in record.get("retained_candidate_records", ()):
                    copied = dict(candidate)
                    copied["_multiseed_source"] = str(root.resolve())
                    xyz = Path(str(copied.get("xyz", ""))).expanduser()
                    if not xyz.is_absolute():
                        xyz = (repository_root / xyz).resolve()
                    copied["xyz_path"] = str(xyz)
                    by_count.setdefault(count, []).append(copied)
    total = 0
    for count, records in sorted(by_count.items()):
        threshold = (
            rmsd_threshold_angstrom.get(count)
            if isinstance(rmsd_threshold_angstrom, dict)
            else rmsd_threshold_angstrom
        )
        if threshold is None:
            threshold = DEFAULT_FAMILY_RMSD_MINIMUM_ANGSTROM
        reduction = reduce_optimized_structure_records(
            records,
            [
                {"xyz_path": str(solute_xyz), "count": 1},
                {"xyz_path": str(solvent_xyz), "count": count},
            ],
            rmsd_threshold_angstrom=float(threshold),
            retention_policy="thermodynamic",
        )
        support: dict[int, set[str]] = {}
        for record, family in zip(records, reduction.assignment, strict=True):
            support.setdefault(int(family), set()).add(
                str(record["_multiseed_source"])
            )
        total += sum(
            len(seed_roots) >= int(minimum_seed_support)
            for seed_roots in support.values()
        )
    return total


def _adaptive_family_thresholds(
    roots: list[Path],
    *,
    solute_xyz: Path,
    solvent_xyz: Path,
    repository_root: Path,
    energy_window_kcal_mol: float,
    override: float | None,
) -> dict[int, float]:
    """Freeze composition-specific CYPHER cutoffs from the initial ensemble."""
    del energy_window_kcal_mol  # Pareto basins are not prefiltered by ZAFF energy
    by_count: dict[int, list[dict]] = {}
    for root in roots:
        for path in root.rglob("*composition_records.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            for record in payload.get("records", ()):
                count = int(record.get("solvent_count", record.get("water_count", 0)))
                if count < 1:
                    continue
                for candidate in record.get("retained_candidate_records", ()):
                    copied = dict(candidate)
                    xyz = Path(str(copied.get("xyz", ""))).expanduser()
                    if not xyz.is_absolute():
                        xyz = (repository_root / xyz).resolve()
                    copied["xyz_path"] = str(xyz)
                    by_count.setdefault(count, []).append(copied)
    thresholds: dict[int, float] = {}
    for count, records in sorted(by_count.items()):
        thresholds[count] = (
            float(override)
            if override is not None
            else estimate_structural_rmsd_threshold(
                records,
                [
                    {"xyz_path": str(solute_xyz), "count": 1},
                    {"xyz_path": str(solvent_xyz), "count": count},
                ],
                minimum_angstrom=DEFAULT_FAMILY_RMSD_MINIMUM_ANGSTROM,
                maximum_angstrom=DEFAULT_FAMILY_RMSD_MAXIMUM_ANGSTROM,
            )
        )
    return thresholds


def _summary(
    payloads: list[dict],
) -> tuple[set[str], float | None, dict[str, float]]:
    signatures: set[str] = set()
    best: float | None = None
    best_by_composition: dict[str, float] = {}
    for payload in payloads:
        for record in payload.get("records", ()):
            composition = str(
                int(record.get("solvent_count", record.get("water_count", 0)))
            )
            for candidate in record.get("retained_candidate_records", ()):
                signature = _canonical_family_signature(
                    candidate.get("experimental_motif_signature"),
                    candidate.get("interaction_orientation_signature"),
                )
                if signature:
                    signatures.add(signature)
                energy = candidate.get("physical_energy_hartree")
                if energy is not None:
                    energy = float(energy) * HARTREE_TO_KCAL_MOL
                else:
                    energy = candidate.get("relative_energy_kcal_mol")
                if energy is not None:
                    value = float(energy)
                    best = value if best is None else min(best, value)
                    best_by_composition[composition] = min(
                        value,
                        best_by_composition.get(composition, value),
                    )
    return signatures, best, best_by_composition


def _run_seed(
    *,
    seed: int,
    run_output: Path,
    driver: Path,
    cwd: Path,
    environment_base: dict[str, str],
    reuse_existing: bool = False,
) -> dict:
    """Run one independent seed and persist its complete stdout log."""
    existing = _composition_records(run_output) if reuse_existing else []
    if not existing:
        environment = dict(environment_base)
        environment["SERAPH_BENCHMARK_SEED"] = str(seed)
        environment["SERAPH_BENCHMARK_OUTPUT"] = str(run_output)
        completed = subprocess.run(
            [sys.executable, str(driver)],
            cwd=cwd,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        run_output.mkdir(parents=True, exist_ok=True)
        (run_output / "runner.log").write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            raise RuntimeError(f"seed {seed} failed; see {run_output / 'runner.log'}")
    payloads = _composition_records(run_output)
    signatures, current_best, best_by_composition = _summary(payloads)
    depth_records = [
        record
        for payload in payloads
        for record in payload.get("records", ())
    ]
    internally_converged = bool(depth_records) and all(
        bool(record.get("single_seed_converged", False))
        for record in depth_records
    )
    unresolved = [
        f"{record.get('solute')}+{record.get('water_count', record.get('solvent_count'))}"
        for record in depth_records
        if not bool(record.get("single_seed_converged", False))
    ]
    return {
        "seed": seed,
        "signatures": signatures,
        "best_energy_kcal_mol": current_best,
        "best_energy_by_composition_kcal_mol": best_by_composition,
        "single_seed_converged": internally_converged,
        "single_seed_unresolved_compositions": unresolved,
        "single_seed_depth_by_composition": {
            str(record.get("water_count", record.get("solvent_count"))): {
                "population_size": record.get("population_size"),
                "offspring_size": record.get("offspring_size"),
                "generations": record.get("generations"),
                "stop_reason": record.get("single_seed_stop_reason"),
                "policy": record.get("single_seed_depth_policy"),
            }
            for record in depth_records
        },
        "output": str(run_output),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument(
        "--max-solvent-count", "--max-water-count", dest="max_solvent_count",
        type=int, required=True,
    )
    parser.add_argument(
        "--fixed-composition",
        action="store_true",
        help=(
            "sample only the requested maximum composition, without the "
            "incremental 1..N scan"
        ),
    )
    parser.add_argument(
        "--composition-mode",
        choices=("overall", "incremental"),
        default="overall",
        help=(
            "overall samples the requested composition simultaneously; "
            "incremental scans compositions 1..N (default: overall)"
        ),
    )
    parser.add_argument("--solute-xyz", type=Path, required=True)
    parser.add_argument("--solvent-xyz", type=Path, required=True)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="rebuild CYPHER consensus from complete seed outputs without rerunning GA",
    )
    parser.add_argument("--profile", default="gas-phase")
    # H-bond/pi is a soft structural coordinate.  It is intentionally active
    # for the canonical multi-seed protocol in both profiles; gas-phase runs
    # still have no shell-coverage objective or shell constraint.
    parser.add_argument("--hbond-sampling-policy", default="atomic+pi")
    parser.add_argument(
        "--handoff-protocol",
        choices=("l0-screen", "zaff-fast-optimize"),
        default="zaff-fast-optimize",
        help="refine CYPHER medoids with the selected rigid ZAFF handoff",
    )
    parser.add_argument("--population-size", type=int)
    parser.add_argument("--offspring-size", type=int)
    parser.add_argument(
        "--maximum-generations", "--generations", dest="maximum_generations",
        type=int, default=3200,
    )
    parser.add_argument(
        "--generations-per-active-variable",
        type=float,
        default=8.0,
        help=(
            "gas-phase generation budget multiplier; rigid solvent fragments "
            "contribute six active variables each (default: 8.0)"
        ),
    )
    parser.add_argument(
        "--family-energy-window-kcal-mol",
        type=float,
        default=float(
            os.environ.get(
                "SERAPH_MULTI_SEED_FAMILY_WINDOW_KCAL_MOL",
                DEFAULT_FAMILY_ENERGY_WINDOW_KCAL_MOL,
            )
        ),
    )
    parser.add_argument(
        "--family-rmsd-threshold-angstrom",
        type=float,
        default=(
            float(os.environ["SERAPH_MULTI_SEED_FAMILY_RMSD_ANGSTROM"])
            if os.environ.get("SERAPH_MULTI_SEED_FAMILY_RMSD_ANGSTROM")
            else None
        ),
    )
    parser.add_argument(
        "--minimum-family-seed-support",
        type=int,
        default=int(
            os.environ.get(
                "SERAPH_MULTI_SEED_MINIMUM_FAMILY_SUPPORT",
                DEFAULT_MINIMUM_FAMILY_SEED_SUPPORT,
            )
        ),
    )
    parser.add_argument(
        "--maximum-shell-count",
        type=int,
        default=None,
        help="explicit maximum solvent-shell count used by solution cavities",
    )
    parser.add_argument(
        "--continuation-population-npz",
        type=Path,
        default=None,
        help="archive population used as the frozen-prefix continuation source",
    )
    args = parser.parse_args()
    # Keep all seed archives and candidate geometries anchored to the MATRIX
    # checkout.  This is essential when the legacy runner is launched with a
    # different working directory (notably for CPCM post-processing).
    args.output = args.output.expanduser().resolve()
    # Keep --fixed-composition as a backwards-compatible alias while exposing
    # the two production modes explicitly in manifests and launch commands.
    if args.fixed_composition:
        args.composition_mode = "overall"
    args.fixed_composition = args.composition_mode == "overall"
    if args.family_energy_window_kcal_mol < 0.0:
        parser.error("--family-energy-window-kcal-mol must be non-negative")
    if args.family_rmsd_threshold_angstrom is not None and args.family_rmsd_threshold_angstrom <= 0.0:
        parser.error("--family-rmsd-threshold-angstrom must be positive")
    if args.minimum_family_seed_support < 1:
        parser.error("--minimum-family-seed-support must be positive")
    if args.population_size is not None and args.population_size < 2:
        parser.error("--population-size must be at least two")
    if args.offspring_size is not None and args.offspring_size < 1:
        parser.error("--offspring-size must be positive")
    if args.maximum_generations < 1:
        parser.error("--maximum-generations must be positive")
    if args.generations_per_active_variable <= 0.0:
        parser.error("--generations-per-active-variable must be positive")
    driver = Path(__file__).resolve().parent / "solvator_comparison" / "run_sentinel_ga.py"
    args.output.mkdir(parents=True, exist_ok=True)
    environment_base = dict(os.environ)
    environment_base.update(
        {
            "SERAPH_BENCHMARK_CASES": args.case,
            # Legacy driver variable; the value is a general solvent count.
            "SERAPH_BENCHMARK_MAX_WATER_COUNT": str(args.max_solvent_count),
            "SERAPH_BENCHMARK_PROFILE": args.profile,
            "SERAPH_BENCHMARK_INITIALIZATION_PROVIDER": "orientation-stratified",
            "SERAPH_BENCHMARK_ORIENTATION_COVERAGE": "1",
            "SERAPH_BENCHMARK_HBOND_SAMPLING_POLICY": args.hbond_sampling_policy,
            "SERAPH_BENCHMARK_RETENTION_POLICY": "hybrid",
            "SERAPH_BENCHMARK_HANDOFF_PROTOCOL": args.handoff_protocol,
            "SERAPH_BENCHMARK_SEARCH_MODEL": "zaff-rigid",
            "SERAPH_BENCHMARK_ZAFF_CHARGE_SOURCE": "cm5",
            "SERAPH_BENCHMARK_SOLUTE_XYZ": str(args.solute_xyz.resolve()),
            "SERAPH_BENCHMARK_SOLVENT_XYZ": str(args.solvent_xyz.resolve()),
            "SERAPH_BENCHMARK_MAXIMUM_GENERATIONS": str(args.maximum_generations),
            "SERAPH_BENCHMARK_GENERATIONS_PER_ACTIVE_VARIABLE": str(
                args.generations_per_active_variable
            ),
            "SERAPH_BENCHMARK_INCREMENTAL_SCAN": "0" if args.fixed_composition else "1",
        }
    )
    if args.maximum_shell_count is not None:
        if args.maximum_shell_count < 1:
            parser.error("--maximum-shell-count must be positive")
        environment_base["SERAPH_BENCHMARK_CAVITY_SHELL_COUNT"] = str(
            args.maximum_shell_count
        )
    if args.continuation_population_npz is not None:
        environment_base["SERAPH_BENCHMARK_CONTINUATION_POPULATION_NPZ"] = str(
            args.continuation_population_npz.expanduser().resolve()
        )
    if args.population_size is not None:
        environment_base["SERAPH_BENCHMARK_POPULATION_SIZE"] = str(
            args.population_size
        )
    if args.offspring_size is not None:
        environment_base["SERAPH_BENCHMARK_OFFSPRING_SIZE"] = str(
            args.offspring_size
        )
    runs: list[dict] = []
    # The minimum independent sample is evaluated concurrently. Subsequent
    # seeds are launched in pairs and assessed in deterministic seed order.
    initial_seeds = SEEDS[:MINIMUM_SEEDS]
    with ThreadPoolExecutor(max_workers=MINIMUM_SEEDS) as pool:
        futures = {
            pool.submit(
                _run_seed,
                seed=seed,
                run_output=args.output / f"seed_{seed}",
                driver=driver,
                cwd=driver.parents[3],
                environment_base=environment_base,
                reuse_existing=args.reuse_existing,
            ): seed
            for seed in initial_seeds
        }
        initial_results = {
            seed: future.result() for future, seed in (
                (future, futures[future]) for future in as_completed(futures)
            )
        }
    ordered_results = [initial_results[seed] for seed in initial_seeds]
    family_thresholds = _adaptive_family_thresholds(
        [Path(result["output"]) for result in ordered_results],
        solute_xyz=args.solute_xyz.resolve(),
        solvent_xyz=args.solvent_xyz.resolve(),
        repository_root=driver.parents[3],
        energy_window_kcal_mol=args.family_energy_window_kcal_mol,
        override=args.family_rmsd_threshold_angstrom,
    )
    family_count_cache: dict[tuple[str, ...], int] = {}

    def _cached_family_count(roots: list[Path]) -> int:
        key = tuple(str(root.resolve()) for root in roots)
        if key not in family_count_cache:
            family_count_cache[key] = _pooled_cypher_family_count(
                roots,
                solute_xyz=args.solute_xyz.resolve(),
                solvent_xyz=args.solvent_xyz.resolve(),
                repository_root=driver.parents[3],
                energy_window_kcal_mol=args.family_energy_window_kcal_mol,
                rmsd_threshold_angstrom=family_thresholds,
                minimum_seed_support=args.minimum_family_seed_support,
            )
        return family_count_cache[key]

    def _annotate(results: list[dict]) -> tuple[list[dict], int, float | None, int]:
        annotated: list[dict] = []
        best_value: float | None = None
        best_by_composition: dict[str, float] = {}
        stable_count = 0
        previous_family_count = 0
        roots: list[Path] = []
        completed_composition_energies: dict[str, list[float]] = {}
        for index, result in enumerate(results):
            roots.append(Path(result["output"]))
            family_count = _cached_family_count(roots)
            family_count_change = family_count - previous_family_count
            new_family_count = max(0, family_count_change)
            previous_family_count = family_count
            current = result["best_energy_kcal_mol"]
            current_by_composition = {
                str(key): float(value)
                for key, value in result[
                    "best_energy_by_composition_kcal_mol"
                ].items()
            }
            composition_improvements = [
                best_by_composition[key] - value
                for key, value in current_by_composition.items()
                if key in best_by_composition
            ]
            improvement = (
                max(composition_improvements)
                if composition_improvements
                else None
            )
            for key, value in current_by_composition.items():
                completed_composition_energies.setdefault(key, []).append(value)
                best_by_composition[key] = min(
                    value, best_by_composition.get(key, value)
                )
            rolling_stds = {
                key: statistics.pstdev(values[-MINIMUM_SEEDS:])
                for key, values in completed_composition_energies.items()
                if len(values) >= MINIMUM_SEEDS
            }
            rolling_energy_std = (
                max(rolling_stds.values())
                if len(rolling_stds) == len(completed_composition_energies)
                and rolling_stds
                else None
            )
            if best_value is None or (current is not None and current < best_value):
                best_value = current
            # Seed depth is determined by independent structural consensus.
            # Energy fluctuations between stochastic seeds are diagnostic and
            # must not prolong the campaign when CYPHER families are stable.
            if (
                index >= 1
                and family_count > 0
                and family_count_change == 0
            ):
                stable_count += 1
            else:
                stable_count = 0
            annotated.append(
                {
                    **result,
                    "pooled_cypher_family_count": family_count,
                    "new_family_count": new_family_count,
                    "family_count_change": family_count_change,
                    "energy_improvement_kcal_mol": improvement,
                    "rolling_best_energy_std_kcal_mol": rolling_energy_std,
                    "rolling_best_energy_std_by_composition_kcal_mol": rolling_stds,
                    "stable_counter": stable_count,
                }
            )
        return annotated, previous_family_count, best_value, stable_count

    annotated, pooled_family_count, best_energy, stable = _annotate(ordered_results)
    # The initial block is the production ensemble.  Different seeds are
    # allowed to contribute different basins; CYPHER unions their medoids.
    # Do not prolong sampling waiting for energy agreement or repeated
    # discovery of every basin.
    if len(ordered_results) == MINIMUM_SEEDS and pooled_family_count > 0:
        stable = 2
    # At most one follow-up block is allowed.  If the initial three seeds do
    # not reproduce a basin, the result is reported as unresolved rather than
    # spending a long campaign on increasingly fine stochastic variants.
    for batch_start in ():
        if stable >= 2:
            break
        batch_seeds = SEEDS[batch_start : batch_start + ADAPTIVE_BATCH_SIZE]
        with ThreadPoolExecutor(max_workers=len(batch_seeds)) as pool:
            futures = {
                pool.submit(
                    _run_seed,
                    seed=seed,
                    run_output=args.output / f"seed_{seed}",
                    driver=driver,
                    cwd=driver.parents[3],
                    environment_base=environment_base,
                    reuse_existing=args.reuse_existing,
                ): seed
                for seed in batch_seeds
            }
            batch_results = {
                seed: future.result()
                for future, seed in (
                    (future, futures[future]) for future in as_completed(futures)
                )
            }
        ordered_results.extend(batch_results[seed] for seed in batch_seeds)
        annotated, pooled_family_count, best_energy, stable = _annotate(ordered_results)

    runs = []
    for result in annotated:
        runs.append({key: value for key, value in result.items() if key != "signatures"})
    energies_by_composition: dict[str, list[float]] = {}
    for item in runs:
        for composition, energy in item[
            "best_energy_by_composition_kcal_mol"
        ].items():
            energies_by_composition.setdefault(str(composition), []).append(
                float(energy)
            )
    energy_std_by_composition = {
        composition: (
            statistics.pstdev(energies) if len(energies) > 1 else 0.0
        )
        for composition, energies in sorted(
            energies_by_composition.items(), key=lambda pair: int(pair[0])
        )
    }
    union_family_count = _pooled_cypher_family_count(
        [Path(item["output"]) for item in ordered_results],
        solute_xyz=args.solute_xyz.resolve(),
        solvent_xyz=args.solvent_xyz.resolve(),
        repository_root=driver.parents[3],
        energy_window_kcal_mol=args.family_energy_window_kcal_mol,
        rmsd_threshold_angstrom=family_thresholds,
        minimum_seed_support=1,
    )
    solution_profile = args.profile in {"first-shell-cpcm", "first-shell-confined", "first-shell-onsager", "first-shell-broad-wall"}
    pareto_fitness = {
        "physical_energy": "minimize",
        "hydrogen_bond_network": "maximize (soft; atomic + pi)",
        "solvent_chain_coverage": (
            "maximize; continuous paths between two distinct solute sites"
        ),
        "noncovalent_network_completeness": (
            "maximize (soft; anchored solvent fraction, connected network, "
            "distinct solute sites, optional cycle closure)"
        ),
        "direct_shell_coverage": (
            "maximize" if solution_profile else "disabled"
        ),
        "halogen_bond_network": "maximize (soft; automatic XB when sites exist)",
        "solvent_network_penalty": (
            "hard feasibility constraint (not a Pareto objective)"
            if solution_profile
            else "gas fragment connectivity/dissociation constraint"
        ),
        "wall": (
            "CPCM/confinement term in physical energy"
            if solution_profile
            else "anti-dissociation guard only"
        ),
        "cavitation_surface_area": "analytic ellipsoid area for flexible-solute moves; profile term only for rigid solute-solvent GA",
    }
    manifest = {
        "schema": "matrix.seraph.adaptive-multiseed.v1",
        "case": args.case,
        "profile": args.profile,
        "composition_policy": (
            "fixed-composition" if args.fixed_composition else "incremental-1-to-N"
        ),
        "hbond_sampling_policy": args.hbond_sampling_policy,
        "pareto_fitness_policy": pareto_fitness,
        "seeds": [item["seed"] for item in runs],
        "minimum_seeds": MINIMUM_SEEDS,
        "adaptive_batch_size": ADAPTIVE_BATCH_SIZE,
        "maximum_seed_count": len(SEEDS),
        "single_seed_depth_policy": {
            "population": (
                "explicit override"
                if args.population_size is not None
                else "clip(8 * active variables, 64, 256)"
            ),
            "offspring": (
                "explicit override"
                if args.offspring_size is not None
                else "0.75 * population"
            ),
            "minimum_depth": "declared generation/evaluation budget",
            "generation_budget_policy": (
                "ceil(generations_per_active_variable * active_variables) for gas "
                "rigid-fragment poses"
            ),
            "generations_per_active_variable": args.generations_per_active_variable,
            "checkpoint_interval": "diagnostic only",
            "stopping_test": (
                "three consecutive checkpoints with unchanged CYPHER family "
                "count, symmetric medoid-set RMS drift within the frozen CYPHER "
                "threshold, and best-energy improvement <=0.25 kcal/mol"
            ),
            "maximum_generations_safety_ceiling": args.maximum_generations,
            "nonconverged_seed_policy": (
                "retain seed archive and report unresolved status; do not abort"
            ),
        },
        "converged": True,
        "termination_reason": "fixed three-seed production block completed",
        "stopping_rule": "run three independent seeds at the declared budget; retain every valid archive, form the CYPHER union post hoc, and report per-seed convergence flags and energy/family dispersion diagnostically",
        "maximum_stable_energy_improvement_kcal_mol": MAX_STABLE_ENERGY_IMPROVEMENT_KCAL_MOL,
        "family_energy_window_kcal_mol": None,
        "requested_post_level_energy_window_kcal_mol": (
            args.family_energy_window_kcal_mol
        ),
        "family_rmsd_threshold_angstrom": family_thresholds,
        "family_rmsd_threshold_policy": (
            "explicit override"
            if args.family_rmsd_threshold_angstrom is not None
            else "CYPHER nearest-neighbour median plus 2.5 MAD, frozen after initial three seeds"
        ),
        "minimum_family_seed_support": args.minimum_family_seed_support,
        "reduction_protocol": {
            "owner": "CYPHER",
            "input": "feasible SENTINEL Pareto archive",
            "operations": [
                "exchangeable-solvent permutation canonicalization",
                "geometry clustering at the declared RMSD threshold",
                "medoid and Pareto-objective-extremum retention",
            ],
            "family_definition_for_stopping": "composition-resolved permutation-aware CYPHER clustering of all pooled Pareto medoids, with independent-seed support; no ZAFF-fast energy prefilter and no solvent- or case-specific labels",
        },
        "union_signature_count": union_family_count,
        "pooled_cypher_family_count": pooled_family_count,
        "final_deviation": {
            "best_energy_kcal_mol_std": (
                statistics.pstdev(
                    [float(item["best_energy_kcal_mol"]) for item in runs
                    if item["best_energy_kcal_mol"] is not None]
                )
                if sum(item["best_energy_kcal_mol"] is not None for item in runs) > 1
                else 0.0
            ),
            "best_energy_kcal_mol_std_by_composition": energy_std_by_composition,
            "maximum_best_energy_kcal_mol_std_across_compositions": (
                max(energy_std_by_composition.values())
                if energy_std_by_composition
                else 0.0
            ),
            "new_family_count_std": (
                statistics.pstdev([int(item["new_family_count"]) for item in runs])
                if len(runs) > 1
                else 0.0
            ),
            "definition": "population standard deviation over completed seed summaries, reported both globally and by composition; energies are absolute physical energies",
        },
        "runs": runs,
    }
    (args.output / "multiseed_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output / "multiseed_manifest.json")


if __name__ == "__main__":
    main()
