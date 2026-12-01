"""Simultaneous rigid-fragment GA for heterogeneous solvent compositions.

This runner is intentionally composition-driven: every listed solvent XYZ is
an independent rigid fragment with its own six pose variables.  It is the
general mixed-solvent counterpart of the homogeneous SERAPH benchmark runner.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
    sys.path.insert(0, str(source))

from matrix_seraph import MixedRigidPoseSpace, SeraphComponent, load_xyz_template  # noqa: E402
from matrix_sentinel import GeneticObjective, GeneticStrategy, PointEvaluation  # noqa: E402
from matrix_sentinel import feature_objective_hartree_batch  # noqa: E402
from matrix_zaff import (  # noqa: E402
    batch_candidate_interactions,
    batch_paired_candidate_interactions,
    cached_gfnff_fragment_metadata,
)

HARTREE_TO_KCAL = 627.5094740631
SEEDS = (20260729, 20260731, 20260802)


def _cm5_charges_for_xyz(path: Path, count: int) -> np.ndarray:
    """Load the matching intrinsic CM5 library record when available."""
    candidates = {
        path.stem,
        path.stem.replace("_pbe0_def2_tzvp", ""),
        path.stem.replace("_b3lyp_gd3bj", ""),
    }
    if "formic_acid" in candidates:
        candidates.add("cis-formic-acid")
    library = Path("/example/local-workspace/Documents/git/manuscripts/SERAPH/references/zaff_l0_records")
    for name in candidates:
        record = library / f"{name}.json"
        if record.exists():
            payload = json.loads(record.read_text(encoding="utf-8"))
            charges = payload.get("intrinsic_cm5_charges_e")
            if charges is not None and len(charges) == count:
                return np.asarray(charges, dtype=float)
    return np.zeros(count, dtype=float)


def _base():
    from benchmarks.seraph.solvator_comparison import run_sentinel_ga as module
    return module


def _pair_energy_batch(candidates, environments, candidate, environment, *, static=False):
    base = _base()
    ce = tuple(candidate.elements)
    ee = tuple(environment.elements)
    cn, cneigh, ccoord, cbonds = cached_gfnff_fragment_metadata(
        ce, tuple(np.asarray(candidate.coordinates_angstrom).ravel())
    )
    en, eneigh, ecoord, ebonds = cached_gfnff_fragment_metadata(
        ee, tuple(np.asarray(environment.coordinates_angstrom).ravel())
    )
    table = base._cached_zaff_pair_table(
        base.ZAFF_PARAMETER_SOURCE,
        tuple(map(int, cn)), tuple(map(float, candidate.charges_e)),
        tuple(map(int, cneigh)), tuple(map(float, ccoord)),
        tuple(map(int, en)), tuple(map(float, environment.charges_e)),
        tuple(map(int, eneigh)), tuple(map(float, ecoord)),
    )
    directional = base._cached_directional_cross_fragment(
        tuple(map(int, cn)), tuple(cbonds), tuple(map(int, en)), tuple(ebonds)
    )
    if static:
        indices, offsets = base._cached_pair_candidates(len(candidates), len(environments))
        eepsilon, ermin, _ewidth = base._element_parameters(ee)
        result = batch_candidate_interactions(
            candidates, environments,
            eepsilon, ermin, np.asarray(environment.charges_e),
            np.asarray(environment.charge_widths_angstrom),
            np.asarray(candidate.vdw_epsilon_kcal_per_mol),
            np.asarray(candidate.vdw_rmin_half_angstrom), np.asarray(candidate.charges_e),
            np.asarray(candidate.charge_widths_angstrom), indices, offsets,
            cutoff_angstrom=np.inf, dielectric=1.0,
            electrostatic_model="point_charge_all_pairs", radial_evaluation="analytic",
            requested_backend="cpu", resolved_short_range=table,
            resolved_directional=directional,
        )
    else:
        eepsilon, ermin, _ewidth = base._element_parameters(ee)
        result = batch_paired_candidate_interactions(
            candidates, environments,
            eepsilon, ermin, np.asarray(environment.charges_e),
            np.asarray(environment.charge_widths_angstrom),
            np.asarray(candidate.vdw_epsilon_kcal_per_mol),
            np.asarray(candidate.vdw_rmin_half_angstrom), np.asarray(candidate.charges_e),
            np.asarray(candidate.charge_widths_angstrom), dielectric=1.0,
            electrostatic_model="point_charge_all_pairs", radial_evaluation="analytic",
            resolved_short_range=table, resolved_directional=directional,
        )
    return np.asarray(result.total_kcal_per_mol, dtype=float)


def _mixed_energy_batch(fragments, solute_elements, solute, solute_charges, components):
    base = _base()
    count = len(fragments)
    total = np.zeros(len(fragments[0]), dtype=float)
    solute_template = type("Solute", (), {})()
    solute_template.elements = tuple(solute_elements)
    solute_template.coordinates_angstrom = np.asarray(solute)
    solute_template.charges_e = tuple(map(float, solute_charges))
    solute_template.vdw_epsilon_kcal_per_mol = base._element_parameters(tuple(solute_elements))[0]
    solute_template.vdw_rmin_half_angstrom = base._element_parameters(tuple(solute_elements))[1]
    solute_template.charge_widths_angstrom = base._element_parameters(tuple(solute_elements))[2]
    for index, component in enumerate(components):
        total += _pair_energy_batch(fragments[index], solute, component.template, solute_template, static=True)
    for left in range(1, count):
        for right in range(left):
            total += _pair_energy_batch(
                fragments[left], fragments[right], components[left].template,
                components[right].template, static=False
            )
    return total / HARTREE_TO_KCAL


def _config(solute_atoms, components):
    solvent_groups = []
    offset = solute_atoms
    for component in components:
        size = len(component.template.elements)
        solvent_groups.append(list(range(offset, offset + size)))
        offset += size
    direct = []
    solvent = []
    for group in solvent_groups:
        direct.extend({"kind": "coordination", "atoms": [i, j], "reference_distance_angstrom": 3.2, "exponent": 6}
                      for i in range(solute_atoms) for j in group)
    for left in range(1, len(solvent_groups)):
        for right in range(left):
            solvent.extend({"kind": "coordination", "atoms": [i, j], "reference_distance_angstrom": 3.2, "exponent": 6}
                           for i in solvent_groups[left] for j in solvent_groups[right])
    return {"features": [{
        "name": "noncovalent-network-completeness",
        "kind": "noncovalent-network-completeness", "index_base": 0,
        "solute_atoms": list(range(solute_atoms)), "solvent_molecules": solvent_groups,
        "direct_interactions": direct, "solvent_interactions": solvent,
        "target_direct_anchors": 2, "target_anchor_sites": 2,
        # Soft chemical prior: ammonia is the stronger acceptor than water in
        # formic-acid mixed microsolvation. Both chain orientations remain
        # admissible; this only separates them on the Pareto front.
        "anchor_prior_weights": [0.85, 1.0],
        "coefficient_kcal_mol": 0.0,
    }]}


def _clash_violation(coordinates, elements, groups):
    total = 0.0
    for left_index, left_group in enumerate(groups):
        for right_index in range(left_index):
            right_group = groups[right_index]
            for left in left_group:
                for right in right_group:
                    hydrogen_count = int(elements[left] == "H") + int(elements[right] == "H")
                    threshold = 1.20 if hydrogen_count == 2 else 1.35 if hydrogen_count == 1 else 2.20
                    distance = float(np.linalg.norm(coordinates[left] - coordinates[right]))
                    total += max(0.0, threshold - distance)
    return total


def _family_descriptor(coordinates, solute_atoms, fragment_groups):
    """Permutation-aware contact descriptor for mixed water/cosolvent poses."""
    solute = coordinates[:solute_atoms]
    values = []
    for group in fragment_groups:
        distances = np.linalg.norm(coordinates[list(group), None, :] - solute[None, :, :], axis=2)
        values.append(float(np.min(distances)))
    if len(fragment_groups) >= 2:
        left, right = fragment_groups[0], fragment_groups[1]
        values.append(float(np.min(np.linalg.norm(
            coordinates[list(left), None, :] - coordinates[list(right)][None, :, :], axis=2
        ))))
    return tuple(round(value / 0.25) * 0.25 for value in values)


def run_seed(seed, output, solute_xyz, solvent_xyzs):
    from matrix_chem import read_xyz_atoms_coords
    solute_elements, solute, _ = read_xyz_atoms_coords(solute_xyz)
    components = tuple(
        SeraphComponent(
            load_xyz_template(
                path, name=Path(path).stem,
                charges_e=_cm5_charges_for_xyz(Path(path), len(read_xyz_atoms_coords(path)[0])),
            ),
            1,
        )
        for path in solvent_xyzs
    )
    space = MixedRigidPoseSpace(components)
    center = np.mean(solute, axis=0)
    bounds = np.tile(np.asarray([[-8., 8.], [-8., 8.], [-8., 8.], [-np.pi, np.pi], [-np.pi, np.pi], [-np.pi, np.pi]]), (len(components), 1))
    bounds[::6, 0] += center[0]; bounds[::6, 1] += center[0]
    bounds[1::6, 0] += center[1]; bounds[1::6, 1] += center[1]
    bounds[2::6, 0] += center[2]; bounds[2::6, 1] += center[2]
    rotations = tuple((6*i+3, 6*i+4, 6*i+5) for i in range(len(components)))
    rigid = tuple(tuple(range(6*i,6*i+6)) for i in range(len(components)))
    strategy = GeneticStrategy(bounds, population_size=96, offspring_size=72, generations=96,
                               initialization="latin-hypercube", rotation_blocks=rotations,
                               rigid_pose_blocks=rigid, objectives=(
                                   GeneticObjective("physical-energy", source="physical-energy"),
                                   GeneticObjective("network", source="feature:noncovalent-network-completeness", sense="maximize"),
                               ), seed=seed)
    config = _config(len(solute_elements), components)
    while not strategy.complete:
        proposals = strategy.propose()
        values = np.asarray([p.values for p in proposals], dtype=float)
        realized = [space.realize(row) for row in values]
        batches = [np.stack([item[i] for item in realized]) for i in range(len(components))]
        coordinates = [np.vstack((solute, *[item[i] for i in range(len(components))])) for item in realized]
        energies = _mixed_energy_batch(
            batches, tuple(solute_elements), solute,
            _cm5_charges_for_xyz(solute_xyz, len(solute_elements)), components
        )
        all_elements = tuple(solute_elements) + tuple(
            symbol for component in components for symbol in component.template.elements
        )
        groups = [tuple(range(len(solute_elements)))]
        offset = len(solute_elements)
        for component in components:
            size = len(component.template.elements)
            groups.append(tuple(range(offset, offset + size)))
            offset += size
        _fe, feature_rows = feature_objective_hartree_batch(tuple({"cartesian":{"coordinates_angstrom": c.tolist()}} for c in coordinates), config=config)
        evaluations = []
        for p, e, row, coordinate in zip(proposals, energies, feature_rows, coordinates, strict=True):
            violation = _clash_violation(coordinate, all_elements, groups)
            energy = 1.0e6 if violation > 0.0 else float(e)
            evaluations.append(PointEvaluation(p.point_id, energy, physical_energy_hartree=energy, features=row, constraint_violation=violation))
        strategy.update(evaluations)
    output.mkdir(parents=True, exist_ok=True)
    fragment_groups = []
    offset = len(solute_elements)
    for component in components:
        size = len(component.template.elements)
        fragment_groups.append(tuple(range(offset, offset + size)))
        offset += size
    pareto_records = []
    for row_index, values in enumerate(strategy.pareto_population):
        fragments = space.realize(values)
        coordinates = np.vstack((solute, *fragments))
        pareto_records.append({
            "pose_values": [float(value) for value in values],
            "energy_hartree": float(strategy.pareto_values[row_index, 0]),
            "family_descriptor": list(_family_descriptor(coordinates, len(solute_elements), fragment_groups)),
            "xyz_coordinates_angstrom": coordinates.tolist(),
        })
    (output / f"seed_{seed}_pareto.json").write_text(json.dumps(pareto_records, indent=2) + "\n")
    payload = {"seed": seed, "active_variables": space.active_variables, "generations": len(strategy.generation_best_energy_hartree), "best_energy_hartree": strategy.best_energy_hartree, "pareto_size": len(strategy.pareto_population), "components": [c.template.name for c in components], "pareto_file": f"seed_{seed}_pareto.json"}
    (output / f"seed_{seed}.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--solute", type=Path, required=True)
    parser.add_argument("--solvent", type=Path, action="append", required=True)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda seed: run_seed(seed, args.output, args.solute, args.solvent), SEEDS))
    families = set()
    for result in results:
        records = json.loads((args.output / result["pareto_file"]).read_text())
        families.update(tuple(record["family_descriptor"]) for record in records)
    (args.output / "manifest.json").write_text(json.dumps({"schema":"matrix.seraph.mixed-ga.v1","seeds":results,"components":[p.stem for p in args.solvent],"family_descriptors":[list(value) for value in sorted(families)]}, indent=2) + "\n")
    print(args.output / "manifest.json")


if __name__ == "__main__":
    main()
