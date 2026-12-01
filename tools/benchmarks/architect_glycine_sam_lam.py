"""Read-only glycine SAM/LAM fit-coverage diagnostic from saved QM data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_architect import (
    assess_periodic_lam_scan, build_zaff_anharmonic_plan,
    require_lam_scan_coverage,
)
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_chem.nonbonded import nonbonded_cartesian_hessian_components
from matrix_gaussian import read_gaussian_fchk
from matrix_rama.torsions import TorsionProfile

from benchmarks.trinity_esalci_glycine_d3bj.compare import glycine_definition


ROOT = Path(__file__).resolve().parents[2]


def run() -> dict[str, object]:
    results: dict[str, object] = {"schema": "architect.glycine.sam_lam_audit.v1"}
    for label, folder in (
        ("I", ROOT / "benchmarks/trinity_esalci_glycine_d3bj"),
        ("II", ROOT / "benchmarks/trinity_esalci_glycine_ii_d3bj"),
    ):
        reference = read_gaussian_fchk(folder / "reference/reference.fchk")
        xyz = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
        definition = glycine_definition(xyz * BOHR_TO_ANGSTROM)
        population = json.loads((ROOT / "data/lcb26/enriched/PCS2" /
                                 f"glycine_{'Ip' if label == 'I' else 'IIn'}.cm5_mayer.json").read_text())
        bond_orders = np.asarray(population["mayer_bond_orders"], dtype=float)
        topology_bonds = tuple(sorted({
            tuple(sorted(int(atom) for atom in primitive.atoms))
            for gic in definition.gics if gic.family == "STRETCH"
            for primitive in definition.primitives
            if primitive.identifier == gic.primitive_id and len(primitive.atoms) == 2
        }))
        nonbonded_models = {}
        for pair_policy in ("collective_all_pairs", "discrete_graph"):
            nonbonded = nonbonded_cartesian_hessian_components(
                xyz, np.asarray(reference.atomic_numbers, dtype=int), topology_bonds,
                charges=np.asarray(population["cm5_charges_e"], dtype=float),
                charge_source="PCS2_PBE0_CM5_FROZEN_DIAGNOSTIC",
                electrostatic=True, uff_vdw=True, vdw_model="exppe_from_uff",
                one_four_scale=1.0, electrostatic_model="gaussian_erf_all_pairs",
                topology_scaling=pair_policy,
            )
            nonbonded_models[pair_policy] = {
                "vdw_energy_hartree": float(nonbonded.uff_vdw_energy),
                "vdw_gradient_max_hartree_per_bohr": float(
                    np.max(np.abs(nonbonded.uff_vdw_gradient))
                ),
                "total_gradient_max_hartree_per_bohr": float(
                    np.max(np.abs(nonbonded.total_gradient))
                ),
            }
        rotor_axes = sorted({
            tuple(sorted(primitive.atoms[1:3]))
            for gic in definition.gics if gic.family == "TORSION"
            for primitive in definition.primitives
            if primitive.identifier == gic.primitive_id
        })
        # Frozen ORACLE population evidence is from a different electronic
        # level/geometry, so this remains a coverage audit, not a certified fit.
        soft_torsions = [
            {"central_bond": [left - 1, right - 1],
             "central_bond_order": float(bond_orders[left - 1, right - 1]),
             "soft": TorsionProfile(
                 label=f"{left}-{right}",
                 central_bond_order=float(bond_orders[left - 1, right - 1]),
                 left_substituent_count=1,
                 right_substituent_count=1,
             ).stiffness() == "soft"}
            for left, right in rotor_axes
        ]
        plan = build_zaff_anharmonic_plan(
            definition, xyz * BOHR_TO_ANGSTROM,
            oracle_soft_torsions=soft_torsions,
            high_barrier_torsion_axes=tuple(
                evidence["central_bond"] for evidence in soft_torsions
                if not evidence["soft"]
            ),
        )
        scan = json.loads((folder / "torsion_dvr_relaxed.json").read_text())
        assessment = assess_periodic_lam_scan(
            scan["angle_rad"], scan["potential_cm"],
            maximum_harmonic_order=12, maximum_holdout_error=0.35,
        )
        # The saved scan rotates the C--C axis (atoms 1 and 5).  Several
        # internal dihedrals share that physical rotor and use the same scan.
        scanned_bond = frozenset(scan["dihedral_atoms_1_based"][1:3])
        covered = tuple(
            gic.identifier
            for gic in definition.gics if gic.family == "TORSION"
            for primitive in definition.primitives
            if primitive.identifier == gic.primitive_id
            and frozenset(primitive.atoms[1:3]) == scanned_bond
        )
        try:
            require_lam_scan_coverage(plan.coordinates, covered)
            missing = []
        except ValueError:
            missing = [coordinate.identifier for coordinate in plan.coordinates
                       if coordinate.large_amplitude_role == "PERIODIC_SCAN"
                       and coordinate.identifier not in covered]
        results[label] = {
            "method": scan["method"],
            "coordinate_count": len(plan.coordinates),
            "sam_count": sum(c.large_amplitude_role in {"LOCAL_DIAGONAL", "SMALL_AMPLITUDE_NONPERIODIC"}
                             for c in plan.coordinates),
            "lam_coordinate_count": sum(c.large_amplitude_role == "PERIODIC_SCAN"
                                        for c in plan.coordinates),
            "periodic_candidate_count": sum(
                c.large_amplitude_role == "PERIODIC_CANDIDATE"
                for c in plan.coordinates
            ),
            "saved_scan_axis_atoms_1_based": sorted(scanned_bond),
            "coordinate_ids_covered_by_saved_scan": list(covered),
            "missing_lam_coordinate_ids": missing,
            "distinct_rotor_axes_1_based": [list(axis) for axis in rotor_axes],
            "rotor_evidence": soft_torsions,
            "rotor_evidence_provenance": "ORACLE_PCS2_MAYER_WITH_EXISTING_RAMA_STIFFNESS_RULE",
            "nonbonded_model_comparison": nonbonded_models,
            "unscanned_rotor_axes_1_based": [
                list(axis) for axis, evidence in zip(rotor_axes, soft_torsions, strict=True)
                if evidence["soft"] and frozenset(axis) != scanned_bond
            ],
            "scan_point_count": assessment.sampled_points,
            "single_branch_fourier_accepted_order": assessment.accepted_harmonic_order,
            "best_fourier_order": assessment.best_harmonic_order,
            "best_raw_qm_holdout_maximum_cm1": assessment.best_holdout_maximum,
            "zaff3_fit_certified": False,
        }
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
