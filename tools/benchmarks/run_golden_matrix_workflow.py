#!/usr/bin/env python3
"""Run a small deterministic SWITCH→ORACLE→SMITH→ZAFF→MIFUNE→CYPHER workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
if os.environ.get("MATRIX_SMOKE_INSTALLED_RUNTIME") != "1":
    for source in sorted((ROOT / "packages").glob("*/src"), reverse=True):
        sys.path.insert(0, str(source))

from matrix_architect import build_zaff_seed_force_field  # noqa: E402
from matrix_architect.mifune import ZaffMifuneEvaluator  # noqa: E402
from matrix_apoc import APOC_CM5_PROVENANCE  # noqa: E402
from matrix_chem import write_xyz  # noqa: E402
from matrix_chem.primitive_coordinates import compiled_chem_kernel_identity  # noqa: E402
from matrix_core import ElectronicObservableOwner  # noqa: E402
from matrix_epoc import (  # noqa: E402
    CPCMConfinement,
    CPCMReactionField,
    EllipsoidalVdwConfinement,
)
from matrix_gui.owner_engines.exploration_view import analyze_exploration_archive  # noqa: E402
from matrix_link.internal_coordinates import nonlinear_internal_coordinate_step  # noqa: E402
from matrix_mifune import (  # noqa: E402
    AMU_TO_ELECTRON_MASS,
    CartesianState,
    VelocityVerlet,
)
from matrix_oracle import analyze_structure  # noqa: E402
from matrix_smith import (  # noqa: E402
    build_gic_b_matrix,
    evaluate_gic_values,
    write_gicforge_build_sections,
)
from matrix_switch import canonical_smiles, parse_smiles, smiles_to_cartesian  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_workflow(output: Path, *, seed_reference: Path | None = None) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    native_identity = compiled_chem_kernel_identity()
    if native_identity.get("implementation") == "unavailable":
        raise RuntimeError("golden workflow requires the compiled matrix_chem kernel")

    graph = parse_smiles("O")
    geometry = smiles_to_cartesian("O", title="MATRIX golden water")
    xyz = write_xyz(
        output / "01-switch-water.xyz",
        geometry.atoms,
        geometry.coordinates_angstrom,
        comment=geometry.comment,
    )

    xyzin = output / "02-oracle-water.xyzin"
    topology = output / "02-oracle-topology.json"
    oracle = analyze_structure(
        xyz,
        xyzin,
        report=output / "02-oracle-report.json",
        topology_snapshot=topology,
    )
    sonic = write_gicforge_build_sections(xyzin)

    # Exercise the complete ORACLE -> SMITH -> LINK SOOP contract on a cyclic
    # molecule. SMITH alone combines the endocyclic and exocyclic SOOP pools.
    cyclic_geometry = smiles_to_cartesian("c1ccccc1", title="MATRIX SOOP smoke")
    cyclic_xyz = write_xyz(
        output / "02b-switch-benzene.xyz",
        cyclic_geometry.atoms,
        cyclic_geometry.coordinates_angstrom,
        comment=cyclic_geometry.comment,
    )
    cyclic_xyzin = output / "02b-oracle-benzene.xyzin"
    analyze_structure(
        cyclic_xyz,
        cyclic_xyzin,
        report=output / "02b-oracle-report.json",
        topology_snapshot=output / "02b-oracle-topology.json",
    )
    cyclic_sonic = write_gicforge_build_sections(cyclic_xyzin, symmetrize=False)
    primitive_by_id = {primitive.identifier: primitive for primitive in cyclic_sonic.primitives}
    soop_coordinate = next(
        index
        for index, coordinate in enumerate(cyclic_sonic.gics)
        if primitive_by_id[coordinate.primitive_id].function == "SOOP"
    )
    cyclic_coordinates = np.asarray(cyclic_sonic.reference_coordinates_angstrom, dtype=float)
    cyclic_target = evaluate_gic_values(cyclic_sonic)
    cyclic_target[soop_coordinate] += 0.003

    def evaluate_cyclic(coordinates):
        return (
            evaluate_gic_values(cyclic_sonic, coordinates_angstrom=coordinates),
            np.asarray(build_gic_b_matrix(cyclic_sonic, coordinates_angstrom=coordinates).rows),
        )

    link_step = nonlinear_internal_coordinate_step(
        cyclic_coordinates, cyclic_target, evaluate_cyclic
    )

    charges = np.asarray((-0.834, 0.417, 0.417))
    if seed_reference is None:
        field = build_zaff_seed_force_field(
            geometry.atoms,
            geometry.coordinates_angstrom,
            charges,
            charge_source="TIP3P-FB golden workflow",
            bond_order_source="ORACLE golden topology",
        )
    else:
        from matrix_architect.model import ZaffForceField
        field = ZaffForceField.from_dict(json.loads(seed_reference.read_text()))
        if (tuple(field.atoms) != tuple(geometry.atoms) or not np.array_equal(
                field.reference_coordinates_angstrom, geometry.coordinates_angstrom)):
            raise ValueError("golden replay requires the exact archived field geometry")
    zaff_path = output / "03-zaff-seed.json"
    zaff_path.write_text(
        json.dumps(field.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    evaluator = ZaffMifuneEvaluator(field)
    state = CartesianState(
        coordinates_bohr=geometry.coordinates_angstrom / 0.529177210903,
        velocities_bohr_per_atomic_time=np.zeros((3, 3)),
        masses_electron=np.asarray((15.999, 1.008, 1.008)) * AMU_TO_ELECTRON_MASS,
        mobile_atoms=np.ones(3, dtype=bool),
    )
    propagator = VelocityVerlet(0.02)
    values = []
    energies = []
    frames = []
    for _ in range(24):
        state, diagnostic = propagator.step(state, evaluator)
        distances = (
            np.linalg.norm(state.coordinates_bohr[0] - state.coordinates_bohr[1]),
            np.linalg.norm(state.coordinates_bohr[0] - state.coordinates_bohr[2]),
        )
        values.append(distances)
        energies.append(diagnostic.potential_energy_hartree * 627.5094740631)
        frames.append(state.coordinates_bohr * 0.529177210903)
    values_array = np.asarray(values)
    lower = np.min(values_array, axis=0)
    upper = np.max(values_array, axis=0)
    padding = np.maximum(1.0e-8, 0.05 * np.maximum(upper - lower, 1.0e-8))
    archive = output / "04-mifune-cypher-keymaker.npz"
    np.savez_compressed(
        archive,
        schema=np.asarray("matrix.golden_workflow.trajectory.v1"),
        sampler=np.asarray("MOLECULAR_DYNAMICS"),
        active_variable_values=values_array,
        bounds=np.column_stack((lower - padding, upper + padding)),
        sample_energy_kcal_per_mol=np.asarray(energies),
        frames_angstrom=np.asarray(frames),
    )
    keymaker = analyze_exploration_archive(archive, maximum_representatives=8, workers=1)

    reaction_field = CPCMReactionField.compile(
        CPCMConfinement(
            center_bohr=np.zeros(3),
            semiaxes_bohr=np.asarray((4.0, 6.0, 5.0)),
            rotation=np.eye(3),
            dielectric=np.inf,
            maximum_degree=5,
        )
    ).evaluate(np.asarray(((0.2, 0.3, 0.1), (-0.4, 0.1, -0.2))), np.asarray((0.7, -0.4)))
    confinement = EllipsoidalVdwConfinement(
        center_bohr=np.zeros(3),
        semiaxes_bohr=np.asarray((8.0, 6.0, 5.0)),
        rotation=np.eye(3),
        morse_parameters={"O": (0.0006, 0.5, 0.9)},
        gaussian_terms={"O": ((0.0012, 0.3, 0.8),)},
        layer_depth_bohr=2.5,
    ).evaluate(np.asarray(((6.5, 1.0, 0.2),)), ("O",))

    manifest = {
        "schema": "matrix.golden_workflow.v1",
        "passed": (
            oracle.status == "PASS"
            and oracle.atom_count == 3
            and oracle.bond_count == 2
            and len(sonic.primitives) >= 3
            and APOC_CM5_PROVENANCE.owner is ElectronicObservableOwner.APOC
            and sum(p.function == "SOOP" for p in cyclic_sonic.primitives) > 0
            and not any(p.function == "U" for p in cyclic_sonic.primitives)
            and link_step.converged
            and float(np.max(np.abs(link_step.residual))) < 1.0e-9
            and np.isfinite(reaction_field.energy_hartree)
            and np.isfinite(confinement.energy_hartree)
            and state.step == 24
            and keymaker["analysis_backend"] == "CYPHER"
            and keymaker["sample_count"] == 24
        ),
        "stages": {
            "native_chemistry": native_identity,
            "switch": {
                "canonical_smiles": canonical_smiles(graph),
                "atom_count": geometry.natoms,
            },
            "oracle": {
                "status": oracle.status,
                "bond_count": oracle.bond_count,
                "point_group": oracle.point_group,
                "topology_sha256": oracle.topology_sha256,
            },
            "smith": {
                "primitive_count": len(sonic.primitives),
                "gic_count": len(sonic.gics),
            },
            "apoc": {
                "cm5_owner": APOC_CM5_PROVENANCE.owner.value,
                "cm5_completeness": APOC_CM5_PROVENANCE.completeness.value,
            },
            "smith_link_soop": {
                "soop_count": sum(
                    primitive.function == "SOOP" for primitive in cyclic_sonic.primitives
                ),
                "legacy_u_count": sum(
                    primitive.function == "U" for primitive in cyclic_sonic.primitives
                ),
                "link_converged": bool(link_step.converged),
                "maximum_residual": float(np.max(np.abs(link_step.residual))),
            },
            "epoc": {
                "reaction_field_energy_hartree": float(reaction_field.energy_hartree),
                "confinement_energy_hartree": float(confinement.energy_hartree),
            },
            "zaff": {
                "identifier": field.metadata["identifier"],
                "analytic_gradient": True,
            },
            "mifune": {
                "steps": state.step,
                "evaluation_count": evaluator.evaluation_count,
                "final_energy_hartree": state.energy_hartree,
            },
            "cypher_keymaker": {
                "analysis_backend": keymaker["analysis_backend"],
                "sample_count": keymaker["sample_count"],
                "cluster_count": keymaker["cluster_count"],
                "selected_count": keymaker["selected_count"],
            },
        },
        "artifacts": {
            path.name: _sha256(path)
            for path in (
                xyz,
                xyzin,
                topology,
                cyclic_xyz,
                cyclic_xyzin,
                zaff_path,
                archive,
            )
        },
    }
    manifest_path = output / "matrix-golden-workflow.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-reference", type=Path, help="Explicit archived field for fixed-model replay")
    args = parser.parse_args()
    manifest = run_workflow(args.output.resolve(), seed_reference=args.seed_reference)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0 if manifest["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
