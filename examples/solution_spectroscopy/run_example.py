"""Synthetic, small finite-model integration example; no molecular calculation."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from matrix_gui.keymaker_cli import run
from matrix_trinity.solution_pmm import reference_from_owner, observable_channel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    root = args.outdir.resolve(); root.mkdir(parents=True, exist_ok=True)
    sampling = dict(schema="matrix.cypher.solution_spectroscopy_request.v1", stage="prepare",
        scenario="flexible_water", temperature_K=300.,
        environment=dict(ellipsoid_semiaxes_angstrom=[10., 9., 8.],
            ellipsoid_center_angstrom=[0., 0., 0.], ellipsoid_orientation=np.eye(3).tolist(), first_shell_quantum=True),
        clustering=dict(rms_threshold=.5, seed=734),
        conformers=[dict(id=name, probability=p, descriptors=[[0.], [.1]],
            frame_ids=[name+"-a", name+"-b"], conditional_frame_probabilities=[.5, .5],
            hydrogen_bond_signatures=[[1], [1]], quantum_region_signatures=[name+"-shell"]*2,
            sampling=dict(sampler="MD", source_sha256="synthetic-interface-fixture-"+name, temperature_K=300.))
            for name, p in (("c0", .25), ("c1", .75))])
    request_path = root / "prepare-request.json"
    request_path.write_text(json.dumps(dict(schema="matrix.seraph.solution_protocol_request.v1", stage="prepare", payload=sampling), indent=2))
    plan_path = root / "prepare-result.json"
    assert run(["--solution-spectroscopy", str(request_path), "--solution-output", str(plan_path)]) == 0
    plan = json.loads(plan_path.read_text())["result"]
    references = {}
    for i, group in enumerate(plan["groups"]):
        energy = 1000.+100*i
        dipole = np.zeros((2, 2, 3)); dipole[0, 1, 0] = dipole[1, 0, 0] = 1.+i
        reference = reference_from_owner(
            SimpleNamespace(energies_cm=np.array([0., energy]), eigenvectors=np.eye(2)),
            {"electric_dipole": dipole}, basis_id=group["id"]+"-basis", coordinate_model="curvilinear",
            force_field_sha256="f"*64, kinetic_sha256="a"*64, producer="analytic-interface-fixture",
            environment_id=group["environment_id"], geometry_id=group["representative_frame_id"],
            nuclear_model="gvpt2+dvr", motion_partition=dict(small_amplitude_gvpt2=["stretch"],
                large_amplitude_quantum={"torsion": "dvr"}, classical=["solvent-poses"], stretching_modes=["stretch"]))
        perturbations = {frame: dict(basis_id=reference["basis_id"], environment_id=reference["environment_id"],
            geometry_id=reference["geometry_id"], delta_hamiltonian_cm=[[0., 0.],
                [0., 0. if frame == reference["geometry_id"] else 20.]]) for frame in group["frame_ids"]}
        references[group["id"]] = dict(reference=reference, perturbations=perturbations, plan_sha256=plan["plan_sha256"])
    assembly = dict(stage="assemble", plan=plan, references=references,
        axis_cm=np.linspace(800., 1300., 501).tolist(), hwhm_cm=4., channels=[observable_channel("IR")])
    path = root / "assemble-request.json"
    path.write_text(json.dumps(dict(schema="matrix.seraph.solution_protocol_request.v1", stage="assemble", payload=assembly), indent=2))
    result_path = root / "ensemble.json"
    assert run(["--solution-spectroscopy", str(path), "--solution-output", str(result_path)]) == 0
    result = json.loads(result_path.read_text())["result"]
    assert result["status"] == "assembled_finite_model"
    print(json.dumps(dict(output=str(result_path), groups=len(result["groups"]),
                         status=result["status"], molecular_accuracy_certified=False)))


if __name__ == "__main__":
    main()
