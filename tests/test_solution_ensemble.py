from types import SimpleNamespace
import json

import numpy as np
import pytest

from matrix_cypher.solution_spectroscopy import prepare_solution_spectroscopy, assemble_solution_spectroscopy
from matrix_trinity.solution_pmm import reference_from_owner


def sampling_request():
    return dict(schema="matrix.cypher.solution_spectroscopy_request.v1", stage="prepare",
        scenario="flexible_water", temperature_K=0.,
        environment=dict(ellipsoid_semiaxes_angstrom=[10., 9., 8.],
                         ellipsoid_center_angstrom=[0., 0., 0.],
                         ellipsoid_orientation=np.eye(3).tolist(), first_shell_quantum=True),
        clustering=dict(rms_threshold=.5, seed=734),
        conformers=[dict(id=name, probability=p, descriptors=[[0.], [.1]],
            frame_ids=[name+"-a", name+"-b"], conditional_frame_probabilities=[.5, .5],
            hydrogen_bond_signatures=[[1], [1]], quantum_region_signatures=[name+"-shell"]*2,
            sampling=dict(sampler="MD", source_sha256=name*64, temperature_K=300.))
            for name, p in (("c0", .25), ("c1", .75))])


def assembly_request():
    plan = prepare_solution_spectroscopy(sampling_request())
    refs = {}
    for i, group in enumerate(plan["groups"]):
        energy, mu = 1000.+100*i, 1.+i
        ref = reference_from_owner(SimpleNamespace(energies_cm=np.array([0., energy]),
            eigenvectors=np.eye(2)), {"mu": np.array([[0., mu], [mu, 0.]])[:, :, None]},
            basis_id=group["id"]+"-basis", coordinate_model="curvilinear",
            force_field_sha256="f"*64, kinetic_sha256="a"*64, producer="TRINITY",
            environment_id=group["environment_id"], geometry_id=group["representative_frame_id"],
            nuclear_model="gvpt2+dvr", motion_partition=dict(small_amplitude_gvpt2=["stretch"],
                large_amplitude_quantum={"torsion": "dvr"}, classical=["solvent-poses"],
                stretching_modes=["stretch"]))
        frames = {}
        for frame in group["frame_ids"]:
            frames[frame] = dict(basis_id=ref["basis_id"], geometry_id=ref["geometry_id"],
                environment_id=ref["environment_id"],
                delta_hamiltonian_cm=[[0., 0.], [0., 0. if frame == ref["geometry_id"] else 20.]])
        refs[group["id"]] = dict(reference=ref, plan_sha256=plan["plan_sha256"], perturbations=frames)
    return dict(stage="assemble", plan=plan, references=refs, axis_cm=np.linspace(800., 1300., 501).tolist(),
                hwhm_cm=4., channels=[dict(name="IR", operators=["mu"], form=[[1.]], units="au",
                                          population_convention="net_absorption")])


def test_conditional_clustering_anharmonic_baseline_and_pmm_match_direct_weighted_spectra():
    request = assembly_request()
    result = assemble_solution_spectroscopy(request)
    x = np.asarray(result["axis_cm"])
    lorentz = lambda center: 4./np.pi/((x-center)**2+16.)
    expected_baseline = .25*lorentz(1000.) + .75*4*lorentz(1100.)
    expected_total = .25*.5*(lorentz(1000.)+lorentz(1020.)) + .75*4*.5*(lorentz(1100.)+lorentz(1120.))
    np.testing.assert_allclose(result["channels"]["IR"]["reference"], expected_baseline, atol=1e-14)
    np.testing.assert_allclose(result["channels"]["IR"]["total"], expected_total, atol=1e-14)
    np.testing.assert_allclose(np.asarray(result["channels"]["IR"]["reference"])+
                               result["channels"]["IR"]["fluctuation"], expected_total, atol=1e-14)
    assert not result["scientific_accuracy_certified"]
    assert result["groups"][0]["probability"] == .25
    json.dumps(result, allow_nan=False)


def test_quantum_shell_membership_is_a_hard_partition_even_at_identical_geometry():
    request = sampling_request()
    request["conformers"][0]["quantum_region_signatures"] = ["shell-A", "shell-B"]
    plan = prepare_solution_spectroscopy(request)
    assert len(plan["groups"]) == 3
    assert len({g["environment_id"] for g in plan["groups"]}) == 3
    assert all(r["status"] == "awaiting_completed_owner_reference" for r in plan["reference_requirements"])


@pytest.mark.parametrize("corruption", ["weight", "ga", "missing_shell", "orientation"])
def test_sampling_contract_rejects_unphysical_or_unidentified_weights(corruption):
    request = sampling_request()
    if corruption == "weight": request["conformers"][0]["probability"] = .5
    if corruption == "ga": request["conformers"][0]["sampling"]["sampler"] = "GA"
    if corruption == "missing_shell": del request["conformers"][0]["quantum_region_signatures"]
    if corruption == "orientation": request["environment"]["ellipsoid_orientation"][0][0] = 2.
    with pytest.raises(ValueError): prepare_solution_spectroscopy(request)


@pytest.mark.parametrize("corruption", ["missing_reference", "missing_member", "nonzero_origin", "plan", "environment"])
def test_incomplete_or_double_counted_fluctuation_handoffs_fail(corruption):
    request = assembly_request()
    key = next(iter(request["references"]))
    record = request["references"][key]
    if corruption == "missing_reference": del request["references"][key]
    if corruption == "missing_member": record["perturbations"].pop(next(iter(record["perturbations"])))
    if corruption == "nonzero_origin": record["perturbations"][record["reference"]["geometry_id"]]["delta_hamiltonian_cm"][1][1] = 1.
    if corruption == "plan": request["plan"]["temperature_K"] = 200.
    if corruption == "environment": record["reference"]["environment_id"] = "other"
    with pytest.raises(ValueError): assemble_solution_spectroscopy(request)


def test_keymaker_registered_cli_executes_real_owner_pipeline(tmp_path):
    from matrix_gui.keymaker_cli import run
    from matrix_core import resolve_keymaker_protocol
    manifest = resolve_keymaker_protocol("solution-anharmonic-ensemble-pmm.v1")
    assert manifest.owner_api == "matrix_seraph.solution_protocol"
    path = tmp_path / "request.json"; path.write_text(json.dumps(dict(schema="matrix.seraph.solution_protocol_request.v1", stage="assemble", payload=assembly_request())))
    out = tmp_path / "result.json"
    assert run(["--solution-spectroscopy", str(path), "--solution-output", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["keymaker_protocol_sha256"] == manifest.sha256
    assert result["status"] == "assembled_finite_model"
    assert run(["--solution-spectroscopy", str(path)]) == 2


def test_available_solvents_preserve_bordat_dmso_identity():
    from matrix_seraph.solution_protocol import available_solution_solvents
    inventory = {v["name"]: v for v in available_solution_solvents()["solvents"]}
    assert {"tip3p-fb", "spc_water", "methanol", "acetonitrile", "chloroform",
            "carbon_tetrachloride", "dimethyl_sulfoxide"} <= set(inventory)
    assert inventory["dimethyl_sulfoxide"]["molecular_model"] == "Bordat-2003-united-atom"
    assert all(v["pure_solvent_calibration_geometry"] == "sphere" for v in inventory.values())


def test_new_catalog_preserves_all_previous_scientific_routes_and_manifests():
    from importlib.resources import files
    import hashlib
    root = files("matrix_core").joinpath("data")
    old_atlas = json.loads(root.joinpath("calculation_protocol_atlas_v36.json").read_text())
    new_atlas = json.loads(root.joinpath("calculation_protocol_atlas_v38.json").read_text())
    assert new_atlas["keymaker_routes"][:-1] == old_atlas["keymaker_routes"]
    assert new_atlas["protocols"] == old_atlas["protocols"]
    previous = json.loads(root.joinpath("keymaker_protocol_catalog_v29.json").read_text())
    archives = {
        entry['protocol_id']: entry
        for entry in json.loads(root.joinpath('keymaker_archives_v1.json').read_text())['protocols']
    }
    for entry in previous["protocols"]:
        archived = archives.get(entry['protocol_id'])
        if archived is not None:
            assert archived['sha256'] == entry['sha256']
            raw = root.joinpath(archived['resource']).read_bytes()
        else:
            raw = root.joinpath("keymaker_protocols", entry["resource"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]


def test_exported_reference_and_keymaker_envelope_match_documented_schemas():
    import jsonschema
    from pathlib import Path
    from matrix_seraph.solution_protocol import run_solution_protocol
    root = Path(__file__).resolve().parents[1] / "docs/schemas"
    request = assembly_request()
    ref = next(iter(request["references"].values()))["reference"]
    jsonschema.validate(ref, json.loads((root / "matrix.trinity.solution_reference.v1.json").read_text()))
    envelope = dict(schema="matrix.seraph.solution_protocol_request.v1", stage="assemble", payload=request)
    jsonschema.validate(envelope, json.loads((root / "matrix.seraph.solution_protocol_request.v1.json").read_text()))
    result = run_solution_protocol(envelope)
    jsonschema.validate(result, json.loads((root / "matrix.seraph.solution_protocol_stage_result.v1.json").read_text()))
