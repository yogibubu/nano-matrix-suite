from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from matrix_seraph.solution_protocol import prepare_solution_environment, run_solution_dynamics, _hash_file


def environment_request(tmp_path):
    source = tmp_path / "solute.xyz"
    source.write_text("3\nwater fixture; no electronic acquisition\nO 0.0 0.0 0.0\nH .9572 0.0 0.0\nH -.24 .927 0.0\n")
    return dict(solute=str(source), oracle_options=dict(bond_order_model="integer-connectivity",
        population_method="auto", cartesian_symmetrization="inspect"), solvent="tip3p-fb",
        construction=dict(solvent_count=4, shell_count=1, end_clearance_angstrom=1., seed=73),
        solute_masses_dalton=[15.9994, 1.0079, 1.0079], solute_policy="fixed")


def test_real_perception_spherical_parent_carving_and_mifune_initial_handoff(tmp_path):
    request = environment_request(tmp_path)
    result = prepare_solution_environment(request, tmp_path / "prepared")
    assert result["oracle"]["atom_count"] == 3
    assert result["solvent_count"] == 4
    assert result["pure_solvent_calibration_geometry"] == "sphere"
    assert result["insertion"] == "whole-molecule cavity carving"
    with np.load(result["initial_state"]) as data:
        assert data["coordinates_bohr"].shape == (15, 3)
        assert not data["mobile_atoms"][:3].any()
        assert data["mobile_atoms"][3:].all()
        # Whole rigid waters remain unchanged by the sphere-to-ellipsoid map.
        waters = data["coordinates_bohr"][3:].reshape(4, 3, 3)
        distances = np.linalg.norm(waters[:, :, None]-waters[:, None, :], axis=-1)
        np.testing.assert_allclose(distances, np.broadcast_to(distances[0], distances.shape), atol=1e-12)
    # Repeating preparation preserves completed artifacts, including file bytes.
    before = Path(result["initial_state"]).read_bytes()
    again = prepare_solution_environment(request, tmp_path / "prepared")
    assert again == result
    assert Path(result["initial_state"]).read_bytes() == before
    request["construction"]["seed"] += 1
    with pytest.raises(ValueError, match="existing environment differs"):
        prepare_solution_environment(request, tmp_path / "prepared")


def test_dynamics_handoff_pins_field_boundary_and_resume_without_running_md(tmp_path, monkeypatch):
    import matrix_mifune.cli as cli
    import matrix_mifune.workflow as workflow
    prepare_solution_environment(environment_request(tmp_path), tmp_path / "prepared")
    field = tmp_path / "field.json"; field.write_text('{"fixture":"existing analytic field"}')
    observed = {}
    evaluator = object()

    def factory(specification, settings):
        observed["factory"] = specification, settings
        return evaluator

    def run(initial, output, config, received, *, checkpoint_path, resume):
        observed["run"] = initial, config, received, resume
        Path(output).write_bytes(b"completed-owner-trajectory")
        Path(checkpoint_path).write_text("{}")
        return SimpleNamespace(output_path=output, checkpoint_path=checkpoint_path,
                               completed_steps=10, sampled_frames=2)

    monkeypatch.setattr(cli, "_load_evaluator", factory)
    monkeypatch.setattr(workflow, "run_configured_dynamics", run)
    request = dict(environment_file=str(tmp_path / "prepared/environment.json"),
        field_artifact=str(field), field_sha256=_hash_file(field), config=dict(steps=10),
        evaluator_factory="existing_owner:analytic_evaluator", phase="equilibration")
    result = run_solution_dynamics(request, tmp_path / "md")
    assert result["completed_steps"] == 10
    assert observed["run"][2] is evaluator
    assert observed["factory"][1]["field_sha256"] == _hash_file(field)
    assert observed["run"][1]["checkpoint_metadata"]["environment_sha256"] == _hash_file(request["environment_file"])
    checkpoint = tmp_path / "md/equilibration.checkpoint.json"; checkpoint.write_text("{}")
    with pytest.raises(ValueError, match="resume"):
        run_solution_dynamics(request, tmp_path / "md")
    request["resume"] = True
    run_solution_dynamics(request, tmp_path / "md")
    assert observed["run"][3]
    request["field_sha256"] = "wrong"
    with pytest.raises(ValueError, match="field changed"):
        run_solution_dynamics(request, tmp_path / "other")


def test_actual_tiny_mifune_archive_to_cypher_descriptor_handoff(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from matrix_mifune.cartesian import AnalyticEvaluation
    from matrix_seraph.solution_protocol import describe_solution_trajectory
    from matrix_cypher.solution_spectroscopy import prepare_solution_spectroscopy
    environment_request_data = environment_request(tmp_path)
    prepared = tmp_path / "prepared"
    environment = prepare_solution_environment(environment_request_data, prepared)
    module = ModuleType("solution_protocol_test_field")

    class ZeroAnalyticFixture:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(0., np.zeros_like(xyz))

    module.create = lambda settings: ZeroAnalyticFixture()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    field = tmp_path / "fixture-field.json"; field.write_text('{"model":"zero analytic interface fixture"}')
    # Four cheap numerical steps verify the handoff, not a solvent model.
    request = dict(environment_file=str(prepared / "environment.json"), field_artifact=str(field),
        field_sha256=_hash_file(field), evaluator_factory=module.__name__+":create", phase="equilibration",
        config=dict(steps=4, sample_every=2, integrator=dict(kind="velocity-verlet", time_step_atomic=.1)))
    md = run_solution_dynamics(request, tmp_path / "md")
    descriptor_request = dict(environment_file=str(prepared / "environment.json"),
        trajectory=md["output"], trajectory_sha256=md["trajectory_sha256"], conformer_id="c0",
        conformer_probability=1., unbiased_equilibrium=True, sampling_temperature_K=300.,
        descriptor_policy=dict(solute_sites=[0], solvent_site=0, neighbors_per_site=2),
        hydrogen_bond_signatures=[[0], [0]], quantum_region_signatures=["shell0", "shell0"])
    record = describe_solution_trajectory(descriptor_request)
    assert np.asarray(record["descriptors"]).shape == (2, 2)
    assert record["conditional_frame_probabilities"] == [.5, .5]
    plan = prepare_solution_spectroscopy(dict(schema="matrix.cypher.solution_spectroscopy_request.v1",
        stage="prepare", scenario="rigid_water", temperature_K=300., conformers=[record],
        environment={k: environment[k] for k in ("ellipsoid_semiaxes_angstrom", "ellipsoid_center_angstrom", "ellipsoid_orientation")} | {"first_shell_quantum": True},
        clustering=dict(rms_threshold=.5, seed=734)))
    assert len(plan["groups"]) == 1
    assert plan["groups"][0]["probability"] == 1.
    assert plan["reference_requirements"][0]["refinement_owner"] == "LINK"
    evidence_path = tmp_path / "equilibrated.json"
    evidence_path.write_text(json.dumps(md))
    production = dict(request, phase="production", equilibration_evidence_file=str(evidence_path),
                      equilibration_evidence_sha256=_hash_file(evidence_path))
    continued = run_solution_dynamics(production, tmp_path / "production")
    assert continued["completed_steps"] == 8
    with np.load(continued["output"]) as data:
        np.testing.assert_array_equal(data["sample_steps"], [6, 8])
