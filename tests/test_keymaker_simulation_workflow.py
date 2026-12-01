from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from matrix_chem import write_xyz
from matrix_mifune import AnalyticEvaluation
from matrix_gui.owner_engines.simulation_workflow import (
    L0_METHOD,
    L1_METHOD,
    POPULATION_METHOD,
    POPULATION_PROFILE,
    KeymakerSimulationWorkflow,
    simulation_intent,
    _electrostatic_coupling_contract,
)
from matrix_gui.owner_engines.geometry_optimization import (
    optimization_settings_for_level,
    validate_optimization_level,
)
from matrix_gui.web_app import KeymakerApplicationState
from matrix_gui.owner_engines import simulation_workflow
from matrix_gui.owner_engines import owner_bridge as simulation_owner_bridge
from matrix_gui.simulation_execution import JOB_SCHEMA
from matrix_gui.simulation_adapters import select_simulation_adapter
from matrix_gui.owner_engines.owner_bridge import run_mifune_bridge, run_sentinel_bridge
from matrix_gui.owner_engines.link_engine import (
    KeymakerLinkEngine,
    _aromatic_hydrogen_bond_coordination,
)
from matrix_gui.owner_engines.simulation_boundary import (
    assembled_body_geometries,
    resolve_boundary_contract,
)
from matrix_gui.owner_engines.simulation_preparation import validate_preparation
from matrix_gui.simulation_parameters import validate_parameters
from matrix_gui.owner_engines.simulation_diagnostics import analyze_convergence
from matrix_gui.simulation_export import (
    export_simulation_project,
    verify_simulation_export,
)
from matrix_gui.simulation_remote import stage_remote_request
from matrix_gui.simulation_queue import SimulationQueue
from matrix_gui.simulation_cost import (
    estimate_simulation_cost,
    record_cost_observation,
)
from matrix_gui.simulation_scheduler import (
    MachineProbe,
    choose_execution_target,
)
from tools.audit.validate_keymaker_simulation import run_validation


def _execute_authorized(workflow: KeymakerSimulationWorkflow) -> dict:
    staged = workflow.update("execute", {})
    assert staged["stage"] == "awaiting_authorization"
    return workflow.update(
        "execute",
        {"approved_plan_sha256": staged["job"]["plan_sha256"]},
    )


class _BridgeEngine:
    def configure_keymaker_simulation(self, *, request, boundary):
        del request
        return {
            "schema": "matrix.keymaker.engine_boundary_acknowledgement.v1",
            "owner": "SENTINEL",
            "boundary_signature": boundary["checkpoint_policy"]["boundary_signature"],
            "mean_field_potential_factory": boundary.get("mean_field_potential", {}).get(
                "factory", ""
            ),
            "strictly_repulsive": True,
            "analytic_gradient": True,
        }

    def evaluate_batch(self, points, *, request, active_variables):
        del request, active_variables
        return [
            {
                "energy_hartree": float(np.dot(point, point)),
                "elements": ["H", "H"],
                "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.7 + point[0], 0.0, 0.0]],
            }
            for point in points
        ]


class _MifuneBridgeEngine:
    def clone_for_keymaker_boundary(self):
        return type(self)()

    def configure_keymaker_simulation(self, *, request, boundary):
        del request
        return {
            "schema": "matrix.keymaker.engine_boundary_acknowledgement.v1",
            "owner": "MIFUNE",
            "boundary_signature": boundary["checkpoint_policy"]["boundary_signature"],
            "mean_field_potential_factory": boundary["mean_field_potential"]["factory"],
            "strictly_repulsive": True,
            "analytic_gradient": True,
        }

    def energy_gradient(self, coordinates_bohr):
        coordinates = np.asarray(coordinates_bohr, dtype=float)
        return AnalyticEvaluation(
            0.5 * float(np.sum(coordinates * coordinates)) * 1.0e-4,
            coordinates * 1.0e-4,
        )


class _ConstrainedBridgeEngine(_BridgeEngine):
    def evaluate_batch(self, points, *, request, active_variables):
        results = super().evaluate_batch(
            points,
            request=request,
            active_variables=active_variables,
        )
        for index, result in enumerate(results):
            result["constraint_violation"] = 0.25 if index == 0 else 0.0
        return results


@pytest.mark.parametrize(
    ("phrase", "sampler"),
    (
        ("fammi una simulazione GA", "GENETIC_ALGORITHM"),
        ("Fammi una simulazione MC", "MONTE_CARLO"),
        ("vorrei una simulazione MD", "MOLECULAR_DYNAMICS"),
        ("microsolvata questa molecola con tre acque", "GENETIC_ALGORITHM"),
        ("costruisci un cluster di solvente", "GENETIC_ALGORITHM"),
    ),
)
def test_keymaker_recognizes_simulation_intent(phrase, sampler):
    assert simulation_intent(phrase) == sampler


def test_keymaker_freezes_extended_lagrangian_qmmm_asc_contract():
    boundary = {
        "kind": "ellipsoid",
        "checkpoint_policy": {"boundary_signature": "shape-signature"},
    }
    contract = _electrostatic_coupling_contract(
        {
            "charge_coupling": "EXTENDED_LAGRANGIAN",
            "qm_charge_backend": "MATRIX-GFN2",
            "charge_update_every_steps": 1,
            "charge_frequency_per_femtosecond": 0.25,
            "charge_friction_per_femtosecond": 0.05,
            "charge_fictitious_mass": 1000.0,
            "charge_temperature_kelvin": 1.0,
        },
        boundary,
        [{"charge": 0}],
    )
    assert contract["mode"] == "EXTENDED_LAGRANGIAN"
    assert contract["qm_charge_update"]["execution"] == "resident-in-process"
    assert contract["qm_charge_update"]["population_export"] == "EVERY_POINT"
    assert contract["mm_response"]["model"] == "LOCAL_HBOND_CLOSED_FORM"
    assert contract["mm_response"]["qm_mm_charge_transfer"] == "PROJECT_TO_ZERO"
    assert contract["boundary_response"]["model"] == (
        "ELLIPSOIDAL_MISSING_COORDINATION_C2"
    )
    assert contract["asc"]["geometry_signature"] == "shape-signature"
    assert contract["propagation"]["update_hook"] == "MIFUNE_ON_STEP_COMPLETE"


def test_builtin_sentinel_bridge_runs_real_engine_contract(tmp_path, monkeypatch):
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.simulation_request.v1",
                "sampler": "GENETIC_ALGORITHM",
                "molecule_count": 2,
                "molecules": [],
                "parameters": {
                    "population_size": 4,
                    "generations": 2,
                    "islands": 1,
                },
                "search": {"coordinates": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _BridgeEngine(),
            {"factory": "validated:test-engine", "source": "test"},
        ),
    )

    output = run_sentinel_bridge(request)

    with np.load(output, allow_pickle=False) as archive:
        assert archive["sampler"].item() == "GENETIC_ALGORITHM"
        assert archive["active_variable_values"].shape == (8, 6)
        assert archive["coordinates_angstrom"].shape == (8, 2, 3)
    checkpoint = json.loads((tmp_path / "sentinel-checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["structures_produced"] == 8
    assert checkpoint["engine"]["factory"] == "validated:test-engine"


def test_sentinel_archive_records_raw_objectives_and_minimization_losses(tmp_path, monkeypatch):
    class FeatureEngine(_BridgeEngine):
        def evaluate_batch(self, points, *, request, active_variables):
            results = super().evaluate_batch(
                points, request=request, active_variables=active_variables
            )
            for index, result in enumerate(results):
                result["features"] = {
                    "continuous-hydrogen-bond-coordination": float(index + 1),
                    "continuous-aromatic-hydrogen-bond-coordination": float(2 * index + 1),
                }
            return results

    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.simulation_request.v1",
                "sampler": "GENETIC_ALGORITHM",
                "molecule_count": 2,
                "molecules": [],
                "parameters": {
                    "population_size": 4,
                    "generations": 1,
                    "islands": 1,
                },
                "analysis": {
                    "pareto_objectives": [
                        {
                            "name": "energy",
                            "source": "physical-energy",
                            "sense": "minimize",
                        },
                        {
                            "name": "hbond",
                            "source": ("feature:continuous-hydrogen-bond-coordination"),
                            "sense": "maximize",
                        },
                        {
                            "name": "hbond-pi",
                            "source": ("feature:continuous-aromatic-hydrogen-bond-coordination"),
                            "sense": "maximize",
                        },
                    ]
                },
                "search": {"coordinates": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            FeatureEngine(),
            {"factory": "validated:feature-engine", "source": "test"},
        ),
    )

    with np.load(run_sentinel_bridge(request), allow_pickle=False) as archive:
        raw = archive["objective_values"]
        loss = archive["objective_loss_values"]
        assert raw.shape[1] == 3
        np.testing.assert_allclose(loss[:, 0], raw[:, 0])
        np.testing.assert_allclose(loss[:, 1:], -raw[:, 1:])
        assert archive["objective_senses"].tolist() == [
            "minimize",
            "maximize",
            "maximize",
        ]


def test_sentinel_bridge_preserves_boundary_violations_for_constraint_dominance(
    tmp_path, monkeypatch
):
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.simulation_request.v1",
                "sampler": "GENETIC_ALGORITHM",
                "molecule_count": 2,
                "molecules": [],
                "boundary": {
                    "schema": "matrix.keymaker.confinement.v1",
                    "kind": "sphere",
                    "center_bohr": [0.0, 0.0, 0.0],
                    "semiaxes_bohr": [20.0, 20.0, 20.0],
                    "rotation": np.eye(3).tolist(),
                    "wall": {"constraint_safety_fraction": 5.0e-4},
                    "checkpoint_policy": {"boundary_signature": "test-boundary"},
                },
                "parameters": {
                    "population_size": 4,
                    "generations": 1,
                    "islands": 1,
                },
                "search": {"coordinates": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _ConstrainedBridgeEngine(),
            {"factory": "validated:constraint-engine", "source": "test"},
        ),
    )

    output = run_sentinel_bridge(request)

    with np.load(output, allow_pickle=False) as archive:
        assert np.count_nonzero(archive["constraint_violation"]) == 1
        assert archive["boundary_signature"].item() == "test-boundary"
    checkpoint = json.loads((tmp_path / "sentinel-checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["constraint_violations"] == 1
    assert checkpoint["engine_boundary_acknowledgement"]["status"] == "verified"


def test_npbc_bridge_rejects_engine_without_signed_boundary_acknowledgement(tmp_path, monkeypatch):
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.simulation_request.v1",
                "sampler": "GENETIC_ALGORITHM",
                "molecule_count": 2,
                "molecules": [],
                "boundary": {
                    "schema": "matrix.keymaker.confinement.v1",
                    "kind": "sphere",
                    "center_bohr": [0.0, 0.0, 0.0],
                    "semiaxes_bohr": [20.0, 20.0, 20.0],
                    "rotation": np.eye(3).tolist(),
                    "wall": {},
                    "mean_field_potential": {
                        "factory": ("matrix_zaff.ellipsoidal_repulsive_site_boundary")
                    },
                    "checkpoint_policy": {"boundary_signature": "signed-wall"},
                },
                "parameters": {"population_size": 4, "generations": 1},
                "search": {"coordinates": []},
            }
        ),
        encoding="utf-8",
    )
    engine = _BridgeEngine()
    engine.configure_keymaker_simulation = None
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            engine,
            {"factory": "invalid:no-ack", "source": "test"},
        ),
    )

    with pytest.raises(TypeError, match="acknowledge"):
        run_sentinel_bridge(request)


@pytest.mark.parametrize(
    ("sampler", "parameters"),
    (
        (
            "GENETIC_ALGORITHM",
            {"population_size": 4, "generations": 1, "islands": 1},
        ),
        (
            "MONTE_CARLO",
            {"walkers": 1, "steps": 2, "temperature_kelvin": 298.15},
        ),
    ),
)
def test_sentinel_bridge_forwards_seed_reproducibly(tmp_path, monkeypatch, sampler, parameters):
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _BridgeEngine(),
            {"factory": "validated:seed-engine", "source": "test"},
        ),
    )

    def run(label, seed):
        run_dir = tmp_path / label
        run_dir.mkdir()
        request = run_dir / "simulation-request.json"
        request.write_text(
            json.dumps(
                {
                    "schema": "matrix.keymaker.simulation_request.v1",
                    "sampler": sampler,
                    "molecule_count": 2,
                    "molecules": [],
                    "boundary": {"kind": "none"},
                    "parameters": {**parameters, "seed": seed},
                    "search": {"coordinates": []},
                }
            ),
            encoding="utf-8",
        )
        with np.load(run_sentinel_bridge(request), allow_pickle=False) as archive:
            return (
                np.asarray(archive["active_variable_values"]).copy(),
                int(archive["random_seed"]),
            )

    first, first_seed = run("first", 71)
    repeated, repeated_seed = run("repeated", 71)
    different, different_seed = run("different", 72)

    np.testing.assert_allclose(first, repeated)
    assert not np.allclose(first, different)
    assert (first_seed, repeated_seed, different_seed) == (71, 71, 72)


def test_builtin_mifune_bridge_runs_native_analytic_workflow(tmp_path, monkeypatch):
    xyz = tmp_path / "water.xyz"
    write_xyz(
        xyz,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.simulation_request.v1",
                "sampler": "MOLECULAR_DYNAMICS",
                "molecule_count": 1,
                "molecules": [{"xyz_path": str(xyz), "count": 1}],
                "parameters": {
                    "steps": 4,
                    "sample_every": 1,
                    "timestep_femtosecond": 0.01,
                    "temperature_kelvin": 10.0,
                    "ensemble": "NVE",
                },
                "search": {"coordinates": []},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:analytic-engine", "source": "test"},
        ),
    )

    output = run_mifune_bridge(request)

    with np.load(output, allow_pickle=False) as archive:
        assert archive["sampler"].item() == "MOLECULAR_DYNAMICS"
        assert archive["coordinates_angstrom"].shape == (4, 3, 3)
        assert archive["active_variable_values"].shape == (4, 9)
        assert np.all(np.isfinite(archive["energy_hartree"]))
    assert (tmp_path / "mifune-checkpoint.json").is_file()


def test_solvated_md_freezes_solute_translation_and_rotation(tmp_path, monkeypatch):
    solute = tmp_path / "solute.xyz"
    solvent = tmp_path / "water.xyz"
    write_xyz(
        solute,
        ("C", "O", "H"),
        [[-1.4, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 0.8, 0.2]],
    )
    write_xyz(
        solvent,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]],
    )
    molecules = [
        {"xyz_path": str(solute), "count": 1, "role": "solute"},
        {"xyz_path": str(solvent), "count": 2, "role": "solvent"},
    ]
    boundary = resolve_boundary_contract(
        {
            "kind": "ellipsoid",
            "solvent_shell_count": 1,
            "end_clearance_angstrom": 1.0,
            "packing_seed": 91,
        },
        molecules,
        "MOLECULAR_DYNAMICS",
    )
    assert boundary["packing"]["solute_body_indices"] == [0]
    assert boundary["packing"]["solute_pose_policy"] == (
        "FIXED_INITIAL_CENTER_AND_PRINCIPAL_AXES"
    )
    assert boundary["auto_dimensions"] is False
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.simulation_request.v1",
                "sampler": "MOLECULAR_DYNAMICS",
                "molecule_count": 3,
                "molecules": molecules,
                "boundary": boundary,
                "parameters": {
                    "steps": 3,
                    "sample_every": 1,
                    "checkpoint_every_steps": 1,
                    "timestep_femtosecond": 0.001,
                    "temperature_kelvin": 20.0,
                    "ensemble": "NVE",
                },
                "search": {"coordinates": [], "intramolecular_geometry": "fixed"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:analytic-engine", "source": "test"},
        ),
    )

    output = run_mifune_bridge(request)
    solute_reference = np.asarray(
        boundary["packing"]["instances"][0]["coordinates_angstrom"], dtype=float
    )
    with np.load(output, allow_pickle=False) as archive:
        frames = np.asarray(archive["coordinates_angstrom"], dtype=float)
    np.testing.assert_allclose(
        frames[:, : len(solute_reference), :],
        np.broadcast_to(solute_reference, frames[:, : len(solute_reference), :].shape),
        atol=1.0e-13,
        rtol=0.0,
    )


def test_solution_md_cannot_bypass_mandatory_ellipsoid_protocol(tmp_path):
    solute = tmp_path / "solute.xyz"
    solvent = tmp_path / "water.xyz"
    write_xyz(solute, ("C", "H"), [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
    write_xyz(
        solvent,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]],
    )
    molecules = [
        {"xyz_path": str(solute), "count": 1, "role": "solute"},
        {"xyz_path": str(solvent), "count": 2, "role": "solvent"},
    ]
    with pytest.raises(ValueError, match="mandatory ARCHITECT solvated-ellipsoid"):
        resolve_boundary_contract(
            {"kind": "sphere"}, molecules, "MOLECULAR_DYNAMICS"
        )

    forged = resolve_boundary_contract(
        {"kind": "ellipsoid"},
        [{"xyz_path": str(solvent), "count": 2, "role": "solvent"}],
        "MOLECULAR_DYNAMICS",
    )
    request = {
        "sampler": "MOLECULAR_DYNAMICS",
        "molecules": molecules,
        "boundary": forged,
    }
    with pytest.raises(ValueError, match="immutable ARCHITECT"):
        simulation_owner_bridge._resolved_boundary(request)


def test_pure_solvent_md_is_exempt_from_fixed_solute_protocol(tmp_path):
    solvent = tmp_path / "water.xyz"
    write_xyz(
        solvent,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]],
    )
    boundary = resolve_boundary_contract(
        {"kind": "sphere"},
        [{"xyz_path": str(solvent), "count": 2, "role": "solvent"}],
        "MOLECULAR_DYNAMICS",
    )
    assert boundary["kind"] == "sphere"
    assert boundary["packing"]["schema"] == "matrix.keymaker.vdw_envelope_packing.v1"


def test_keymaker_mifune_npt_is_variable_cell_and_restart_complete(tmp_path, monkeypatch):
    xyz = tmp_path / "water.xyz"
    write_xyz(
        xyz,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    molecules = [{"xyz_path": str(xyz), "count": 2}]
    boundary = resolve_boundary_contract(
        {"kind": "ellipsoid", "padding_angstrom": 4.0},
        molecules,
        "MOLECULAR_DYNAMICS",
    )
    payload = {
        "schema": "matrix.keymaker.simulation_request.v1",
        "sampler": "MOLECULAR_DYNAMICS",
        "molecule_count": 2,
        "molecules": molecules,
        "boundary": boundary,
        "parameters": {
            "steps": 2,
            "sample_every": 1,
            "checkpoint_every_steps": 1,
            "timestep_femtosecond": 0.001,
            "temperature_kelvin": 10.0,
            "friction_per_femtosecond": 0.01,
            "ensemble": "NPT",
            "pressure_atm": 1.0,
            "surface_tension_millinewton_per_meter": 0.0,
            "cell_move_every_steps": 1,
            "cell_equilibration_steps": 0,
            "maximum_log_volume_step": 0.0001,
            "maximum_log_shape_step": 0.0001,
            "shape_move_probability": 0.5,
            "target_volume_acceptance": 0.44,
            "target_shape_acceptance": 0.35,
            "seed": 29,
        },
        "search": {"coordinates": [], "intramolecular_geometry": "fixed"},
    }
    request = tmp_path / "simulation-request.json"
    request.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:npt-engine", "source": "test"},
        ),
    )

    first_output = run_mifune_bridge(request)
    with np.load(first_output, allow_pickle=False) as archive:
        assert archive["ensemble"].item() == "NPT"
        assert archive["dynamics_mode"].item() == "rigid-variable-cell-npt"
        assert archive["coordinates_angstrom"].shape == (2, 6, 3)
        assert archive["axes_samples_angstrom"].shape == (2, 3)
        assert archive["cell_moves_attempted"].item() == 2
        first_frames = np.asarray(archive["coordinates_angstrom"]).copy()
        np.testing.assert_array_equal(archive["sample_steps"], [1, 2])
    checkpoint = json.loads((tmp_path / "mifune-checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["schema"] == "matrix.keymaker.mifune_npt_checkpoint.v1"
    assert checkpoint["cell"]["rotation"] == boundary["rotation"]

    payload["parameters"].update({"steps": 4, "resume": True})
    request.write_text(json.dumps(payload), encoding="utf-8")
    resumed_output = run_mifune_bridge(request)
    with np.load(resumed_output, allow_pickle=False) as archive:
        assert archive["coordinates_angstrom"].shape == (4, 6, 3)
        np.testing.assert_allclose(archive["coordinates_angstrom"][:2], first_frames)
        np.testing.assert_array_equal(archive["sample_steps"], [1, 2, 3, 4])
        assert archive["cell_moves_attempted"].item() == 4


def test_keymaker_mifune_npt_rejects_flexible_or_unconfined_requests(tmp_path, monkeypatch):
    xyz = tmp_path / "water.xyz"
    write_xyz(
        xyz,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    request = tmp_path / "simulation-request.json"
    payload = {
        "schema": "matrix.keymaker.simulation_request.v1",
        "sampler": "MOLECULAR_DYNAMICS",
        "molecule_count": 1,
        "molecules": [{"xyz_path": str(xyz), "count": 1}],
        "boundary": {"kind": "none"},
        "parameters": {"ensemble": "NPT", "steps": 1},
        "search": {"coordinates": [], "intramolecular_geometry": "variable"},
    }
    request.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:npt-engine", "source": "test"},
        ),
    )

    with pytest.raises(ValueError, match="fixed intramolecular"):
        run_mifune_bridge(request)
    payload["search"]["intramolecular_geometry"] = "fixed"
    request.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="explicit sphere or ellipsoid"):
        run_mifune_bridge(request)


def test_mifune_fixed_multimolecule_md_uses_restart_safe_rigid_boundary(
    tmp_path, monkeypatch, capsys
):
    xyz = tmp_path / "water.xyz"
    write_xyz(
        xyz,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    molecules = [{"xyz_path": str(xyz), "count": 2}]
    boundary = resolve_boundary_contract(
        {"kind": "sphere", "padding_angstrom": 4.0},
        molecules,
        "MOLECULAR_DYNAMICS",
    )
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.simulation_request.v1",
                "sampler": "MOLECULAR_DYNAMICS",
                "molecule_count": 2,
                "molecules": molecules,
                "boundary": boundary,
                "parameters": {
                    "steps": 5,
                    "sample_every": 1,
                    "checkpoint_every_steps": 2,
                    "timestep_femtosecond": 0.001,
                    "temperature_kelvin": 10.0,
                    "ensemble": "NVE",
                },
                "search": {
                    "coordinates": [],
                    "intramolecular_geometry": "fixed",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:analytic-engine", "source": "test"},
        ),
    )
    checkpoint_steps = []
    original_write_json = simulation_owner_bridge._write_json

    def recording_write_json(path, record):
        if Path(path).name == "mifune-checkpoint.json":
            checkpoint_steps.append(int(record["completed_steps"]))
        original_write_json(path, record)

    monkeypatch.setattr(
        simulation_owner_bridge,
        "_write_json",
        recording_write_json,
    )

    output = run_mifune_bridge(request)

    with np.load(output, allow_pickle=False) as archive:
        assert archive["dynamics_mode"].item() == "rigid-fixed-intramolecular"
        assert archive["coordinates_angstrom"].shape == (5, 6, 3)
        assert (
            archive["boundary_signature"].item()
            == (boundary["checkpoint_policy"]["boundary_signature"])
        )
    checkpoint = json.loads((tmp_path / "mifune-checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["schema"] == "matrix.keymaker.mifune_checkpoint.v2"
    assert checkpoint["mode"] == "rigid-fixed-intramolecular"
    assert checkpoint["completed_steps"] == 5
    assert checkpoint["random_seed"] == 61453
    assert checkpoint_steps == [2, 4, 5]
    assert not (tmp_path / "mifune-checkpoint.json.tmp").exists()
    progress = [
        json.loads(line.removeprefix("MATRIX_PROGRESS "))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("MATRIX_PROGRESS ")
    ]
    assert [item["current"] for item in progress] == [2, 4, 5]
    assert all("eta_seconds" in item for item in progress)
    assert all("temperature_kelvin" in item for item in progress)
    assert all("wall_collisions_since_update" in item for item in progress)


def test_initial_molecular_packing_uses_nonoverlapping_vdw_envelopes(tmp_path):
    xyz = tmp_path / "long.xyz"
    write_xyz(
        xyz,
        ("C", "C"),
        [[-6.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
    )
    molecules = [{"xyz_path": str(xyz), "count": 2}]

    first = assembled_body_geometries(molecules)
    second = assembled_body_geometries(molecules)

    np.testing.assert_allclose(first, second)
    centers = [np.mean(body, axis=0) for body in first]
    assert np.linalg.norm(centers[1] - centers[0]) > 15.0
    assert np.min(np.linalg.norm(first[0][:, None, :] - first[1][None, :, :], axis=2)) > 3.8


def test_mifune_bridge_forwards_langevin_seed_reproducibly(tmp_path, monkeypatch):
    xyz = tmp_path / "water.xyz"
    write_xyz(
        xyz,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:seed-engine", "source": "test"},
        ),
    )

    def run(label, seed):
        run_dir = tmp_path / label
        run_dir.mkdir()
        request = run_dir / "simulation-request.json"
        request.write_text(
            json.dumps(
                {
                    "schema": "matrix.keymaker.simulation_request.v1",
                    "sampler": "MOLECULAR_DYNAMICS",
                    "molecule_count": 2,
                    "molecules": [{"xyz_path": str(xyz), "count": 2}],
                    "boundary": {"kind": "none"},
                    "parameters": {
                        "steps": 2,
                        "sample_every": 1,
                        "checkpoint_every_steps": 1,
                        "timestep_femtosecond": 0.001,
                        "temperature_kelvin": 50.0,
                        "friction_per_femtosecond": 0.1,
                        "ensemble": "NVT",
                        "seed": seed,
                    },
                    "search": {
                        "coordinates": [],
                        "intramolecular_geometry": "fixed",
                    },
                }
            ),
            encoding="utf-8",
        )
        with np.load(run_mifune_bridge(request), allow_pickle=False) as archive:
            return np.asarray(archive["coordinates_angstrom"]).copy()

    first = run("first-md", 81)
    repeated = run("repeated-md", 81)
    different = run("different-md", 82)

    np.testing.assert_allclose(first, repeated)
    assert not np.allclose(first, different)


def test_rigid_mifune_resume_appends_existing_samples(tmp_path, monkeypatch):
    xyz = tmp_path / "water.xyz"
    write_xyz(
        xyz,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    payload = {
        "schema": "matrix.keymaker.simulation_request.v1",
        "sampler": "MOLECULAR_DYNAMICS",
        "molecule_count": 2,
        "molecules": [{"xyz_path": str(xyz), "count": 2}],
        "boundary": {"kind": "none"},
        "parameters": {
            "steps": 2,
            "sample_every": 1,
            "checkpoint_every_steps": 1,
            "timestep_femtosecond": 0.001,
            "temperature_kelvin": 10.0,
            "ensemble": "NVE",
            "seed": 13,
        },
        "search": {"coordinates": [], "intramolecular_geometry": "fixed"},
    }
    request = tmp_path / "simulation-request.json"
    request.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:resume-engine", "source": "test"},
        ),
    )

    first_output = run_mifune_bridge(request)
    with np.load(first_output, allow_pickle=False) as archive:
        first_frames = np.asarray(archive["coordinates_angstrom"]).copy()
        np.testing.assert_array_equal(archive["sample_steps"], [1, 2])
    payload["parameters"].update({"steps": 4, "resume": True})
    request.write_text(json.dumps(payload), encoding="utf-8")
    resumed_output = run_mifune_bridge(request)

    with np.load(resumed_output, allow_pickle=False) as archive:
        assert archive["coordinates_angstrom"].shape[0] == 4
        np.testing.assert_allclose(
            archive["coordinates_angstrom"][:2],
            first_frames,
        )
        np.testing.assert_array_equal(archive["sample_steps"], [1, 2, 3, 4])


def test_flexible_mifune_resume_appends_existing_samples(tmp_path, monkeypatch):
    xyz = tmp_path / "water.xyz"
    write_xyz(
        xyz,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    payload = {
        "schema": "matrix.keymaker.simulation_request.v1",
        "sampler": "MOLECULAR_DYNAMICS",
        "molecule_count": 1,
        "molecules": [{"xyz_path": str(xyz), "count": 1}],
        "boundary": {"kind": "none"},
        "parameters": {
            "steps": 2,
            "sample_every": 1,
            "timestep_femtosecond": 0.001,
            "temperature_kelvin": 10.0,
            "ensemble": "NVE",
            "seed": 19,
        },
        "search": {"coordinates": [], "intramolecular_geometry": "variable"},
    }
    request = tmp_path / "simulation-request.json"
    request.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:flexible-resume-engine", "source": "test"},
        ),
    )

    first_output = run_mifune_bridge(request)
    with np.load(first_output, allow_pickle=False) as archive:
        first_frames = np.asarray(archive["coordinates_angstrom"]).copy()
    payload["parameters"].update({"steps": 4, "resume": True})
    request.write_text(json.dumps(payload), encoding="utf-8")
    resumed_output = run_mifune_bridge(request)

    with np.load(resumed_output, allow_pickle=False) as archive:
        assert archive["coordinates_angstrom"].shape[0] == 4
        np.testing.assert_allclose(
            archive["coordinates_angstrom"][:2],
            first_frames,
        )
        np.testing.assert_array_equal(archive["sample_steps"], [1, 2, 3, 4])


def test_keymaker_mifune_persists_native_gfn2_bond_break_across_restart(tmp_path, monkeypatch):
    from matrix_chem import BOHR_TO_ANGSTROM
    from matrix_gfn2 import GFN2Calculator

    class NativeH2:
        def __init__(self):
            self.calculator = GFN2Calculator(("H", "H"))

        def energy_gradient(self, coordinates_bohr):
            result = self.calculator.evaluate_independent(
                np.asarray(coordinates_bohr) * BOHR_TO_ANGSTROM,
                compute_cm5=False,
                compute_bond_orders=False,
            )
            return AnalyticEvaluation(
                float(result.energy_hartree), np.asarray(result.gradient_hartree_per_bohr),
            )

        def bond_order_matrix(self, coordinates_bohr):
            result = self.calculator.evaluate_independent(
                np.asarray(coordinates_bohr) * BOHR_TO_ANGSTROM,
                compute_cm5=False,
                compute_bond_orders=True,
            )
            return np.asarray(result.bond_orders)

    xyz = write_xyz(
        tmp_path / "h2.xyz", ("H", "H"), [[-0.15, 0.0, 0.0], [0.15, 0.0, 0.0]],
    )
    request = {
        "schema": "matrix.keymaker.simulation_request.v1",
        "sampler": "MOLECULAR_DYNAMICS",
        "molecule_count": 1,
        "molecules": [{"xyz_path": str(xyz), "count": 1}],
        "boundary": {"kind": "none"},
        "parameters": {
            "steps": 500, "sample_every": 5, "checkpoint_every_steps": 100,
            "timestep_femtosecond": 0.01, "temperature_kelvin": 1.0,
            "ensemble": "NVE", "seed": 79,
        },
        "search": {"coordinates": [], "intramolecular_geometry": "variable"},
        "analysis": {"connectivity_events": {"enabled": True}},
    }
    path = tmp_path / "simulation-request.json"
    path.write_text(json.dumps(request), encoding="utf-8")
    monkeypatch.setattr(
        simulation_owner_bridge, "_load_engine",
        lambda _owner: (NativeH2(), {"factory": "test:resident-gfn2", "source": "test"}),
    )
    run_mifune_bridge(path)
    with np.load(tmp_path / "mifune-trajectory.npz", allow_pickle=False) as archive:
        assert len(archive["events_json"]) == 0
        assert archive["sample_steps"][-1] == 500
    saved = json.loads((tmp_path / "mifune-checkpoint.json").read_text())
    assert saved["connectivity_events"]["connectivity"] == [[0, 1]]

    request["parameters"].update({"steps": 600, "resume": True})
    path.write_text(json.dumps(request), encoding="utf-8")
    output = run_mifune_bridge(path)
    events = json.loads((tmp_path / "mifune-events.json").read_text())
    assert events["schema"] == "matrix.mifune.connectivity_events.v1"
    assert events["events"] == [{
        "broken": [[0, 1]], "formed": [], "signature": "broken:0-1;formed:",
        "step": 579, "event_frame_index": 0,
    }]
    with np.load(tmp_path / "mifune-trajectory.npz", allow_pickle=False) as archive:
        assert len(archive["frames_bohr"]) == 120
        assert archive["sample_steps"][-1] == 600
        assert archive["event_frames_bohr"].shape == (1, 2, 3)
    with np.load(output, allow_pickle=False) as archive:
        assert int(archive["connectivity_event_count"]) == 1
        assert str(archive["connectivity_events_path"]) == str(tmp_path / "mifune-events.json")


def test_keymaker_composite_glycine_exposes_native_orders_without_false_events(tmp_path, monkeypatch):
    from matrix_chem import read_xyzin_geometry

    field_root = Path(__file__).resolve().parents[1] / "docs/reports/glycine_II_v4_computed_trinity_20261005"
    geometry = read_xyzin_geometry(field_root / "working.xyzin")
    xyz = write_xyz(tmp_path / "glycine.xyz", geometry.atoms, geometry.coordinates_angstrom)
    engine_config = tmp_path / "engine-config.json"
    engine_config.write_text(json.dumps({
        "schema": "matrix.keymaker.engine_configuration.v1",
        "engines": {"MIFUNE": {
            "factory": "matrix_mifune.link_composite:link_composite_factory",
            "settings": {
                "atoms": list(geometry.atoms),
                "force_field": str(field_root / "residual-fit.zaff-field.json"),
                "required_fit_protocol_id": "zaff-gfn2-residual-fit.v4",
            },
        }},
    }), encoding="utf-8")
    monkeypatch.delenv("MATRIX_KEYMAKER_MIFUNE_ENGINE", raising=False)
    monkeypatch.setenv("MATRIX_KEYMAKER_ENGINE_CONFIG", str(engine_config))
    request = tmp_path / "simulation-request.json"
    request.write_text(json.dumps({
        "schema": "matrix.keymaker.simulation_request.v1",
        "sampler": "MOLECULAR_DYNAMICS",
        "molecule_count": 1,
        "molecules": [{"xyz_path": str(xyz), "count": 1}],
        "boundary": {"kind": "none"},
        "parameters": {
            "steps": 10, "sample_every": 1, "checkpoint_every_steps": 5,
            "timestep_femtosecond": 0.1, "temperature_kelvin": 10.0,
            "ensemble": "NVE", "seed": 79,
        },
        "search": {"coordinates": [], "intramolecular_geometry": "variable"},
        "analysis": {"connectivity_events": {"enabled": True}},
    }), encoding="utf-8")
    output = run_mifune_bridge(request)
    assert json.loads((tmp_path / "mifune-events.json").read_text())["events"] == []
    with np.load(tmp_path / "mifune-trajectory.npz", allow_pickle=False) as archive:
        assert archive["event_frames_bohr"].shape == (0, len(geometry.atoms), 3)
    with np.load(output, allow_pickle=False) as archive:
        assert int(archive["connectivity_event_count"]) == 0


def test_ellipsoidal_boundary_uses_deterministic_principal_orientation(tmp_path):
    xyz = tmp_path / "rotated.xyz"
    base = np.asarray(
        [
            [-6.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    angle = np.pi / 4.0
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = base @ rotation.T
    write_xyz(xyz, ("C",) * len(rotated), rotated)
    molecules = [{"xyz_path": str(xyz), "count": 1}]

    first = resolve_boundary_contract(
        {"kind": "ellipsoid", "padding_angstrom": 1.0},
        molecules,
        "MONTE_CARLO",
    )
    second = resolve_boundary_contract(
        {"kind": "ellipsoid", "padding_angstrom": 1.0},
        molecules,
        "MONTE_CARLO",
    )

    np.testing.assert_allclose(first["rotation"], second["rotation"])
    np.testing.assert_allclose(
        np.asarray(first["rotation"]).T @ np.asarray(first["rotation"]),
        np.eye(3),
        atol=2.0e-12,
    )
    assert np.linalg.det(np.asarray(first["rotation"])) > 0.0
    assert first["semiaxes_angstrom"] == pytest.approx([7.0, 3.0, 2.0])
    assert (
        first["checkpoint_policy"]["boundary_signature"]
        == second["checkpoint_policy"]["boundary_signature"]
    )


def test_mifune_explicit_legacy_boundary_upgrade_preserves_pose_and_resets_clock(
    tmp_path, monkeypatch
):
    xyz = tmp_path / "water.xyz"
    write_xyz(
        xyz,
        ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    molecules = [{"xyz_path": str(xyz), "count": 2}]
    boundary = resolve_boundary_contract(
        {
            "kind": "sphere",
            "padding_angstrom": 4.0,
            "allow_reflecting_boundary_upgrade": True,
        },
        molecules,
        "MOLECULAR_DYNAMICS",
    )
    payload = {
        "schema": "matrix.keymaker.simulation_request.v1",
        "sampler": "MOLECULAR_DYNAMICS",
        "molecule_count": 2,
        "molecules": molecules,
        "boundary": boundary,
        "parameters": {
            "steps": 0,
            "sample_every": 1,
            "timestep_femtosecond": 0.001,
            "ensemble": "NVE",
            "resume": True,
        },
        "search": {"coordinates": [], "intramolecular_geometry": "fixed"},
    }
    request = tmp_path / "simulation-request.json"
    request.write_text(json.dumps(payload), encoding="utf-8")
    _elements, coordinates, masses = simulation_owner_bridge._assembled_initial_geometry(payload)
    shifted_pose = coordinates.copy()
    shifted_pose[:, 1] += 0.2
    (tmp_path / "mifune-checkpoint.json").write_text(
        json.dumps(
            {
                "schema": "matrix.mifune.workflow_checkpoint.v1",
                "state": {
                    "schema": "matrix.mifune.cartesian_state.v1",
                    "coordinates_bohr": (shifted_pose / 0.529177210903).tolist(),
                    "velocities_bohr_per_atomic_time": np.zeros_like(shifted_pose).tolist(),
                    "masses_electron": (masses * 1822.888486209).tolist(),
                    "mobile_atoms": np.ones(len(masses), dtype=bool).tolist(),
                    "energy_hartree": -10.0,
                    "gradient_hartree_per_bohr": np.ones_like(shifted_pose).tolist(),
                    "step": 500,
                    "time_atomic": 500.0,
                    "rng_state": None,
                    "rng_stream": 9,
                    "removed_degrees_of_freedom": 0,
                },
                "bias": None,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        simulation_owner_bridge,
        "_load_engine",
        lambda _owner: (
            _MifuneBridgeEngine(),
            {"factory": "validated:analytic-engine", "source": "test"},
        ),
    )

    output = run_mifune_bridge(request)

    with np.load(output, allow_pickle=False) as archive:
        np.testing.assert_allclose(
            archive["coordinates_angstrom"][0],
            shifted_pose,
            atol=2.0e-11,
        )
    checkpoint = json.loads((tmp_path / "mifune-checkpoint.json").read_text(encoding="utf-8"))
    assert checkpoint["completed_steps"] == 0
    assert checkpoint["state"]["step"] == 0
    assert checkpoint["state"]["energy_hartree"] is None


def test_chat_and_simulation_menu_share_the_same_persisted_session(tmp_path):
    state = KeymakerApplicationState(tmp_path)

    started = state.answer("fammi una simulazione GA")
    assert started["simulation"]["stage"] == "molecule_count"
    assert "Quante molecole" in started["reply"]["text"]

    from_menu = state.update_simulation({"action": "start", "sampler": "MONTE_CARLO"})
    assert from_menu["simulation"]["sampler"] == "MONTE_CARLO"
    persisted = json.loads(
        (tmp_path / "keymaker-simulations" / "current-session.json").read_text(encoding="utf-8")
    )
    assert persisted["sampler"] == "MONTE_CARLO"


def test_chat_routes_microsolvation_to_ga_instead_of_seraph(tmp_path):
    state = KeymakerApplicationState(tmp_path)

    started = state.answer("solvata questa molecola con tre acque")

    assert started["simulation"]["sampler"] == "GENETIC_ALGORITHM"
    assert started["simulation"]["stage"] == "molecule_count"
    assert started["seraph"]["stage"] == "idle"


def test_active_seraph_interview_keeps_ownership_of_followup_answers(tmp_path):
    state = KeymakerApplicationState(tmp_path)
    started = state.answer("SERAPH: studia una superficie solida")
    assert started["seraph"]["stage"] == "surface_solid"

    solid = tmp_path / "solid.xyz"
    solid.write_text("1\nsolid\nSi 0 0 0\n", encoding="utf-8")
    continued = state.answer(str(solid))

    assert continued["seraph"]["stage"] == "adsorbate"
    assert continued["simulation"]["stage"] == "idle"


def test_italian_conjunction_separates_water_and_methanol(tmp_path):
    state = KeymakerApplicationState(tmp_path)
    state.answer("fammi una simulazione GA")

    result = state.answer("2 molecole: 1 acqua e 1 metanolo")

    assert result["simulation"]["stage"] == "molecule_review"
    assert [(item["label"], item["count"]) for item in result["simulation"]["molecules"]] == [
        ("acqua", 1),
        ("metanolo", 1),
    ]
    water, methanol = result["simulation"]["molecules"]
    water_request = json.loads(Path(water["preparation_path"]).read_text(encoding="utf-8"))
    methanol_request = json.loads(Path(methanol["preparation_path"]).read_text(encoding="utf-8"))
    methanol_observables = json.loads(
        Path(methanol["observables_path"]).read_text(encoding="utf-8")
    )
    assert water_request["status"] == "pending"
    assert water_request["optimization"] == "not-required-resident-structure"
    assert water_request["population"]["required_observables"] == [
        "CM5_CHARGES",
        "MAYER_BOND_ORDERS",
    ]
    assert water_request["population"]["profile"] == POPULATION_PROFILE
    assert water_request["population"]["geometry_source"] == "RESIDENT_LIBRARY_GEOMETRY"
    assert water_request["population"]["method"] == "PBE0"
    assert water_request["population"]["basis"] == "def2-TZVP"
    assert methanol_request["status"] == "complete"
    assert methanol_request["optimization"] == "not-required-resident-structure"
    assert len(methanol_observables["cm5_charges_e"]) == 6
    assert Path(methanol["xyz_path"]).read_text(encoding="utf-8").splitlines()[0] == "6"
    assert water_request["execution"]["status"] == "waiting-for-adapter"


def test_automatic_preparation_validates_paired_cm5_mayer_products(tmp_path):
    xyz = tmp_path / "optimized.xyz"
    write_xyz(xyz, ("H", "H"), [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    observables = tmp_path / "cm5-mayer.json"
    observables.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.cm5_mayer.v1",
                "cm5_charges_e": [0.0, 0.0],
                "mayer_bond_orders": [[0, 1, 1.0]],
            }
        ),
        encoding="utf-8",
    )
    request = tmp_path / "preparation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.molecule_preparation.v1",
                "status": "complete",
                "optimized_geometry": str(xyz),
                "observables": str(observables),
                "fragmentation": {"decision": "whole-molecule"},
            }
        ),
        encoding="utf-8",
    )

    status = validate_preparation(request)

    assert status["validated"] is True
    assert status["cm5_count"] == 2
    persisted = json.loads(request.read_text(encoding="utf-8"))
    assert persisted["execution"]["status"] == "complete"


def test_current_keymaker_frontend_does_not_restore_multispecies_composition():
    javascript = (
        Path(__file__).parents[1] / "packages/matrix-gui/src/matrix_gui/web/app.js"
    ).read_text(encoding="utf-8")

    assert "simulationSpeciesPayload" not in javascript
    assert "parseSimulationMoleculeFile" not in javascript
    assert "data-problem=\"molecule\"" not in javascript
    assert "molecule_count: 1" in javascript


def test_structured_molecule_input_preserves_charge_and_multiplicity(tmp_path):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("MC")
    state = workflow.update(
        "molecules",
        {
            "molecule_count": 2,
            "molecules": [
                {
                    "label": "radicale",
                    "smiles": "[CH3]",
                    "count": 2,
                    "charge": -1,
                    "multiplicity": 2,
                }
            ],
        },
    )

    assert state["molecules"][0]["count"] == 2
    assert state["molecules"][0]["charge"] == -1
    assert state["molecules"][0]["multiplicity"] == 2


def test_multiple_molecules_use_fixed_intramolecular_search_and_flexible_runtime_policy(
    tmp_path,
):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("MD")
    workflow.update(
        "molecules",
        {
            "molecule_count": 3,
            "molecules": [
                {"label": "glicina", "count": 2},
                {"label": "uracile", "count": 1},
            ],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "none"})
    ready = workflow.update("parameters", {"accept_defaults": True})

    assert ready["search_mode"] == "rigid_intramolecular_minimum_search"
    assert ready["execution_mode"] == "background"
    assert ready["execution_reason"] == "calibrated-runtime-threshold"
    assert ready["cost_estimate"]["predicted_seconds"] > 0
    assert ready["cost_estimate"]["upper_seconds"] > ready["cost_estimate"]["predicted_seconds"]


def test_guided_parameters_are_editable_typed_and_cross_validated(tmp_path):
    with pytest.raises(ValueError, match="popolazione iniziale"):
        validate_parameters(
            "GENETIC_ALGORITHM",
            {
                "population_size": 32,
                "islands": 4,
                "maximum_evaluations": 100,
            },
            defaults={
                "population_size": 64,
                "generations": 100,
                "islands": 4,
                "maximum_evaluations": 6400,
            },
        )
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("MD")
    workflow.update(
        "molecules",
        {
            "molecule_count": 2,
            "molecules": [{"label": "acqua"}, {"label": "metanolo"}],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    parameters = workflow.update("boundary", {"kind": "none"})
    assert any(item["key"] == "timestep_femtosecond" for item in parameters["parameter_schema"])
    ensemble_field = next(
        item for item in parameters["parameter_schema"] if item["key"] == "ensemble"
    )
    assert ensemble_field["choices"] == ["NVE", "NVT", "NPT"]
    assert any(item["key"] == "pressure_atm" for item in parameters["parameter_schema"])
    event_field = next(
        item for item in parameters["parameter_schema"] if item["key"] == "connectivity_events"
    )
    assert event_field["choices"] == ["OFF", "ON"]
    with pytest.raises(ValueError, match="una sola molecola flessibile"):
        workflow.update("parameters", {"values": {"connectivity_events": "ON"}})

    ready = workflow.update(
        "parameters",
        {
            "values": {
                "steps": 500,
                "timestep_femtosecond": 0.25,
                "temperature_kelvin": 310.0,
                "ensemble": "NVT",
                "sample_every": 10,
                "friction_per_femtosecond": 0.02,
                "seed": 7,
            }
        },
    )

    assert ready["parameters"]["timestep_femtosecond"] == pytest.approx(0.25)
    assert ready["parameters"]["sample_every"] == 10
    assert ready["parameters"]["seed"] == 7


def test_single_molecule_exposes_torsion_and_puckering_checkboxes(tmp_path):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("GA")
    workflow.update(
        "molecules",
        {
            "molecule_count": 1,
            "molecules": [{"label": "cyclohexane", "smiles": "C1CCCCC1"}],
        },
    )
    molecule = workflow.state.molecules[0]
    preparation_path = Path(molecule.preparation_path)
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    preparation.update(
        {
            "status": "complete",
            "optimized_geometry": molecule.xyz_path,
        }
    )
    preparation_path.write_text(
        json.dumps(preparation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "sphere"})
    selection = workflow.update("parameters", {"accept_defaults": True})

    assert selection["stage"] == "coordinates"
    assert any(item["kind"] == "puckering" for item in selection["coordinates"])
    assert all("selected" in item for item in selection["coordinates"])
    assert all(
        item["status"] == "definitive ORACLE/SMITH/SONIC" for item in selection["coordinates"]
    )
    assert all(item["id"].startswith("SMITH:") for item in selection["coordinates"])
    assert len(selection["coordinate_structure"]["elements"]) == len(
        selection["coordinate_structure"]["coordinates_angstrom"]
    )
    assert all(min(item["atoms_one_based"]) >= 1 for item in selection["coordinates"])


def test_single_molecule_waits_for_l0_before_definitive_coordinates(tmp_path):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("GA")
    workflow.update(
        "molecules",
        {
            "molecule_count": 1,
            "molecules": [{"label": "cyclohexane", "smiles": "C1CCCCC1"}],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "none"})

    pending = workflow.update("parameters", {"accept_defaults": True})

    assert pending["stage"] == "preparation_pending"
    assert pending["coordinates"] == []
    with pytest.raises(ValueError, match="non è ancora completa"):
        workflow.update("refresh_preparation", {})


def test_compiled_request_freezes_levels_observables_medoid_chain_and_report(tmp_path):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("MC")
    workflow.update(
        "molecules",
        {
            "molecule_count": 2,
            "molecules": [
                {"label": "glicina"},
                {"label": "uracile"},
            ],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "ellipsoid", "padding_angstrom": 5.0})
    workflow.update("parameters", {"accept_defaults": True})
    prepared = workflow.update("launch", {})

    request_path = Path(prepared["request_path"])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    assert request["evaluation"] == {
        "level": "GFN-FF",
        "owner": "LINK",
        "backend": "xTB",
        "route": "--gfnff",
        "properties": ["energy"],
    }
    assert request["analysis"]["pareto_objectives"][1] == {
        "name": "hydrogen-bond-network",
        "source": "feature:continuous-hydrogen-bond-coordination",
        "sense": "maximize",
        "scale": 1.0,
    }
    assert request["analysis"]["pareto_objectives"][2] == {
        "name": "aromatic-hydrogen-bond-network",
        "source": "feature:continuous-aromatic-hydrogen-bond-coordination",
        "sense": "maximize",
        "scale": 1.0,
        "activation": "when-aromatic-rings-are-present",
    }
    assert request["preparation"]["fallback_level"]["method"] == L0_METHOD
    assert request["preparation"]["required_observables"] == [
        "CM5_CHARGES",
        "MAYER_BOND_ORDERS",
    ]
    assert request["preparation"]["population_policy"] == {
        "profile": POPULATION_PROFILE,
        "method": POPULATION_METHOD,
        "geometry_source": "L0_OPTIMIZED_GEOMETRY",
        "relationship_to_geometry_level": "separate-single-point-population-profile",
        "resident_data": "reuse-with-original-provenance-no-level-relabeling",
    }
    assert request["medoid_optimization"]["choices"]["L1"] == [
        L0_METHOD,
        "L0 harmonic minimum validation",
        L1_METHOD,
        "ORACLE PL1 posterior refinement",
        "L0 GVPT2 spectroscopy",
    ]
    protocol = request["medoid_optimization"]["perception_exploration_exploitation"]
    assert protocol["perception"]["owner"] == "ORACLE"
    assert protocol["exploration"]["gfnff_geometry_optimization_before_l0"] is False
    assert protocol["exploitation"]["sequence"][4]["acceptance"] == (
        "all harmonic frequencies strictly positive"
    )
    assert protocol["exploitation"]["sequence"][0]["selection_after"] == {
        "criterion": "relative L0 single-point energy",
        "energy_window_kcal_mol": "request-defined",
        "maximum_optimizations": "optional explicit resource ceiling; no default",
        "queue_cardinality": "energy-dependent",
    }
    assert request["boundary"]["model"] == "CPCM"
    assert request["boundary"]["schema"] == "matrix.epoc.boundary.v1"
    assert len(request["boundary"]["center_bohr"]) == 3
    assert len(request["boundary"]["semiaxes_bohr"]) == 3
    assert request["boundary"]["enforcement"] == "hard-constraint-dominance"
    assert request["boundary"]["mean_field_potential"] == {
        "factory": "matrix_epoc.ellipsoidal_repulsive_site_boundary",
        "profile": "strictly-repulsive-exponential-times-quintic-C2",
        "wall_height_kcal_per_mol": 25.0,
        "decay_per_angstrom": 3.0,
        "layer_depth_angstrom": 1.5,
    }

    assert len(request["boundary"]["checkpoint_policy"]["boundary_signature"]) == 64
    assert request["report"]["formats"] == ["latex", "pdf"]
    assert request["report"]["destination"].endswith("Desktop")
    assert request["report"]["destination_policy"] == "keymaker-execution-host-local-desktop"
    assert request["execution"]["target"]["schema"] == ("matrix.keymaker.execution_target.v2")
    assert request["execution"]["target"]["kind"] in {"local", "remote"}


def test_keymaker_sentinel_link_uses_resident_gfn2_without_xtb(tmp_path, monkeypatch):
    import matrix_gui.owner_engines.link_engine as link_engine

    molecule = write_xyz(
        tmp_path / "water.xyz", ("O", "H", "H"),
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0], [-0.24, 0.92, 0.0]],
    )
    request = {
        "molecules": [{"xyz_path": str(molecule), "count": 2}],
        "evaluation": {"level": "GFN2-xTB"},
        "search": {"coordinates": []},
    }
    boundary = resolve_boundary_contract(
        {"kind": "none"}, request["molecules"], "GENETIC_ALGORITHM",
    )
    monkeypatch.setattr(link_engine.shutil, "which", lambda _name: None)
    engine = KeymakerLinkEngine({})
    engine.configure_keymaker_simulation(request=request, boundary=boundary)

    assert engine.backend is not None
    assert engine.backend.name == "matrix_gfn2"
    result = engine.evaluate_batch(
        np.asarray([[3.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        request=request, active_variables=(),
    )
    assert len(result) == 1
    assert np.isfinite(result[0]["energy_hartree"])
    assert result[0]["engine"] != "LINK geometry prefilter"


def test_keymaker_link_rigid_pose_uses_absolute_ftrans_from_reference_fragment():
    engine = KeymakerLinkEngine({})
    engine._translation_coordinates = "cartesian"
    engine.reference = np.asarray(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [9.5, 0.0, 0.0],
            [10.5, 0.0, 0.0],
        ]
    )
    engine.body_slices = (slice(0, 2), slice(2, 4))
    engine.reference_center = np.mean(engine.reference[:2], axis=0)

    realized = engine._realize(np.asarray([2.0, -1.0, 0.5, 0.0, 0.0, 0.0]))

    np.testing.assert_allclose(np.mean(realized[2:], axis=0), [2.0, -1.0, 0.5])
    np.testing.assert_allclose(realized[:2], engine.reference[:2])


def test_keymaker_link_rigid_pose_maps_spherical_shell_without_moving_reference():
    engine = KeymakerLinkEngine({})
    engine.reference = np.asarray(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [9.5, 0.0, 0.0],
            [10.5, 0.0, 0.0],
        ]
    )
    engine.body_slices = (slice(0, 2), slice(2, 4))
    engine.reference_center = np.mean(engine.reference[:2], axis=0)

    realized = engine._realize(np.asarray([3.5, 0.0, np.pi / 2.0, 0.0, 0.0, 0.0]))

    np.testing.assert_allclose(np.mean(realized[2:], axis=0), [0.0, 3.5, 0.0], atol=1.0e-12)
    np.testing.assert_allclose(realized[:2], engine.reference[:2])


def test_keymaker_aromatic_hbond_uses_existing_sentinel_ring_centre_kernel():
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.column_stack((1.4 * np.cos(angles), 1.4 * np.sin(angles), np.zeros(6)))
    axial = np.vstack((ring, [0.0, 0.0, 4.3], [0.0, 0.0, 2.4]))
    displaced = axial.copy()
    displaced[7, 0] = 2.0

    kwargs = {
        "donor_hydrogens": ((6, 7),),
        "aromatic_rings": ((0, 1, 2, 3, 4, 5),),
        "body_slices": (slice(0, 6), slice(6, 8)),
    }
    axial_score = _aromatic_hydrogen_bond_coordination(axial, **kwargs)
    displaced_score = _aromatic_hydrogen_bond_coordination(displaced, **kwargs)

    assert axial_score > 0.5
    assert displaced_score < axial_score


def test_simulation_and_optimization_menu_share_l0_l1_presets():
    l0 = optimization_settings_for_level("L0")
    l1 = optimization_settings_for_level("L1")

    assert (l0.method, l0.basis, l0.route) == (
        "B3LYP",
        "6-31+G*",
        "EmpiricalDispersion=GD3BJ",
    )
    assert (l1.method, l1.basis, l1.route) == (
        "revDSDPBEP86D3",
        "3F12-",
        "#p revDSDPBEP86D3 Gen Pseudo=Read Opt output=pickett",
    )
    with pytest.raises(ValueError, match="L0 or L1"):
        optimization_settings_for_level("PL1")


def test_l1_translation_uses_verified_packaged_basis_and_exact_backend():
    validation = validate_optimization_level(
        "L1",
        available_backends={"gdv": True, "g16": False},
    )

    assert validation.available is True
    assert validation.backend == "gdv"
    assert validation.translation["method_keyword"] == "revDSDPBEP86D3"
    assert validation.translation["basis_mode"] == "Gen"
    assert validation.translation["dispersion_keyword"] == (
        "D3BJ embedded in GDV keyword revDSDPBEP86D3"
    )
    assert validation.basis_sha256 == (
        "82ae7c0786a63b0cc3dad44c54894ff3afc2afcedac6b1afa8177fe9345c499a"
    )
    assert Path(validation.basis_source).is_file()


def test_l1_preflight_refuses_silent_backend_substitution():
    validation = validate_optimization_level(
        "L1",
        available_backends={"gdv": False, "g16": False},
    )

    assert validation.available is False
    assert validation.backend == ""
    assert "no method/basis substitution" in validation.reason


def test_completed_archive_exposes_medoids_and_writes_desktop_style_report(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(simulation_workflow.shutil, "which", lambda _name: None)
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("GA")
    workflow.update(
        "molecules",
        {
            "molecule_count": 2,
            "molecules": [{"label": "glicina"}, {"label": "uracile"}],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "none"})
    workflow.update("parameters", {"accept_defaults": True})
    workflow.update("launch", {})
    archive = tmp_path / "ensemble.npz"
    np.savez_compressed(
        archive,
        sampler=np.asarray("GENETIC_ALGORITHM"),
        active_variable_values=np.asarray([[0.0, 0.0], [0.1, 0.1], [0.9, 0.9], [1.0, 1.0]]),
        bounds=np.asarray([[0.0, 1.0], [0.0, 1.0]]),
        energy_kcal_per_mol=np.asarray([-1.0, -0.9, -100.0, -0.5]),
        constraint_violation=np.asarray([0.0, 0.0, 0.3, 0.0]),
        elements=np.asarray(["H", "H"]),
        coordinates_angstrom=np.asarray(
            [
                [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]],
            ]
        ),
    )

    analyzed = workflow.update("analysis", {"path": str(archive)})
    assert analyzed["stage"] == "medoid_optimization"
    assert analyzed["structures_produced"] == 4
    assert analyzed["clusters"]
    assert all(item["sample_index"] != 2 for item in analyzed["clusters"])
    assert analyzed["convergence_diagnostics"]["metrics"]["constraint_rejected_sample_count"] == 1
    assert all("<svg" in item["depiction_svg"] for item in analyzed["clusters"])
    assert all(item["elements"] == ["H", "H"] for item in analyzed["clusters"])
    assert all(len(item["coordinates_angstrom"]) == 2 for item in analyzed["clusters"])
    completed = workflow.update(
        "medoid_optimization",
        {"level": "none", "report_destination": str(tmp_path / "reports")},
    )

    assert completed["stage"] == "complete"
    assert Path(completed["report_tex"]).is_file()
    assert Path(completed["report_pdf"]).read_bytes().startswith(b"%PDF")
    manifest = json.loads(Path(completed["report_manifest"]).read_text(encoding="utf-8"))
    assert manifest["schema"] == "matrix.keymaker.simulation_report.v2"
    assert manifest["methods"]["L0"] == L0_METHOD
    assert manifest["methods"]["L1"] == L1_METHOD
    assert manifest["source_artifacts"]
    assert all(len(item["sha256"]) == 64 for item in manifest["source_artifacts"])
    tex = Path(completed["report_tex"]).read_text(encoding="utf-8")
    assert r"\section{Executive summary}" in tex
    assert r"\section{Scientific protocol}" in tex
    assert r"\section{Provenance and integrity}" in tex
    assert r"\section{Interpretation note}" in tex
    assert any(item["role"].startswith("medoid-") for item in manifest["report_artifacts"])


def test_current_keymaker_routes_coordinate_views_to_matrix_viewers():
    javascript = (
        Path(__file__).parents[1] / "packages/matrix-gui/src/matrix_gui/web/app.js"
    ).read_text(encoding="utf-8")

    assert "createMoleculeViewer" not in javascript
    assert "open_sonic_viewer" in javascript
    assert "open_normal_modes" in javascript


def test_runtime_cost_model_learns_from_local_observations(tmp_path):
    initial = estimate_simulation_cost(
        tmp_path,
        sampler="GENETIC_ALGORITHM",
        atom_units=20,
        molecular_units=2,
        preparation_count=1,
        effort=5000,
    )
    for index, scale in enumerate((1.8, 2.0, 2.2)):
        record_cost_observation(
            tmp_path,
            request_path=tmp_path / f"request-{index}.json",
            sampler="GENETIC_ALGORITHM",
            work_units=initial.work_units,
            elapsed_seconds=initial.predicted_seconds * scale,
        )

    calibrated = estimate_simulation_cost(
        tmp_path,
        sampler="GENETIC_ALGORITHM",
        atom_units=20,
        molecular_units=2,
        preparation_count=1,
        effort=5000,
    )

    assert calibrated.model == "local-robust-median"
    assert calibrated.calibration_samples == 3
    assert calibrated.calibration_scale == pytest.approx(2.0)
    assert calibrated.predicted_seconds == pytest.approx(initial.predicted_seconds * 2.0)


def test_scheduler_prefers_reachable_idle_mac_studio_for_background_work():
    target = choose_execution_target(
        {"upper_seconds": 500.0},
        execution_mode="background",
        local_processors=8,
        local_memory_gb=16,
        local_max_concurrent_jobs=4,
        remotes=(MachineProbe(
            "Mac Studio",
            "mac-studio",
            True,
            processors=24,
            memory_gb=128,
            active_jobs=0,
            max_concurrent_jobs=8,
        ),),
    )

    assert target.kind == "remote"
    assert target.host == "mac-studio"
    assert target.dispatch == "keymaker-staged-ssh"
    assert target.report_location == "execution-host-local-desktop"


def test_remote_staging_rewrites_every_molecular_dependency(tmp_path):
    molecule_root = tmp_path / "molecule"
    molecule_root.mkdir()
    paths = {}
    for field, name in (
        ("xyz_path", "water.xyz"),
        ("svg_path", "water.svg"),
        ("preparation_path", "preparation.json"),
        ("observables_path", "observables.json"),
    ):
        path = molecule_root / name
        path.write_text("{}\n", encoding="utf-8")
        paths[field] = str(path)
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.keymaker.simulation_request.v1",
                "sampler": "MONTE_CARLO",
                "molecule_count": 1,
                "molecules": [{"label": "water", "count": 1, **paths}],
                "parameters": {"steps": 10},
            }
        ),
        encoding="utf-8",
    )

    staged = stage_remote_request(
        request,
        tmp_path / "stage",
        "/example/local-workspace/MATRIX/keymaker-jobs/job-1",
    )

    payload = json.loads(staged.read_text(encoding="utf-8"))
    molecule = payload["molecules"][0]
    assert payload["remote_staging"]["dependency_count"] == 4
    assert all(
        value.startswith("/example/local-workspace/MATRIX/keymaker-jobs/job-1/inputs/species-001/")
        for key, value in molecule.items()
        if key.endswith("_path")
    )


def test_persistent_queue_orders_cancels_retries_and_respects_capacity(tmp_path):
    queue = SimulationQueue(tmp_path / "simulation-queue.json")
    local_request = tmp_path / "local" / "request.json"
    remote_request = tmp_path / "remote" / "request.json"
    local_request.parent.mkdir()
    remote_request.parent.mkdir()
    local_request.write_text("{}\n", encoding="utf-8")
    remote_request.write_text("{}\n", encoding="utf-8")
    local = queue.enqueue(
        local_request,
        sampler="GENETIC_ALGORITHM",
        execution_target={"kind": "local", "name": "KEYMAKER host"},
        priority=20,
    )
    remote = queue.enqueue(
        remote_request,
        sampler="MOLECULAR_DYNAMICS",
        execution_target={"kind": "remote", "name": "Mac Studio"},
        priority=10,
    )

    assert queue.next_runnable()["id"] == remote["id"]
    queue.update(remote["id"], status="running")
    assert queue.next_runnable(remote_capacity=1)["id"] == local["id"]
    cancelled = queue.cancel(local["id"])
    assert cancelled["status"] == "cancelled"
    retried = queue.retry(local["id"])
    assert retried["status"] == "queued"
    assert retried["attempt"] == 2
    reloaded = SimulationQueue(tmp_path / "simulation-queue.json").entries()
    assert {item["id"] for item in reloaded} == {local["id"], remote["id"]}


def test_keymaker_end_to_end_scientific_validation_corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(simulation_workflow.shutil, "which", lambda _name: None)
    expected = Path(__file__).parent / "fixtures/golden_corpus/keymaker_simulation_validation.json"

    result = run_validation(tmp_path / "validation", expected)

    assert result["passed"] is True
    assert all(item["passed"] for item in result["checks"].values())
    assert all(len(item["sha256"]) == 64 for item in result["artifacts"])


def test_sampler_aware_convergence_diagnostics_detect_energy_drift(tmp_path):
    archive = tmp_path / "drifting-md.npz"
    energy = np.linspace(-10.0, -5.0, 200)
    np.savez_compressed(
        archive,
        sampler=np.asarray("MOLECULAR_DYNAMICS"),
        active_variable_values=np.column_stack((energy, energy * 0.5)),
        energy_kcal_per_mol=energy,
    )

    diagnostics = analyze_convergence(archive)

    assert diagnostics["schema"] == "matrix.keymaker.convergence_diagnostics.v1"
    assert diagnostics["verdict"] == "not-converged"
    assert abs(diagnostics["metrics"]["normalized_end_to_end_drift"]) > 0.5
    assert diagnostics["metrics"]["effective_sample_size"] < len(energy)
    assert any("deriva" in item for item in diagnostics["warnings"])


def test_self_contained_project_export_has_verified_deterministic_manifest(tmp_path):
    request = tmp_path / "simulation-request.json"
    ensemble = tmp_path / "ensemble.npz"
    request.write_text('{"schema":"matrix.keymaker.simulation_request.v1"}\n')
    np.savez_compressed(ensemble, sampler=np.asarray("MONTE_CARLO"))
    state = tmp_path / "current-session.json"
    state.write_text('{"schema":"matrix.keymaker.simulation_session.v1"}\n')

    exported = export_simulation_project(
        {
            "sampler": "MONTE_CARLO",
            "stage": "complete",
            "request_path": str(request),
            "analysis_path": str(ensemble),
            "molecules": [],
            "job": {},
        },
        session_state_path=state,
        destination=tmp_path / "exports",
    )
    verification = verify_simulation_export(exported)

    assert exported.name == "MATRIX-MONTE-CARLO.zip"
    assert verification["valid"] is True
    assert verification["artifact_count"] == 3


def test_repository_carries_real_browser_smoke_workflow():
    script = (Path(__file__).parents[1] / "tools/benchmarks/test_keymaker_browser.mjs").read_text(
        encoding="utf-8"
    )

    assert 'require("playwright")' in script
    assert 'name: "Conferma parametri"' in script
    assert 'name: "Avvia simulazione"' in script
    assert 'locator(".simulation-queue")' in script


def test_scheduler_falls_back_locally_when_mac_studio_is_down():
    target = choose_execution_target(
        {"upper_seconds": 500.0},
        execution_mode="background",
        local_processors=8,
        local_memory_gb=16,
        local_max_concurrent_jobs=4,
        remotes=(MachineProbe(
            "Mac Studio",
            "mac-studio",
            False,
            message="host unavailable",
        ),),
    )

    assert target.kind == "local"
    assert "unavailable" in target.reason


def test_common_executor_persists_progress_for_real_adapter_process(
    tmp_path,
    monkeypatch,
):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("GA")
    workflow.update(
        "molecules",
        {
            "molecule_count": 2,
            "molecules": [{"label": "acqua"}, {"label": "metanolo"}],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "none"})
    workflow.update("parameters", {"accept_defaults": True})
    workflow.update("launch", {})
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        "\n".join(
            (
                "import json",
                "import numpy as np",
                "print('MATRIX_PROGRESS ' + json.dumps({",
                "  'current': 4, 'total': 4, 'structures_produced': 4,",
                "  'accepted': 3, 'best_energy': -1.25, 'detail': 'generation 1'",
                "}), flush=True)",
                "np.savez_compressed(",
                "  'ensemble.npz', sampler=np.asarray('GENETIC_ALGORITHM'),",
                "  active_variable_values=np.asarray([[0.0],[0.1],[0.8],[0.9]]),",
                "  bounds=np.asarray([[0.0,1.0]]),",
                "  energy_kcal_per_mol=np.asarray([-1.25,-1.0,-0.2,-0.1]),",
                ")",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "MATRIX_KEYMAKER_SENTINEL_ADAPTER",
        f"{sys.executable} {adapter}",
    )
    result = _execute_authorized(workflow)

    assert result["stage"] == "medoid_optimization"
    assert result["job"]["status"] == "complete"
    assert result["job"]["structures_produced"] == 4
    assert result["job"]["accepted"] == 3
    assert result["job"]["best_energy"] == pytest.approx(-1.25)
    assert Path(result["job"]["output"]).is_file()


def test_background_job_notifies_without_blocking_keymaker(tmp_path, monkeypatch):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("MC")
    workflow.update(
        "molecules",
        {
            "molecule_count": 4,
            "molecules": [{"label": "acqua", "count": 4}],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "none"})
    workflow.update("parameters", {"accept_defaults": True})
    workflow.update("launch", {})
    adapter = tmp_path / "background_adapter.py"
    adapter.write_text(
        "\n".join(
            (
                "import json",
                "import numpy as np",
                "print('MATRIX_PROGRESS ' + json.dumps({",
                "  'current': 2, 'total': 2, 'structures_produced': 2,",
                "  'accepted': 1, 'best_energy': -0.5",
                "}), flush=True)",
                "np.savez_compressed(",
                "  'ensemble.npz', sampler=np.asarray('MONTE_CARLO'),",
                "  active_variable_values=np.asarray([[0.0],[0.5]]),",
                "  bounds=np.asarray([[0.0,1.0]]),",
                "  energy_kcal_per_mol=np.asarray([-0.5,-0.1]),",
                ")",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "MATRIX_KEYMAKER_SENTINEL_ADAPTER",
        f"{sys.executable} {adapter}",
    )
    launched = _execute_authorized(workflow)
    assert launched["stage"] == "running"
    assert launched["execution_mode"] == "background"
    for _attempt in range(250):
        completed = workflow.snapshot()
        if completed["stage"] == "medoid_optimization":
            break
        time.sleep(0.02)
    else:
        pytest.fail("background simulation did not complete")
    assert completed["job"]["notification_pending"] is True
    acknowledged = workflow.update("acknowledge", {})
    assert acknowledged["job"]["notification_pending"] is False


def test_running_job_is_recovered_when_keymaker_restarts(tmp_path, monkeypatch):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("MC")
    workflow.update(
        "molecules",
        {
            "molecule_count": 4,
            "molecules": [{"label": "metanolo", "count": 4}],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "none"})
    workflow.update("parameters", {"accept_defaults": True})
    workflow.update("launch", {})
    adapter = tmp_path / "recoverable_adapter.py"
    adapter.write_text(
        "\n".join(
            (
                "import time",
                "import numpy as np",
                "time.sleep(0.5)",
                "np.savez_compressed(",
                "  'ensemble.npz', sampler=np.asarray('MONTE_CARLO'),",
                "  active_variable_values=np.asarray([[0.0],[0.5]]),",
                "  bounds=np.asarray([[0.0,1.0]]),",
                "  energy_kcal_per_mol=np.asarray([-0.5,-0.1]),",
                ")",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "MATRIX_KEYMAKER_SENTINEL_ADAPTER",
        f"{sys.executable} {adapter}",
    )
    launched = _execute_authorized(workflow)
    assert launched["stage"] == "running"

    restarted = KeymakerSimulationWorkflow(tmp_path).snapshot()

    assert restarted["stage"] == "running"
    assert restarted["job"]["recovered_after_restart"] is True
    for _attempt in range(250):
        completed = KeymakerSimulationWorkflow(tmp_path).snapshot()
        if completed["stage"] == "medoid_optimization":
            break
        time.sleep(0.02)
    else:
        pytest.fail("recovered simulation did not finish")


def test_dead_persisted_job_becomes_retryable_interruption(tmp_path):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("MC")
    status = tmp_path / "keymaker-simulations" / "dead-job.json"
    status.write_text(
        json.dumps(
            {
                "schema": JOB_SCHEMA,
                "sampler": "MONTE_CARLO",
                "status": "running",
                "pid": max(os.getpid() + 1_000_000, 9_999_999),
                "output": "",
                "updated_at_utc": "2026-07-28T00:00:00+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    workflow.state.stage = "running"
    workflow.state.job = {"status_path": str(status), "status": "running"}
    workflow._write()

    restarted = KeymakerSimulationWorkflow(tmp_path).snapshot()

    assert restarted["stage"] == "interrupted"
    assert restarted["job"]["status"] == "interrupted"
    assert restarted["job"]["recovered_after_restart"] is True


@pytest.mark.parametrize(
    ("sampler", "owner", "variable"),
    (
        ("GENETIC_ALGORITHM", "SENTINEL", "MATRIX_KEYMAKER_SENTINEL_ADAPTER"),
        ("MONTE_CARLO", "SENTINEL", "MATRIX_KEYMAKER_SENTINEL_ADAPTER"),
        ("MOLECULAR_DYNAMICS", "MIFUNE", "MATRIX_KEYMAKER_MIFUNE_ADAPTER"),
    ),
)
def test_simulation_backend_is_selected_automatically(
    sampler,
    owner,
    variable,
):
    selected = select_simulation_adapter(
        sampler,
        environment={variable: f"{sys.executable} real-adapter.py"},
    )

    assert selected.owner == owner
    assert selected.available is True
    assert selected.command == (sys.executable, "real-adapter.py")


def test_builtin_bridge_blocks_when_real_link_zaff_engine_is_missing(
    tmp_path,
    monkeypatch,
):
    selected = select_simulation_adapter(
        "GENETIC_ALGORITHM",
        config_path=tmp_path / "absent.json",
        environment={},
    )
    monkeypatch.delenv("MATRIX_KEYMAKER_SENTINEL_ENGINE", raising=False)
    monkeypatch.setenv(
        "MATRIX_KEYMAKER_ENGINE_CONFIG",
        str(tmp_path / "absent-engines.json"),
    )

    assert selected.owner == "SENTINEL"
    assert selected.available is True
    assert "synthetic" not in selected.message.lower()
    with pytest.raises(RuntimeError, match="no LINK/ZAFF engine"):
        simulation_owner_bridge._load_engine("SENTINEL")


def test_l1_medoid_chain_accepts_verified_results_before_final_report(
    tmp_path,
    monkeypatch,
):
    workflow = KeymakerSimulationWorkflow(tmp_path)
    workflow.reset("MC")
    workflow.update(
        "molecules",
        {
            "molecule_count": 2,
            "molecules": [{"label": "acqua"}, {"label": "metanolo"}],
        },
    )
    workflow.update("confirm_molecules", {"confirmed": True})
    workflow.update("boundary", {"kind": "none"})
    workflow.update("parameters", {"accept_defaults": True})
    workflow.update("launch", {})
    archive = tmp_path / "ensemble.npz"
    np.savez_compressed(
        archive,
        sampler=np.asarray("MONTE_CARLO"),
        active_variable_values=np.asarray([[0.0], [0.2], [0.8], [1.0]]),
        bounds=np.asarray([[0.0, 1.0]]),
        energy_kcal_per_mol=np.asarray([-1.0, -0.8, -0.4, -0.2]),
    )
    workflow.update("analysis", {"path": str(archive)})
    prepared = workflow.update("medoid_optimization", {"level": "L1"})
    chain = json.loads(Path(prepared["optimization_request_path"]).read_text(encoding="utf-8"))
    assert [item["stage"] for item in chain["sequence"]] == [
        "L0_SINGLE_POINT",
        "L0_OPTIMIZATION",
        "L0_STRUCTURAL_REDUCTION",
        "L1_ENERGY_WINDOW",
        "L0_HARMONIC",
        "L1_OPTIMIZATION",
        "PL1",
        "L0_GVPT2",
    ]
    assert chain["sequence"][3]["relative_energy_kcal_mol"] == 5.0
    assert chain["sequence"][5]["initial_hessian"] == "L0 harmonic checkpoint"
    assert chain["sequence"][7]["execution_priority"] == ("after L1 optimization and PL1")
    assert chain["post_stage_analysis"]["owner"] == "CYPHER"
    assert chain["post_stage_analysis"]["apply_after"] == ["L0", "L1", "PL1"]
    assert "continuous" in chain["post_stage_analysis"]["hydrogen_bond_descriptor"]
    assert chain["backend_validation"]["available"] is True
    assert chain["backend_validation"]["basis_sha256"] == (
        "82ae7c0786a63b0cc3dad44c54894ff3afc2afcedac6b1afa8177fe9345c499a"
    )
    result_path = tmp_path / "medoid-results.json"
    result_path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "cluster": item["cluster"],
                        "population": item["population"],
                        "sample_index": item["sample_index"],
                        "energy": item["energy"] - 0.05,
                        "level": "PL1",
                    }
                    for item in prepared["clusters"]
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(simulation_workflow.shutil, "which", lambda _name: None)
    complete = workflow.update(
        "finalize_file",
        {
            "path": str(result_path),
            "report_destination": str(tmp_path / "reports"),
        },
    )
    assert complete["stage"] == "complete"
    assert Path(complete["report_tex"]).is_file()
    assert Path(complete["report_pdf"]).read_bytes().startswith(b"%PDF")
