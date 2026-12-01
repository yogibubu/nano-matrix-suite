from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

_RUNNER_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "zaff_cpcm"
    / "run_tip3p_fb_mc.py"
)
_SPEC = importlib.util.spec_from_file_location("matrix_test_tip3p_fb_mc", _RUNNER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _RUNNER
_SPEC.loader.exec_module(_RUNNER)

Tip3pFbEllipsoidEnergy = _RUNNER.Tip3pFbEllipsoidEnergy
_initial_pose_vector = _RUNNER._initial_pose_vector
_initial_dipole_audit = _RUNNER._initial_dipole_audit
_load_initial_rigid_frame = _RUNNER._load_initial_rigid_frame
_poses_from_rigid_frame = _RUNNER._poses_from_rigid_frame
_water_geometry = _RUNNER._water_geometry
_water_hydrogen_bond_neighbors = _RUNNER._water_hydrogen_bond_neighbors
_read_xyz = _RUNNER._read_xyz
_filesystem_replica_label_exchange = (
    _RUNNER._filesystem_replica_label_exchange
)
_load_checkpoint = _RUNNER._load_checkpoint

from matrix_mifune import Tip3pFbMifuneEvaluator
from matrix_zaff.tip3p_fb import tip3p_fb_parameters


def test_fcc_initial_orientations_are_haar_unbiased():
    axes = np.asarray((21.0, 20.0, 19.0))
    poses, _centers = _initial_pose_vector(1100, axes, 926001)
    reference = (
        tip3p_fb_parameters().reference_geometry_bohr()
        / _RUNNER.ANGSTROM_TO_BOHR
    )
    frame = np.asarray(
        [
            _water_geometry(pose[:3], pose[3:], reference)
            for pose in poses.reshape(-1, 6)
        ]
    )
    audit = _initial_dipole_audit(frame)
    assert audit["random_walk_ratio"] < 4.0
    assert audit["magnitude_debye"] < 300.0


def test_md_archive_initialization_recovers_rigid_poses(tmp_path):
    axes = np.asarray((12.0, 11.0, 10.0))
    poses, _centers = _initial_pose_vector(12, axes, 7103)
    reference = (
        tip3p_fb_parameters().reference_geometry_bohr()
        / _RUNNER.ANGSTROM_TO_BOHR
    )
    frame = np.asarray(
        [
            _water_geometry(pose[:3], pose[3:], reference)
            for pose in poses.reshape(-1, 6)
        ]
    )
    archive = tmp_path / "md.npz"
    np.savez(
        archive,
        frames_angstrom=np.asarray((frame, frame)),
        axes_angstrom=axes,
        water_count=len(frame),
        sample_steps=np.asarray((50, 100)),
    )

    recovered, selected, sample_step = _load_initial_rigid_frame(
        archive,
        -1,
        expected_waters=len(frame),
        expected_axes_angstrom=axes,
    )
    rebuilt = np.asarray(
        [
            _water_geometry(pose[:3], pose[3:], reference)
            for pose in recovered.reshape(-1, 6)
        ]
    )
    np.testing.assert_allclose(rebuilt, frame, atol=1.0e-12, rtol=0.0)
    assert selected == 1
    assert sample_step == 100

    quantized_archive = tmp_path / "md-float32.npz"
    np.savez(
        quantized_archive,
        frames_angstrom=frame.astype(np.float32)[None, ...],
        axes_angstrom=axes,
        water_count=len(frame),
    )
    quantized, selected, sample_step = _load_initial_rigid_frame(
        quantized_archive,
        0,
        expected_waters=len(frame),
        expected_axes_angstrom=axes,
    )
    quantized_rebuilt = np.asarray(
        [
            _water_geometry(pose[:3], pose[3:], reference)
            for pose in quantized.reshape(-1, 6)
        ]
    )
    np.testing.assert_allclose(
        quantized_rebuilt,
        frame.astype(np.float32),
        atol=5.0e-6,
        rtol=0.0,
    )
    assert selected == 0
    assert sample_step is None

    distorted = frame.copy()
    distorted[0, 1, 0] += 1.0e-3
    with pytest.raises(ValueError, match="non-rigid"):
        _poses_from_rigid_frame(distorted, axes)


def test_large_mifune_water_fails_closed_without_fmm(monkeypatch):
    import matrix_zaff.nonbonded as nonbonded

    monkeypatch.setattr(nonbonded, "_fmm_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires the FMM backend"):
        Tip3pFbMifuneEvaluator(
            86,
            np.asarray((21.0, 20.0, 19.0)),
            maximum_degree=0,
            fmm_minimum_sites=256,
        )
    diagnostic = Tip3pFbMifuneEvaluator(
        86,
        np.asarray((21.0, 20.0, 19.0)),
        maximum_degree=0,
        fmm_minimum_sites=256,
        require_fmm_for_large_systems=False,
    )
    assert diagnostic.electrostatics.selected_backend == "direct"


def test_tip3p_fb_mifune_matches_mc_energy_and_rigid_pose_gradient():
    angstrom_to_bohr = _RUNNER.ANGSTROM_TO_BOHR
    hartree_to_kcal = _RUNNER.HARTREE_TO_KCAL_PER_MOL
    reference_angstrom = (
        tip3p_fb_parameters().reference_geometry_bohr() / angstrom_to_bohr
    )
    poses = np.asarray(
        ((-2.0, 0.0, 0.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    )
    waters_angstrom = np.asarray(
        [reference_angstrom + pose[:3] for pose in poses]
    )
    axes = np.asarray((12.0, 11.0, 10.0))
    mc = Tip3pFbEllipsoidEnergy(
        poses,
        axes,
        3,
        water_fmm_minimum_molecules=256,
        water_fmm_audit_samples=4,
        end_to_end_audit_samples=4,
    )
    md = Tip3pFbMifuneEvaluator(
        2,
        axes,
        maximum_degree=3,
        fmm_minimum_sites=256,
    )
    result = md.energy_gradient(
        waters_angstrom.reshape(-1, 3) * angstrom_to_bohr
    )
    assert result.energy_hartree * hartree_to_kcal == pytest.approx(
        mc.energy,
        abs=2.0e-8,
    )
    site_gradient_kcal_per_angstrom = (
        result.gradient_hartree_per_bohr.reshape(2, 3, 3)
        * hartree_to_kcal
        * angstrom_to_bohr
    )
    translation = np.sum(site_gradient_kcal_per_angstrom[0], axis=0)
    relative = waters_angstrom[0] - poses[0, :3]
    rotation = -np.sum(
        np.cross(relative, site_gradient_kcal_per_angstrom[0]),
        axis=0,
    )
    np.testing.assert_allclose(
        np.concatenate((translation, rotation)),
        mc.pose_energy_gradient(0, poses[0]),
        atol=2.0e-7,
        rtol=2.0e-8,
    )


def test_tip3p_fb_native_lj_matches_python_and_reuses_verlet_list(monkeypatch):
    reference = tip3p_fb_parameters().reference_geometry_bohr()
    coordinates = np.asarray(
        [
            reference + np.asarray((0.0, 0.0, 0.0)),
            reference + np.asarray((7.0, 0.0, 0.0)),
            reference + np.asarray((0.0, 10.5, 0.0)),
        ]
    ).reshape(-1, 3)
    axes = np.asarray((20.0, 20.0, 20.0))

    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    python_evaluator = Tip3pFbMifuneEvaluator(
        3, axes, maximum_degree=0, fmm_minimum_sites=256
    )
    python_energy, python_gradient = python_evaluator._oxygen_lj(
        coordinates.reshape(3, 3, 3)[:, 0]
    )

    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    native_evaluator = Tip3pFbMifuneEvaluator(
        3, axes, maximum_degree=0, fmm_minimum_sites=256
    )
    native_energy, native_gradient = native_evaluator._oxygen_lj(
        coordinates.reshape(3, 3, 3)[:, 0]
    )
    if not native_evaluator.lj_backend.endswith("._zaff_native"):
        pytest.skip("the optional compiled ZAFF kernel is not installed")
    assert native_evaluator.lj_backend.endswith("._zaff_native")
    assert native_evaluator.last_lj_pair_count == python_evaluator.last_lj_pair_count
    assert native_energy == pytest.approx(python_energy, abs=2.0e-15)
    np.testing.assert_allclose(
        native_gradient, python_gradient, atol=2.0e-15, rtol=2.0e-15
    )

    native_evaluator._oxygen_lj(
        coordinates.reshape(3, 3, 3)[:, 0] + np.asarray((1.0e-3, 0.0, 0.0))
    )
    assert native_evaluator.oxygen_pairs.rebuild_count == 1
    assert native_evaluator.oxygen_pairs.reuse_count == 1


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_tip3p_cpcm_rigid_pose_gradient_is_analytic():
    axes = np.asarray((21.0, 20.0, 19.0))
    poses, _centers = _initial_pose_vector(24, axes, 71)
    poses = poses.reshape(-1, 6)
    evaluator = Tip3pFbEllipsoidEnergy(poses, axes, 3)
    water = 3
    pose = poses[water].copy()
    analytic = evaluator.pose_energy_gradient(water, pose)
    numerical = np.empty(6)
    for coordinate in range(6):
        step = 2.0e-5
        plus = pose.copy()
        minus = pose.copy()
        plus[coordinate] += step
        minus[coordinate] -= step
        plus_energy = evaluator.propose(water, plus[:3], plus[3:])[0]
        minus_energy = evaluator.propose(water, minus[:3], minus[3:])[0]
        numerical[coordinate] = (plus_energy - minus_energy) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=1.0e-7, atol=1.0e-7)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_collective_pair_increment_matches_full_energy():
    axes = np.asarray((21.0, 20.0, 19.0))
    poses, _centers = _initial_pose_vector(18, axes, 19)
    poses = poses.reshape(-1, 6)
    evaluator = Tip3pFbEllipsoidEnergy(poses, axes, 3)
    pair = (2, 7)
    proposed = (poses[pair[0]].copy(), poses[pair[1]].copy())
    proposed[0][:3] += np.asarray((0.02, -0.01, 0.01))
    proposed[1][:3] += np.asarray((0.02, -0.01, 0.01))
    trial = evaluator.propose_pair(pair, proposed)
    assert trial is not None
    energy, candidates, moments = trial
    old_xyz = evaluator.xyz.copy()
    old_moments = evaluator.moments.copy()
    evaluator.xyz[pair[0]] = candidates[0]
    evaluator.xyz[pair[1]] = candidates[1]
    evaluator.moments = moments
    full_energy = evaluator._full_energy()
    evaluator.xyz = old_xyz
    evaluator.moments = old_moments
    assert energy == pytest.approx(full_energy, abs=2.0e-8)


def test_large_water_acceleration_covers_gradient_collective_and_restore():
    axes = np.full(3, 24.0)
    poses, _centers = _initial_pose_vector(320, axes, 119)
    poses = poses.reshape(-1, 6)
    evaluator = Tip3pFbEllipsoidEnergy(
        poses,
        axes,
        2,
        water_fmm_minimum_speedup=0.1,
        end_to_end_minimum_speedup=0.1,
    )
    assert evaluator.water_fmm is not None

    water = 37
    pose = poses[water].copy()
    direction = np.asarray((0.03, -0.02, 0.01, 0.01, -0.015, 0.02))
    analytic = float(evaluator.pose_energy_gradient(water, pose) @ direction)
    step = 2.0e-5
    plus = pose + step * direction
    minus = pose - step * direction
    numerical = (
        evaluator.propose(water, plus[:3], plus[3:])[0]
        - evaluator.propose(water, minus[:3], minus[3:])[0]
    ) / (2.0 * step)
    assert analytic == pytest.approx(numerical, rel=3.0e-6, abs=3.0e-6)

    pair = (12, 211)
    pair_poses = (poses[pair[0]].copy(), poses[pair[1]].copy())
    pair_poses[0][:3] += np.asarray((0.02, -0.01, 0.01))
    pair_poses[1][:3] += np.asarray((-0.01, 0.015, -0.02))
    accelerated = evaluator.propose_pair(pair, pair_poses)
    assert accelerated is not None
    old_left, old_right = evaluator.xyz[pair[0]], evaluator.xyz[pair[1]]
    candidates = accelerated[1]
    mask = np.ones(evaluator.count, dtype=bool)
    mask[list(pair)] = False
    unaffected = evaluator.xyz[mask]
    direct_pair_delta = (
        evaluator._interaction_energy(candidates[0], unaffected)
        - evaluator._interaction_energy(old_left, unaffected)
        + evaluator._interaction_energy(candidates[1], unaffected)
        - evaluator._interaction_energy(old_right, unaffected)
        + evaluator._interaction_energy(candidates[0], candidates[1][None])
        - evaluator._interaction_energy(old_left, old_right[None])
    )
    accelerated_pair_delta = (
        evaluator._pair_energy_delta(candidates[0], old_left, pair[0])
        + evaluator._pair_energy_delta(candidates[1], old_right, pair[1])
        + evaluator._interaction_energy(candidates[0], candidates[1][None])
        - evaluator._interaction_energy(candidates[0], old_right[None])
        - evaluator._interaction_energy(candidates[1], old_left[None])
        + evaluator._interaction_energy(old_left, old_right[None])
    )
    assert accelerated_pair_delta == pytest.approx(
        direct_pair_delta,
        abs=1.0e-2,
    )

    original_xyz = evaluator.xyz.copy()
    original_moments = evaluator.moments.copy()
    original_energy = evaluator.energy
    accepted_trial = evaluator.propose(water, plus[:3], plus[3:])
    assert accepted_trial is not None
    evaluator.accept(
        water,
        accepted_trial[1],
        accepted_trial[2],
        accepted_trial[0],
    )
    evaluator.restore_state(original_xyz, original_moments, original_energy)
    np.testing.assert_allclose(evaluator.water_fmm.coordinates, original_xyz)
    np.testing.assert_allclose(evaluator.water_pair_list.centers, original_xyz[:, 0])


def test_state_audit_accepts_roundoff_and_removes_energy_drift():
    axes = np.asarray((21.0, 20.0, 19.0))
    poses, _centers = _initial_pose_vector(18, axes, 131)
    evaluator = Tip3pFbEllipsoidEnergy(poses.reshape(-1, 6), axes, 3)
    exact_moments = evaluator.moments.copy()
    exact_energy = evaluator.energy
    evaluator.moments[0] += 5.0e-11
    evaluator.energy += 0.05

    audit = evaluator.audit_and_resynchronize(
        maximum_energy_correction_kcal=0.1,
        maximum_relative_moment_error=1.0e-10,
    )

    assert audit["energy_correction_kcal_per_mol"] == pytest.approx(-0.05)
    np.testing.assert_array_equal(evaluator.moments, exact_moments)
    assert evaluator.energy == pytest.approx(exact_energy, abs=1.0e-10)

    evaluator.moments[0] += 2.0e-9
    correction_audit = evaluator.audit_and_resynchronize(
        maximum_energy_correction_kcal=0.1,
        maximum_relative_moment_error=1.0e-10,
    )
    assert correction_audit["moment_resynchronization_triggered"] == 1.0
    np.testing.assert_array_equal(evaluator.moments, exact_moments)

    evaluator.moments[0] += 2.0e-9
    evaluator.energy += 1.0
    resume_audit = evaluator.audit_and_resynchronize(
        maximum_energy_correction_kcal=0.1,
        maximum_relative_moment_error=1.0e-10,
        enforce_tolerance=False,
    )
    assert resume_audit["strict_gate"] == 0.0
    np.testing.assert_array_equal(evaluator.moments, exact_moments)
    assert evaluator.energy == pytest.approx(exact_energy, abs=1.0e-10)

    evaluator.moments[0] += 2.0e-5
    with pytest.raises(RuntimeError, match="relative consistency"):
        evaluator.audit_and_resynchronize(
            maximum_energy_correction_kcal=0.1,
            maximum_relative_moment_error=1.0e-10,
        )


def test_end_to_end_audit_keeps_boundary_trials_inside():
    axes = np.asarray((21.0, 21.0, 21.0))
    poses, _centers = _initial_pose_vector(12, axes, 43)
    poses = poses.reshape(-1, 6)
    poses[0] = np.asarray((20.39, 0.0, 0.0, 0.0, 0.0, 0.0))
    evaluator = Tip3pFbEllipsoidEnergy(
        poses,
        axes,
        2,
        water_fmm_minimum_speedup=0.1,
        end_to_end_minimum_speedup=0.1,
    )
    assert evaluator.end_to_end_acceleration_audit["sample_count"] >= 4


def test_checkpoint_allows_stricter_runtime_audits_without_changing_physics(
    tmp_path,
):
    path = tmp_path / "replica.partial"
    configuration = {
        "waters": 18,
        "production_sweeps": 1200,
        "state_audit_every_sweeps": 20,
        "maximum_state_energy_correction_kcal": 0.5,
    }
    with path.open("wb") as stream:
        np.savez(
            stream,
            schema=np.asarray(_RUNNER.CHECKPOINT_SCHEMA),
            configuration_json=np.asarray(
                json.dumps(configuration)
            ),
            strategy_json=np.asarray("{}"),
            evaluator_xyz_angstrom=np.empty((0, 3, 3)),
            evaluator_moments=np.empty(0),
            evaluator_energy_kcal_per_mol=0.0,
            frames_angstrom=np.empty((0, 0, 3, 3)),
            sweep_energy_kcal_per_mol=np.empty(0),
            sweep_acceptance=np.empty(0),
            state_audits_json=np.asarray("[]"),
            accepted_before=0,
            attempted_before=0,
            elapsed_seconds=0.0,
        )

    stricter_audit = {
        **configuration,
        "state_audit_every_sweeps": 5,
        "maximum_relative_moment_error": 1.0e-10,
    }
    assert _load_checkpoint(path, stricter_audit)["evaluator_energy"] == 0.0
    assert (
        _load_checkpoint(
            path,
            {**stricter_audit, "production_sweeps": 2400},
        )["evaluator_energy"]
        == 0.0
    )

    with pytest.raises(ValueError, match="configuration differs"):
        _load_checkpoint(path, {**stricter_audit, "waters": 19})


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
def test_force_bias_gradient_includes_zaff_solute_terms():
    elements, solute = _read_xyz(
        _RUNNER_PATH.parent / "uracil.xyz"
    )
    axes = np.asarray((21.0, 20.0, 19.0))
    poses, _centers = _initial_pose_vector(
        18,
        axes,
        91,
        excluded_coordinates=solute,
        excluded_distances=np.full(len(solute), 2.0),
    )
    poses = poses.reshape(-1, 6)
    evaluator = Tip3pFbEllipsoidEnergy(
        poses,
        axes,
        3,
        solute_elements=elements,
        solute_coordinates_angstrom=solute,
    )
    water = 4
    pose = poses[water].copy()
    analytic = evaluator.pose_energy_gradient(water, pose)
    numerical = np.empty(6)
    for coordinate in range(6):
        step = 2.0e-5
        plus = pose.copy()
        minus = pose.copy()
        plus[coordinate] += step
        minus[coordinate] -= step
        numerical[coordinate] = (
            evaluator.propose(water, plus[:3], plus[3:])[0]
            - evaluator.propose(water, minus[:3], minus[3:])[0]
        ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, rtol=1.0e-7, atol=1.0e-7)


def test_hydrogen_bond_neighbor_graph_is_direction_independent():
    waters = np.asarray(
        (
            (
                (0.0, 0.0, 0.0),
                (0.96, 0.0, 0.0),
                (-0.24, 0.93, 0.0),
            ),
            (
                (2.75, 0.0, 0.0),
                (3.71, 0.0, 0.0),
                (2.51, 0.93, 0.0),
            ),
            (
                (0.0, 5.0, 0.0),
                (0.96, 5.0, 0.0),
                (-0.24, 5.93, 0.0),
            ),
        )
    )
    assert _water_hydrogen_bond_neighbors(waters, 0).tolist() == [1]
    assert _water_hydrogen_bond_neighbors(waters, 1).tolist() == [0]


def test_filesystem_replica_exchange_swaps_only_temperature_labels(tmp_path):
    energies = (10.0, 0.0)

    def exchange(index: int) -> tuple[int, bool]:
        return _filesystem_replica_label_exchange(
            tmp_path,
            round_index=0,
            process_index=index,
            temperature_slot=index,
            temperatures_kelvin=np.asarray((300.0, 600.0)),
            energy_kcal_per_mol=energies[index],
            timeout_seconds=2.0,
            seed=7,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        exchanged = list(executor.map(exchange, range(2)))
    assert exchanged == [(1, True), (0, True)]
    records = sorted(tmp_path.glob("round-*/process-*.json"))
    assert len(records) == 2
    assert not tuple(tmp_path.rglob("*.npz"))
