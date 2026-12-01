from __future__ import annotations

import json
import time

import numpy as np
import pytest

from matrix_chem import (
    continuous_hydrogen_bond_coordination,
    prepare_hydrogen_bond_recognition,
)
from matrix_seraph import (
    EnsembleRetentionPolicy,
    ElectronicRelaxationResult,
    GasPhaseClusterModel,
    load_conformer_library,
    SeraphBuilder,
    SeraphRequest,
    SeraphExperimentProfile,
    SolutionFirstShellModel,
    SolventTemplate,
    write_seraph_build,
    load_xyz_template,
    resident_solvent_template,
)
from matrix_gui.owner_engines.seraph_workflow import KeymakerSeraphWorkflow, seraph_intent
from matrix_gui.owner_engines.simulation_workflow import simulation_intent
from matrix_gui.environment_routing import environment_route
from matrix_seraph.kernels import _candidate_overlap_penalties_numba


def test_seraph_experiment_profile_only_coordinates_existing_owners():
    profile = SeraphExperimentProfile(
        boundary="ellipsoidal-cpcm",
        solvent_chain_features=("hydrogen-bond-network",),
        solute_coverage_features=("direct-shell-coverage",),
        coverage_minimum=0.5,
        retention=EnsembleRetentionPolicy(
            mode="energy-window",
            energy_window_kcal_mol=5.0,
        ),
    )

    manifest = profile.handoff_manifest()
    assert manifest["owners"]["sentinel"]["physical_energy_objective"] is True
    assert manifest["owners"]["cypher"]["maximum_minima"] is None
    assert manifest["owners"]["cypher"]["relative_energy_window"] == pytest.approx(
        5.0 / 627.5094740631
    )
    assert manifest["owners"]["link"]["final_optimization"] == "full-cartesian"
    assert manifest["owners"]["zaff"] == {
        "boundary": "ellipsoidal-cpcm",
        "reaction_field": True,
        "matching_confinement_wall": True,
        "distant_dissociation_guard": False,
    }


def test_seraph_gas_profile_has_no_shell_features_and_only_a_distant_wall():
    profile = SeraphExperimentProfile(
        boundary="vacuum",
        solvent_chain_features=(),
        solute_coverage_features=(),
        coverage_minimum=None,
        retention=EnsembleRetentionPolicy(mode="count", retained_minima=8),
    )

    manifest = profile.handoff_manifest()
    assert manifest["owners"]["sentinel"]["pareto_features"] == []
    assert manifest["owners"]["sentinel"]["coverage_constraint"] is None
    assert manifest["owners"]["zaff"] == {
        "boundary": "vacuum",
        "reaction_field": False,
        "matching_confinement_wall": False,
        "distant_dissociation_guard": True,
    }


def test_seraph_exposes_two_incompatible_physical_environment_models():
    gas = GasPhaseClusterModel(dissociation_guard_padding_angstrom=3.0)
    solution = SolutionFirstShellModel(dielectric=80.2, coverage_minimum=0.5)

    assert gas.name == "gas-phase"
    assert gas.use_cpcm is False
    assert gas.use_shell_fitness is False
    assert gas.wall_role == "anti-dissociation-only"
    assert solution.name == "first-shell-cpcm"
    assert solution.use_cpcm is True
    assert solution.use_shell_fitness is True
    assert solution.wall_role == "first-shell-confinement"


def test_gas_phase_guard_uses_only_fragment_centroid_distances():
    from matrix_seraph import fragment_centroid_distance_violations

    geometries = np.asarray([
        [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [3.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [7.0, 0.0, 0.0]],
    ])
    violation = fragment_centroid_distance_violations(
        geometries, ((0, 1), (2,)), 5.0
    )
    assert violation == pytest.approx((0.0, np.sqrt(50.0) - 5.0))


def test_gas_phase_contact_graph_allows_indirect_noncovalent_chains():
    from matrix_seraph import fragment_contact_connectivity_violations

    geometries = np.asarray([
        [[0.0, 0.0, 0.0], [2.8, 0.0, 0.0], [5.6, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [2.8, 0.0, 0.0], [8.0, 0.0, 0.0]],
    ])
    violations = fragment_contact_connectivity_violations(
        geometries,
        ((0,), (1,), (2,)),
        np.asarray((1.4, 1.4, 1.4)),
        contact_scale=1.05,
    )
    assert violations == pytest.approx((0.0, 1.0))


def test_default_search_robustness_policy_is_adaptive_not_fixed_count():
    from matrix_seraph import SearchRobustnessPolicy

    policy = SearchRobustnessPolicy()
    assert policy.converged(completed_seeds=5, consecutive_stable_seeds=1) is False
    assert policy.converged(completed_seeds=6, consecutive_stable_seeds=2) is True
    assert policy.maximum_seeds == 8
    assert policy.guard_minimum_margin_angstrom == pytest.approx(1.0)


def test_seraph_profile_rejects_mixed_retention_policies():
    with pytest.raises(ValueError, match="cannot also"):
        EnsembleRetentionPolicy(
            mode="count",
            retained_minima=8,
            energy_window_kcal_mol=3.0,
        )


def test_seraph_hybrid_retention_routes_experimental_descriptors_to_cypher():
    policy = EnsembleRetentionPolicy(
        mode="energy-window",
        energy_window_kcal_mol=5.0,
        selection="hybrid",
        experimental_feature_keys=(
            "atomic_hydrogen_bond_network_score",
            "ring_centred_hydrogen_bond_network_score",
        ),
        experimental_signature_keys=("experimental_motif_signature",),
        maximum_experimental_minima=12,
    )

    arguments = policy.cypher_arguments()

    assert arguments["retention_policy"] == "hybrid"
    assert arguments["experimental_feature_keys"] == (
        "atomic_hydrogen_bond_network_score",
        "ring_centred_hydrogen_bond_network_score",
    )
    assert arguments["maximum_experimental_minima"] == 12


def test_seraph_experiment_aware_retention_requires_a_descriptor():
    with pytest.raises(ValueError, match="requires features or signatures"):
        EnsembleRetentionPolicy(
            mode="count",
            retained_minima=8,
            selection="pareto-experimental",
        )


def _water() -> SolventTemplate:
    return SolventTemplate(
        name="water",
        elements=("O", "H", "H"),
        coordinates_angstrom=np.asarray(
            ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239987, 0.926627, 0.0))
        ),
        charges_e=np.asarray((-0.834, 0.417, 0.417)),
        source="test TIP3P-like water",
    )


def _request(**updates) -> SeraphRequest:
    values = {
        "solute_elements": ("O", "H", "H"),
        "solute_coordinates_angstrom": np.asarray(
            ((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0))
        ),
        "solute_charges_e": np.asarray((-0.8, 0.4, 0.4)),
        "solvent": _water(),
        "target_count": 4,
        "mode": "growth",
        "candidates_per_step": 96,
        "seed": 1234,
    }
    values.update(updates)
    return SeraphRequest(**values)


def test_seraph_overlap_guard_is_compact_and_continuous() -> None:
    existing = np.asarray(((0.0, 0.0, 0.0),))
    existing_radii = np.asarray((1.5,))
    candidate_radii = np.asarray((1.0,))
    scale = 0.72
    contact = scale * (existing_radii[0] + candidate_radii[0])
    candidates = np.asarray(
        (
            ((0.25, 0.0, 0.0),),
            ((contact - 1.0e-6, 0.0, 0.0),),
            ((contact, 0.0, 0.0),),
            ((contact + 0.2, 0.0, 0.0),),
        )
    )
    penalty = _candidate_overlap_penalties_numba(
        candidates,
        existing,
        candidate_radii,
        existing_radii,
        scale,
    )
    assert penalty[0] > 100.0
    assert penalty[1] < 1.0e-18
    assert penalty[2] == 0.0
    assert penalty[3] == 0.0


def test_seraph_bottom_up_growth_is_reproducible_and_auditable() -> None:
    first = SeraphBuilder(_request()).build()
    second = SeraphBuilder(_request()).build()
    assert first.molecule_count == 4
    assert len(first.steps) == 4
    np.testing.assert_allclose(
        first.solvent_coordinates_angstrom, second.solvent_coordinates_angstrom
    )
    assert first.handoff["construction_direction"] == "bottom-up"
    assert "charge-guided" in first.handoff["placement_proposals"]["policy"]
    assert first.handoff["placement_proposals"]["physical_score_unchanged"] is True
    assert all(step.candidate_count > 0 for step in first.steps)
    assert all(np.isfinite(step.interaction_kcal_per_mol) for step in first.steps)
    assert all(step.wall_kcal_per_mol >= 0.0 for step in first.steps)
    for step in first.steps:
        assert np.isclose(
            step.interaction_kcal_per_mol,
            step.electrostatic_kcal_per_mol
            + step.short_range_kcal_per_mol
            + step.wall_kcal_per_mol,
        )


def test_seraph_public_request_selects_point_charge_and_lookup_alternatives() -> None:
    request = _request(
        target_count=1,
        electrostatic_model="point_charge_all_pairs",
        radial_evaluation="lookup",
    )
    build = SeraphBuilder(request).build()
    assert build.request.electrostatic_model == "point_charge_all_pairs"
    assert build.request.radial_evaluation == "lookup"
    assert build.handoff["electrostatic_model"] == "point_charge_all_pairs"
    assert build.handoff["radial_evaluation"] == "lookup"
    assert build.handoff["execution"]["electrostatics"] == (
        "point_charge_all_pairs"
    )
    assert build.handoff["execution"]["radial_evaluation"] == "lookup"
    assert build.handoff["execution"]["neighbor_list_role"] == (
        "short_range_pair_selection"
    )


def test_seraph_can_disable_solvent_specific_proposals_without_changing_contract() -> None:
    build = SeraphBuilder(_request(target_count=1, placement_policy="haar")).build()
    assert build.handoff["placement_proposals"]["policy"] == "seeded Haar"
    with pytest.raises(ValueError, match="placement policy"):
        _request(placement_policy="hard-topology-rule")


def test_resident_hydrogen_bond_coordination_is_smooth_and_asymptotic() -> None:
    plan = prepare_hydrogen_bond_recognition(
        (8, 1, 1, 8, 1, 1),
        ((0, 1), (0, 2), (3, 4), (3, 5)),
        selector_threshold=0.0,
        minimum_angle_degrees=0.0,
    )
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.96, 0.0, 0.0),
            (-0.24, 0.93, 0.0),
            (2.80, 0.0, 0.0),
            (3.76, 0.0, 0.0),
            (2.56, 0.93, 0.0),
        )
    )
    reference = continuous_hydrogen_bond_coordination(plan, coordinates)
    displaced = coordinates.copy()
    displaced[3:] += (1.0e-5, 0.0, 0.0)
    nearby = continuous_hydrogen_bond_coordination(plan, displaced)
    far = coordinates.copy()
    far[3:] += (30.0, 0.0, 0.0)
    asymptotic = continuous_hydrogen_bond_coordination(plan, far)
    assert reference > 0.0
    assert abs(reference - nearby) < 1.0e-4
    assert asymptotic < 1.0e-12


def test_seraph_samples_a_frozen_flexible_solvent_library(tmp_path) -> None:
    template = _water()
    second = template.coordinates_angstrom.copy()
    second[2] = (-0.45, 0.78, 0.35)
    archive = tmp_path / "conformer_archive.json"
    archive.write_text(
        json.dumps(
            {
                "schema": "matrix.sentinel.conformer_archive.v1",
                "conformers": [
                    {
                        "coordinates_angstrom": (
                            template.coordinates_angstrom.tolist()
                        ),
                        "weight": 0.0,
                    },
                    {
                        "coordinates_angstrom": second.tolist(),
                        "weight": 1.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    flexible = load_conformer_library(archive, template)
    assert len(flexible.conformers_angstrom) == 2
    np.testing.assert_allclose(flexible.conformer_weights, (0.0, 1.0))
    build = SeraphBuilder(_request(solvent=flexible, target_count=1)).build()
    assert build.steps[0].solvent_conformer_index == 1
    assert build.handoff["placement_proposals"]["solvent_conformer_count"] == 2


def test_seraph_checkpoint_resumes_with_an_identical_random_stream(tmp_path) -> None:
    checkpoint = tmp_path / "seraph-checkpoint.json"

    def interrupt_after_two(record) -> None:
        if record["current"] == 2:
            raise RuntimeError("simulated interruption")

    interrupted = _request(
        checkpoint_path=str(checkpoint),
        checkpoint_interval=1,
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        SeraphBuilder(interrupted, progress=interrupt_after_two).build()
    partial = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert partial["schema"] == "matrix.seraph.checkpoint.v1"
    assert partial["complete"] is False
    assert len(partial["placed_coordinates_angstrom"]) == 2
    assert not (tmp_path / ".seraph-checkpoint.json.tmp").exists()

    resumed = SeraphBuilder(
        _request(
            checkpoint_path=str(checkpoint),
            checkpoint_interval=1,
            resume=True,
        )
    ).build()
    uninterrupted = SeraphBuilder(_request()).build()
    np.testing.assert_allclose(
        resumed.solvent_coordinates_angstrom,
        uninterrupted.solvent_coordinates_angstrom,
    )
    assert resumed.steps == uninterrupted.steps
    completed = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert completed["complete"] is True
    assert len(completed["placed_coordinates_angstrom"]) == 4


def test_seraph_checkpoint_rejects_changed_scientific_inputs(tmp_path) -> None:
    checkpoint = tmp_path / "seraph-checkpoint.json"
    SeraphBuilder(_request(target_count=1, checkpoint_path=str(checkpoint))).build()
    with pytest.raises(ValueError, match="scientific inputs"):
        SeraphBuilder(
            _request(
                target_count=2,
                checkpoint_path=str(checkpoint),
                resume=True,
            )
        ).build()


def test_seraph_stochastic_droplet_accepts_a_radius_target() -> None:
    build = SeraphBuilder(
        _request(
            target_count=None,
            target_radius_angstrom=5.0,
            mode="stochastic",
            droplet=True,
            candidates_per_step=64,
        )
    ).build()
    assert build.molecule_count > 0
    assert build.termination in {"target-radius", "placement-exhausted"}
    assert build.handoff["boundary"]["kind"] == "sphere"


def test_seraph_top_down_carves_a_vdw_cavity_and_preserves_bulk_geometry() -> None:
    template = _water()
    centers = np.asarray(
        [
            (0.0, 0.0, 0.0),
            (5.0, 0.0, 0.0),
            (-5.0, 0.0, 0.0),
            (0.0, 5.0, 0.0),
            (0.0, -5.0, 0.0),
            (0.0, 0.0, 5.0),
        ]
    )
    bulk = template.coordinates_angstrom[None, :, :] + centers[:, None, :]
    build = SeraphBuilder(
        _request(
            target_count=4,
            mode="carving",
            prebuilt_solvent_coordinates_angstrom=bulk,
            wall_factor=3.0,
        )
    ).build()
    assert build.molecule_count == 4
    assert build.termination == "top-down-carving"
    assert build.handoff["construction_direction"] == "top-down"
    assert build.handoff["bulk_source_preserved"] is True
    assert build.steps[0].candidate_count == len(bulk)
    assert build.steps[0].minimum_distance_angstrom > 1.0


def test_seraph_hybrid_carves_then_repairs_bottom_up() -> None:
    template = _water()
    centers = np.asarray(((3.0, 0.0, 0.0), (-3.0, 0.0, 0.0)))
    bulk = template.coordinates_angstrom[None, :, :] + centers[:, None, :]
    build = SeraphBuilder(
        _request(
            target_count=4,
            mode="hybrid",
            prebuilt_solvent_coordinates_angstrom=bulk,
            wall_factor=3.0,
        )
    ).build()
    assert build.molecule_count == 4
    assert build.handoff["construction_direction"] == "top-down-then-bottom-up"
    assert len(build.frames_angstrom) == len(build.steps)


def test_seraph_writes_final_trajectory_diagnostics_and_handoff(tmp_path) -> None:
    build = SeraphBuilder(_request(target_count=2)).build()
    paths = write_seraph_build(build, tmp_path)
    assert all((tmp_path / name).is_file() for name in (
        "seraph-final.xyz",
        "seraph-growth.xyz",
        "seraph-build.json",
        "seraph-steps.json",
    ))
    manifest = json.loads((tmp_path / "seraph-build.json").read_text())
    assert manifest["schema"] == "matrix.seraph.build.v1"
    assert manifest["molecule_count"] == 2
    assert manifest["handoff"]["owner"] == "SERAPH"
    assert paths["final_xyz"].endswith("seraph-final.xyz")


def _write_water_xyz(path) -> None:
    path.write_text(
        "3\nwater\nO 0 0 0\nH 0.9572 0 0\nH -0.239987 0.926627 0\n",
        encoding="utf-8",
    )


def test_keymaker_routes_microsolvation_to_the_existing_ga_path() -> None:
    assert seraph_intent("Avvia SERAPH")
    assert not seraph_intent("solvata questa molecola con 12 acque")
    assert not seraph_intent("costruisci un guscio di solvatazione")
    assert not seraph_intent("scava un buco nel solvente")
    assert simulation_intent("solvata questa molecola con 12 acque") == (
        "GENETIC_ALGORITHM"
    )
    assert not seraph_intent("fammi una simulazione Monte Carlo")


def test_keymaker_rejects_bottom_up_seraph_and_reports_existing_owners(
    tmp_path,
) -> None:
    workflow = KeymakerSeraphWorkflow(tmp_path)
    with pytest.raises(ValueError, match="SENTINEL.*CYPHER.*LINK.*ZAFF"):
        workflow.update("construction", {"construction": "bottom-up"})


def test_environment_routes_reuse_existing_owners() -> None:
    microsolvation = environment_route("microsolvation")
    shell = environment_route("finite-shell")
    cavity = environment_route("top-down")
    hybrid = environment_route("hybrid")
    surface = environment_route("surface")

    assert microsolvation.owners == ("SENTINEL", "CYPHER", "LINK", "ZAFF")
    assert microsolvation.uses_seraph
    assert shell.owners[0] == "ARCHITECT"
    assert shell.uses_seraph
    assert cavity.owners[:3] == ("ARCHITECT", "SENTINEL_OR_MIFUNE", "ZAFF")
    assert cavity.uses_seraph
    assert hybrid.uses_seraph
    assert surface.owners == ("ZAFF", "SENTINEL", "LINK", "CYPHER")
    assert surface.seraph_role == "experiment-profile-and-handoff"


def test_keymaker_routes_cavity_and_density_away_from_seraph(tmp_path) -> None:
    workflow = KeymakerSeraphWorkflow(tmp_path)
    with pytest.raises(ValueError, match="ARCHITECT.*SENTINEL_OR_MIFUNE.*ZAFF"):
        workflow.update("construction", {"construction": "top-down"})


def test_seraph_custom_xyz_reads_charge_and_multiplicity_from_comment(tmp_path) -> None:
    custom = tmp_path / "custom.xyz"
    custom.write_text("1\n+1 2\nNa 0 0 0\n", encoding="utf-8")
    template = load_xyz_template(custom)
    assert template.charge == 1
    assert template.multiplicity == 2
    np.testing.assert_allclose(template.charges_e, (1.0,))


def test_seraph_resident_library_exposes_water_and_glob_cm5_solvents() -> None:
    water = resident_solvent_template("acqua")
    methanol = resident_solvent_template("methanol")
    assert water.source == "MATRIX resident TIP3P-FB"
    assert np.isclose(np.sum(water.charges_e), 0.0)
    assert "CM5" in methanol.source
    assert np.isclose(np.sum(methanol.charges_e), 0.0)


def test_seraph_quality_progress_constraints_and_random_seed_are_audited() -> None:
    progress = []
    fixed_seen = []

    def relaxer(elements, coordinates, fixed_indices):
        fixed_seen.append(tuple(fixed_indices))
        return coordinates

    request = _request(
        target_count=2,
        candidates_per_step=None,
        quality="quick",
        randomize=True,
        fixed_solute=False,
        fixed_solute_indices=(0,),
        relaxation="L0",
        vacuum_search=True,
    )
    build = SeraphBuilder(request, relaxer=relaxer, progress=progress.append).build()
    assert progress[-1]["current"] == 2
    assert all(step.candidate_count <= 64 for step in build.steps)
    assert fixed_seen == [(0,), (0,)]
    assert build.handoff["randomized_seed"] is True
    assert build.handoff["fixed_solute_indices"] == [0]
    assert build.handoff["vacuum_search"] is True


def test_seraph_large_stochastic_build_uses_bounded_trajectory_and_fast_cell_lists() -> None:
    helium = SolventTemplate(
        name="helium",
        elements=("He",),
        coordinates_angstrom=np.zeros((1, 3)),
        charges_e=np.zeros(1),
    )
    request = SeraphRequest(
        solute_elements=("Ne",),
        solute_coordinates_angstrom=np.zeros((1, 3)),
        solute_charges_e=np.zeros(1),
        solvent=helium,
        target_count=120,
        mode="stochastic",
        droplet=True,
        quality="quick",
        maximum_trajectory_frames=12,
        seed=77,
    )
    started = time.monotonic()
    build = SeraphBuilder(request).build()
    elapsed = time.monotonic() - started
    assert build.molecule_count == 120
    assert len(build.frames_angstrom) <= 13
    assert build.frame_indices[-1] == 120
    assert elapsed < 8.0


def test_seraph_compiled_parallel_backend_is_recorded_and_provider_neutral() -> None:
    build = SeraphBuilder(
        _request(
            target_count=2,
            compute_backend="cpu",
            workers=2,
            electronic_backend="external:my-electronic-code",
        )
    ).build()
    execution = build.handoff["execution"]
    assert execution["backend"] == "matrix-zaff"
    assert execution["owner"] == "matrix-zaff"
    assert execution["compiled_geometry"] is True
    assert execution["compiled_physics"] in {True, False}
    assert execution["parallel_workers"] >= 1
    electronic = build.handoff["electronic_backend"]
    assert electronic["provider"] == "external:my-electronic-code"
    assert electronic["provider_neutral"] is True


def test_seraph_requested_gpu_has_an_audited_device_or_safe_fallback() -> None:
    build = SeraphBuilder(
        _request(
            target_count=1,
            compute_backend="gpu",
            gpu_min_batch=1,
            candidates_per_step=16,
        )
    ).build()
    execution = build.handoff["execution"]
    assert execution["backend"] == "matrix-zaff"
    assert execution["device"] in {"cpu", "cuda", "mps"}
    assert execution["compiled_geometry"] is True
    assert execution["requested_backend"] == "gpu"
    if execution["device"] == "cpu":
        assert execution["accelerator_fallback"] is True
        assert execution["fallback_reason"]
    else:
        assert execution["accelerator_fallback"] is False
        assert execution["fallback_reason"] == ""


def test_seraph_compiled_top_down_carving_is_audited() -> None:
    template = _water()
    centers = np.asarray(((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (-4.0, 0.0, 0.0)))
    bulk = template.coordinates_angstrom[None, :, :] + centers[:, None, :]
    build = SeraphBuilder(
        _request(
            target_count=2,
            mode="carving",
            prebuilt_solvent_coordinates_angstrom=bulk,
            wall_factor=3.0,
        )
    ).build()
    assert build.handoff["execution"]["kernel"] == "carve_prebuilt_mask"
    assert build.handoff["execution"]["compiled"] is True
    assert build.handoff["execution"]["parallel_workers"] >= 1


def test_seraph_refuses_unbound_electronic_relaxation() -> None:
    with pytest.raises(RuntimeError, match="no electronic-structure adapter"):
        SeraphBuilder(
            _request(
                target_count=1,
                relaxation="L0",
                electronic_backend="external:any-code",
            )
        ).build()


def test_seraph_accepts_a_provider_neutral_electronic_adapter() -> None:
    seen = []

    class Adapter:
        def relax(self, request):
            seen.append(request)
            return ElectronicRelaxationResult(
                coordinates_angstrom=request.coordinates_angstrom,
                energy_hartree=-76.0,
                provider_metadata={"program": "arbitrary-code"},
            )

    build = SeraphBuilder(
        _request(
            target_count=1,
            relaxation="L0",
            electronic_backend="external:arbitrary-code",
        ),
        electronic_adapter=Adapter(),
    ).build()
    assert build.molecule_count == 1
    assert seen[0].provider == "external:arbitrary-code"
    assert seen[0].level == "L0"
    assert seen[0].charge == 0
    assert seen[0].multiplicity == 1
    assert seen[0].requested_properties == ("energy", "gradient", "coordinates")


def test_seraph_growth_is_rigid_motion_invariant() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.2, 0.1, 0.0), (-0.3, 1.1, 0.2), (0.2, -0.4, 1.4))
    )
    angle = 0.731
    rotation = np.asarray(
        (
            (np.cos(angle), -np.sin(angle), 0.0),
            (np.sin(angle), np.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    common = {
        "solute_elements": ("C", "N", "O", "F"),
        "solute_charges_e": np.asarray((0.2, -0.1, -0.2, 0.1)),
        "solvent": _water(),
        "target_count": 3,
        "candidates_per_step": 64,
        "seed": 442,
        "compute_backend": "cpu",
    }
    first = SeraphBuilder(
        SeraphRequest(solute_coordinates_angstrom=coordinates, **common)
    ).build()
    second = SeraphBuilder(
        SeraphRequest(
            solute_coordinates_angstrom=coordinates @ rotation + (2.0, -4.0, 1.5),
            **common,
        )
    ).build()

    def distances(build):
        xyz = build.combined_coordinates_angstrom
        return np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)

    np.testing.assert_allclose(distances(first), distances(second), atol=2.0e-7)
