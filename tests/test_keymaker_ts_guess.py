from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_chem import read_xyz, write_xyz
from matrix_gui.ts_guess_workflow import (
    TransitionStateGuessEscalationError,
    _canonical_endpoint_pair_identity,
    _realize_tier0_or_tier1_scaffold,
    finalize_transition_state_guess_search,
    run_transition_state_guess_from_minima,
)
import matrix_gui.ts_guess_workflow as ts_guess_workflow
from matrix_gui.ts_guess_scan import prepare_transition_state_energy_scan
import matrix_gui.ts_guess_relaxed_scan as relaxed_scan
from matrix_gui.ts_guess_relaxed_scan import prepare_transition_state_relaxed_scan
from matrix_link import coordinate_model_from_xyzin
from matrix_smith import (
    build_gic_b_matrix,
    evaluate_gic_values,
    gic_definition_from_dict,
    read_gic_definition_from_xyzin,
)
import json


def test_endpoint_pair_identity_is_invariant_to_endpoint_order_and_orientation():
    atoms = ("O", "H", "H")
    first = np.asarray(((0.0, 0.0, 0.0), (0.9, 0.0, 0.0), (-0.2, 0.85, 0.0)))
    second = np.asarray(((0.1, 0.0, 0.0), (1.05, 0.0, 0.0), (-0.1, 0.9, 0.0)))
    rotation = np.asarray(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))

    direct = _canonical_endpoint_pair_identity(atoms, first, second)
    reverse = _canonical_endpoint_pair_identity(
        atoms, second @ rotation + 3.0, first @ rotation + 3.0
    )

    assert direct == reverse


def test_tier0_underdefined_fragment_frame_promotes_cartesian_tier1(monkeypatch):
    coordinates = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    images = tuple(
        SimpleNamespace(
            index=index,
            fraction=float(index),
            geometry=SimpleNamespace(coordinates_angstrom=coordinates),
        )
        for index in range(2)
    )
    monkeypatch.setattr(
        ts_guess_workflow,
        "realize_sonic_endpoint_path",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            FloatingPointError("fragment orientation is underdefined")
        ),
    )

    path, status = _realize_tier0_or_tier1_scaffold(
        SimpleNamespace(),
        ("H", "H"),
        coordinates,
        coordinates,
        images,
        images=2,
        symmetry=None,
    )

    assert status == "REQUIRES_TIER1_ORTHOGONAL_RELAXATION"
    assert len(path.images) == 2


def test_keymaker_two_minimum_ts_guess_writes_path(tmp_path):
    root = Path(__file__).resolve().parents[1]
    records = root / "data" / "lcb26" / "l1_geometries" / "records"
    xyz_a = records / "00490_2_tautomers_91bdfbe3c5.xyz"
    xyz_b = records / "00515_2hyp_88a81b6313.xyz"
    mapping = (0, 1, 2, 3, 4, 9, 5, 6, 11, 7, 8, 10)
    result = run_transition_state_guess_from_minima(
        tmp_path, xyz_a, xyz_b, images=5, atom_mapping=mapping
    )
    assert result.source_kind == "TWO_MINIMA"
    assert result.scientific_phase == "exploration"
    assert result.scientific_path == "transition_state_search"
    assert result.artifact_role == "temporary_ts_seed_search"
    assert result.chart_lifecycle == "EXPLORATION_ONLY"
    assert result.central_guess_role == "PROVISIONAL_UNSCANNED_MIDDLE_IMAGE"
    assert result.backend == "xtb"
    assert result.method == "GFN2-xTB"
    assert result.charge == 0
    assert result.multiplicity == 1
    assert result.reaction_class_id == "ATOM_TRANSFER"
    assert result.mobile_atoms == (8,)
    assert result.reactive_rank == 3
    assert result.common_definition_count == 27
    assert len(result.reactive_source_labels) == 6
    assert result.path_coordinate_residual_max < 1.0e-8
    assert result.path_branch_rms_max_angstrom < 1.0e-6
    assert result.guess_search_only
    assert result.selection_status == "PENDING_ENERGY_SCAN"
    assert result.selected_geometry == ""
    assert result.optimization_handoff == "STANDARD_TS_ORACLE_SMITH_LINK_REPERCEPTION"
    assert Path(result.exploitation_handoff_directory) == (
        tmp_path / "keymaker-pipeline" / "exploitation" / "transition-state"
    )
    assert len(result.image_paths) == 5
    assert result.path_fractions == (0.0, 0.25, 0.5, 0.75, 1.0)
    assert all(Path(path).is_file() for path in result.canonical_endpoint_geometries)
    assert Path(result.combined_sonic_definition).is_file()
    assert all(Path(path).is_file() for path in result.endpoint_sonic_definitions)
    definition = gic_definition_from_dict(
        json.loads(Path(result.combined_sonic_definition).read_text(encoding="utf-8"))
    )
    first = read_xyz(Path(result.image_paths[0]))
    middle = read_xyz(Path(result.central_guess))
    last = read_xyz(Path(result.image_paths[-1]))
    assert (first.charge, first.multiplicity) == (0, 1)
    assert (middle.charge, middle.multiplicity) == (0, 1)
    assert (last.charge, last.multiplicity) == (0, 1)
    first_values = evaluate_gic_values(definition, coordinates_angstrom=first.coordinates_angstrom)
    middle_values = evaluate_gic_values(
        definition, coordinates_angstrom=middle.coordinates_angstrom
    )
    last_values = evaluate_gic_values(definition, coordinates_angstrom=last.coordinates_angstrom)
    np.testing.assert_allclose(
        middle_values,
        0.5 * (first_values + last_values),
        atol=1.0e-8,
    )
    assert (
        np.linalg.matrix_rank(
            np.asarray(
                build_gic_b_matrix(
                    definition, coordinates_angstrom=middle.coordinates_angstrom
                ).rows
            ),
            tol=1.0e-9,
        )
        == 30
    )
    assert (
        tmp_path
        / "keymaker-pipeline"
        / "exploration"
        / "transition-state-search"
        / "guess-manifest.json"
    ).is_file()


def test_keymaker_builds_topology_preserving_conformational_path(tmp_path):
    start_path = tmp_path / "water-a.xyz"
    end_path = tmp_path / "water-b.xyz"
    atoms = ("O", "H", "H")
    write_xyz(
        start_path,
        atoms,
        np.asarray(((0.0, 0.0, 0.0), (0.756, 0.586, 0.0), (-0.756, 0.586, 0.0))),
    )
    write_xyz(
        end_path,
        atoms,
        np.asarray(((0.0, 0.0, 0.0), (0.82, 0.50, 0.0), (-0.82, 0.50, 0.0))),
    )

    result = run_transition_state_guess_from_minima(
        tmp_path / "project", start_path, end_path, images=5
    )

    assert result.reaction_class_id == "CONFORMATIONAL_TRANSITION"
    assert result.path_builder == "COMMON_PERIODIC_SONIC_PATH"
    assert result.reactive_rank == 1
    assert len(result.image_paths) == 5
    assert result.path_coordinate_residual_max < 1.0e-8


def test_keymaker_builds_general_rank_balanced_ring_opening_path(tmp_path):
    root = Path(__file__).resolve().parents[1]
    geometries = root / "data" / "lcb26" / "geometries" / "PCS2"

    result = run_transition_state_guess_from_minima(
        tmp_path / "project",
        geometries / "bicyclo_1.1.0_butane_syn.xyz",
        geometries / "butadiene.xyz",
        images=7,
        atom_mapping=(0, 1, 5, 2, 3, 6, 8, 7, 4, 9),
    )

    assert result.reaction_class_id == "RING_OPENING"
    assert result.path_builder == "RING_EDGE_AND_PUCKERING_CHART"
    assert result.common_definition_count == 9
    assert result.reactive_rank == 15
    assert len(result.reactive_source_labels) > result.reactive_rank
    assert result.path_coordinate_residual_max < 1.0e-8
    assert result.path_branch_rms_max_angstrom < 1.0e-8
    definition = gic_definition_from_dict(
        json.loads(Path(result.combined_sonic_definition).read_text(encoding="utf-8"))
    )
    assert definition.point_group == "C1"
    assert not definition.symmetrize
    assert definition.rank == definition.target_rank == 24
    assert all(gic.irrep == "A" for gic in definition.gics)


def test_keymaker_substitution_path_keeps_oriented_inversion_coordinate(tmp_path):
    start_path = tmp_path / "ch3br-cl.xyz"
    end_path = tmp_path / "ch3cl-br.xyz"
    atoms = ("C", "H", "H", "H", "Br", "Cl")
    start = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.028, 0.0, -0.363),
            (-0.514, 0.89027412, -0.363),
            (-0.514, -0.89027412, -0.363),
            (0.0, 0.0, 1.94),
            (0.0, 0.0, -4.0),
        )
    )
    end = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.028, 0.0, 0.363),
            (-0.514, 0.89027412, 0.363),
            (-0.514, -0.89027412, 0.363),
            (0.0, 0.0, 4.0),
            (0.0, 0.0, -1.78),
        )
    )
    write_xyz(start_path, atoms, start)
    write_xyz(end_path, atoms, end)

    result = run_transition_state_guess_from_minima(
        tmp_path / "project",
        start_path,
        end_path,
        images=7,
        atom_mapping=tuple(range(6)),
    )

    assert result.reaction_class_id == "SUBSTITUTION"
    assert result.path_builder == "COUPLED_INCOMING_LEAVING_CHART"
    assert result.common_definition_count + result.reactive_rank == 12
    assert any(
        label.startswith("REACTION_ORIENTED_U(")
        for label in result.reactive_source_labels
    )
    assert result.path_coordinate_residual_max < 1.0e-8
    assert result.path_branch_rms_max_angstrom < 1.0e-8
    definition = gic_definition_from_dict(
        json.loads(Path(result.combined_sonic_definition).read_text(encoding="utf-8"))
    )
    assert any(
        "ORIENTED_REACTION_COORDINATES=1" in item
        for item in definition.semantic_diagnostics
    )


def test_keymaker_builds_noncovalent_quaternion_path(tmp_path):
    start_path = tmp_path / "dimer-a.xyz"
    end_path = tmp_path / "dimer-b.xyz"
    atoms = ("O", "H", "H", "O", "H", "H")
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.756, 0.586, 0.0), (-0.756, 0.586, 0.0)))
    start = np.vstack((monomer, monomer + np.asarray((0.0, 0.0, 4.0))))
    rotation = np.asarray(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    end_partner = monomer @ rotation + np.asarray((0.4, -0.2, 4.2))
    end = np.vstack((monomer, end_partner))
    write_xyz(start_path, atoms, start)
    write_xyz(end_path, atoms, end)

    result = run_transition_state_guess_from_minima(
        tmp_path / "project", start_path, end_path, images=5
    )

    assert result.reaction_class_id == "NONCOVALENT_REORIENTATION"
    assert result.path_builder == "QUATERNION_RIGID_POSE_PATH"
    assert result.reactive_rank == 1
    assert result.path_realization_iterations == (0, 0, 0, 0, 0)
    assert result.path_branch_rms_max_angstrom < 1.0e-8

    selected = finalize_transition_state_guess_search(
        Path(result.output_directory) / "guess-manifest.json",
        (-10.0, -9.8, -9.5, -9.8, -10.0),
    )
    assert selected.standard_ts_category == "TOPOLOGY_PRESERVING_MINIMUM_LIKE"
    assert selected.standard_ts_reaction_kernel == ()
    assert selected.ready_for_standard_link_ts


def test_keymaker_combines_flexible_monomer_sonic_with_quaternion_pose(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = (
        root
        / "packages"
        / "matrix-oracle"
        / "src"
        / "matrix_oracle"
        / "data"
        / "examples"
        / "water_dimer.xyz"
    )
    start = read_xyz(source)
    start_path = tmp_path / "water-dimer-a.xyz"
    end_path = tmp_path / "water-dimer-b.xyz"
    write_xyz(start_path, start.atoms, start.coordinates_angstrom)
    write_xyz(
        end_path,
        start.atoms,
        np.vstack((start.coordinates_angstrom[3:], start.coordinates_angstrom[:3])),
    )

    result = run_transition_state_guess_from_minima(
        tmp_path / "project",
        start_path,
        end_path,
        images=7,
        atom_mapping=tuple(range(6)),
    )

    assert result.reaction_class_id == "NONCOVALENT_REORIENTATION"
    assert result.path_builder == "MIXED_INTRAFRAGMENT_SONIC_QUATERNION_PATH"
    assert result.path_coordinate_residual_max < 1.0e-8
    assert result.path_branch_rms_max_angstrom < 1.0e-8
    first = read_xyz(Path(result.image_paths[0]))
    last = read_xyz(Path(result.image_paths[-1]))
    canonical_start = read_xyz(Path(result.canonical_endpoint_geometries[0]))
    canonical_end = read_xyz(Path(result.canonical_endpoint_geometries[1]))
    np.testing.assert_allclose(
        first.coordinates_angstrom,
        canonical_start.coordinates_angstrom,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        last.coordinates_angstrom,
        canonical_end.coordinates_angstrom,
        atol=1.0e-12,
    )
    with pytest.raises(
        TransitionStateGuessEscalationError,
        match="orthogonally relaxed Tier 1",
    ):
        finalize_transition_state_guess_search(
            Path(result.output_directory) / "guess-manifest.json",
            (-10.1, -10.0, -9.9, -9.8, -9.9, -10.0, -10.1),
        )


def test_keymaker_finalizes_energy_maximum_as_fresh_standard_ts(tmp_path):
    root = Path(__file__).resolve().parents[1]
    records = root / "data" / "lcb26" / "l1_geometries" / "records"
    xyz_a = records / "00490_2_tautomers_91bdfbe3c5.xyz"
    xyz_b = records / "00515_2hyp_88a81b6313.xyz"
    mapping = (0, 1, 2, 3, 4, 9, 5, 6, 11, 7, 8, 10)
    prepared = run_transition_state_guess_from_minima(
        tmp_path, xyz_a, xyz_b, images=7, atom_mapping=mapping
    )
    manifest = Path(prepared.output_directory) / "guess-manifest.json"
    selected = finalize_transition_state_guess_search(
        manifest,
        (-100.0, -99.8, -99.4, -99.1, -99.25, -99.7, -100.0),
    )

    assert selected.discrete_maximum_index == 3
    assert selected.interpolation_bracket_indices == (2, 3, 4)
    assert 0.5 < selected.selected_fraction < 2.0 / 3.0
    assert (
        selected.handoff_content
        == "CARTESIAN_GEOMETRY_PLUS_ENDPOINT_CONNECTIVITY_CANDIDATE"
    )
    assert not selected.exploration_chart_transferred
    assert selected.ready_for_standard_link_ts
    assert selected.standard_ts_sonic_rank == selected.standard_ts_sonic_target_rank == 30
    assert selected.standard_ts_category == "ATOM_TRANSFER"
    assert selected.standard_ts_reaction_kernel == (
        (9, 11, "FORMING"),
        (9, 12, "FORMING"),
    )
    assert selected.selected_coordinate_residual < 1.0e-8
    assert selected.selected_branch_rms_angstrom < 1.0e-6
    assert Path(selected.selected_geometry).is_file()
    assert Path(selected.exploitation_xyzin).is_file()
    assert Path(selected.standard_ts_sonic_definition).is_file()
    exploitation_files = {
        path.name for path in Path(selected.exploitation_directory).iterdir()
    }
    assert "combined-sonic-definition.json" not in exploitation_files
    handoff = json.loads(
        (Path(selected.exploitation_directory) / "handoff-manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        handoff["handoff_content"]
        == "CARTESIAN_GEOMETRY_PLUS_ENDPOINT_CONNECTIVITY_CANDIDATE"
    )
    assert handoff["exploration_chart_transferred"] is False
    assert handoff["endpoint_connectivity_pool_used"] is True
    assert handoff["endpoint_reactive_sonic_policy"] == (
        "FULL_POOL_DLC_PLUS_REACTIVE_WILSON_GF"
    )
    reactive_pool_path = (
        Path(selected.exploitation_directory)
        / handoff["endpoint_reactive_sonic_pool"]
    )
    assert reactive_pool_path.is_file()
    from matrix_smith import read_reactive_sonic_pool_artifact

    reactive_pool = read_reactive_sonic_pool_artifact(reactive_pool_path)
    assert reactive_pool.common_count == handoff["conserved_sonic_count"]
    assert len(reactive_pool.reactive_source_labels) == handoff["reactive_source_count"]
    assert len(reactive_pool.source_topology_ids) == 2
    assert (
        handoff["endpoint_candidate_selection"]
        == "DEFERRED_TO_INITIAL_HESSIAN_MODE_AND_CURVATURE_GATE"
    )
    assert handoff["conserved_sonic_count"] > 0
    assert handoff["reactive_source_count"] > 0
    standard_definition = json.loads(
        Path(selected.standard_ts_sonic_definition).read_text(encoding="utf-8")
    )
    assert (
        standard_definition["definition"]["primitive_source"]
        == "ORACLE_CONTRACT"
    )
    installed_standard = read_gic_definition_from_xyzin(
        Path(selected.exploitation_xyzin)
    )
    assert installed_standard.primitive_source == "ORACLE_CONTRACT"
    endpoint_candidate = read_gic_definition_from_xyzin(
        Path(selected.exploitation_directory)
        / handoff["endpoint_connectivity_candidate"]
    )
    assert endpoint_candidate.primitive_source == "ENDPOINT_CONNECTIVITY_SONIC_COMBINATION"
    endpoint_path = (
        Path(selected.exploitation_directory)
        / handoff["endpoint_connectivity_candidate"]
    )
    with pytest.raises(ValueError, match="admitted ORACLE contract"):
        coordinate_model_from_xyzin(
            endpoint_path, kind="sonic", task_regime="transition-state"
        )
    endpoint_model = coordinate_model_from_xyzin(
        endpoint_path,
        kind="sonic",
        task_regime="transition-state",
        allow_endpoint_connectivity_candidate=True,
    )
    assert len(endpoint_model.labels) == endpoint_candidate.target_rank


def test_keymaker_rejects_unbracketed_energy_maximum(tmp_path):
    root = Path(__file__).resolve().parents[1]
    records = root / "data" / "lcb26" / "l1_geometries" / "records"
    prepared = run_transition_state_guess_from_minima(
        tmp_path,
        records / "00490_2_tautomers_91bdfbe3c5.xyz",
        records / "00515_2hyp_88a81b6313.xyz",
        images=5,
        atom_mapping=(0, 1, 2, 3, 4, 9, 5, 6, 11, 7, 8, 10),
    )
    with pytest.raises(ValueError, match="not bracketed"):
        finalize_transition_state_guess_search(
            Path(prepared.output_directory) / "guess-manifest.json",
            (-99.0, -99.2, -99.4, -99.6, -99.8),
        )


def test_keymaker_prepares_exact_parallel_seven_point_scan_without_launch(tmp_path):
    root = Path(__file__).resolve().parents[1]
    records = root / "data" / "lcb26" / "l1_geometries" / "records"
    prepared_path = run_transition_state_guess_from_minima(
        tmp_path,
        records / "00490_2_tautomers_91bdfbe3c5.xyz",
        records / "00515_2hyp_88a81b6313.xyz",
        images=7,
        atom_mapping=(0, 1, 2, 3, 4, 9, 5, 6, 11, 7, 8, 10),
    )
    prepared_scan = prepare_transition_state_energy_scan(
        Path(prepared_path.output_directory) / "guess-manifest.json"
    )
    request = json.loads(Path(prepared_scan.request_path).read_text(encoding="utf-8"))

    assert request["method"] == "GFN2-xTB"
    assert request["options"] == ["--gfn", "2"]
    assert len(request["points"]) == 7
    assert request["resources"]["concurrent_jobs"] == 7
    assert prepared_scan.launch_plan.backend == "KEYMAKER/surface.scan.v1/xtb"
    assert prepared_scan.launch_plan.host == "local"
    assert prepared_scan.launch_plan.resources.maximum_threads == 7
    assert prepared_scan.launch_plan.resources.maximum_memory_gb == 7.0
    assert Path(prepared_scan.launch_plan_path).is_file()
    assert not any(
        (Path(point["workdir"]) / "xtb.out").exists() for point in request["points"]
    )


def test_keymaker_prepares_two_parallel_tier1_branches_without_launch(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = (
        root
        / "packages"
        / "matrix-oracle"
        / "src"
        / "matrix_oracle"
        / "data"
        / "examples"
        / "water_dimer.xyz"
    )
    start = read_xyz(source)
    start_path = tmp_path / "water-dimer-a.xyz"
    end_path = tmp_path / "water-dimer-b.xyz"
    write_xyz(start_path, start.atoms, start.coordinates_angstrom)
    write_xyz(
        end_path,
        start.atoms,
        np.vstack((start.coordinates_angstrom[3:], start.coordinates_angstrom[:3])),
    )
    path = run_transition_state_guess_from_minima(
        tmp_path / "project",
        start_path,
        end_path,
        images=7,
        atom_mapping=tuple(range(6)),
    )

    prepared = prepare_transition_state_relaxed_scan(
        Path(path.output_directory) / "guess-manifest.json"
    )
    request = json.loads(Path(prepared.request_path).read_text(encoding="utf-8"))

    assert request["branch_concurrency"] == 2
    assert request["resources"]["concurrent_jobs"] == 2
    assert any(
        Path(item["path"]).name == "ts_guess_relaxed_scan.py"
        for item in request["protected_inputs"]
    )
    assert any(
        Path(item["path"]).name == "TS_PRELIMINARY_EXPLORATION_PROTOCOL.md"
        for item in request["protected_inputs"]
    )
    assert prepared.launch_plan.resources.maximum_threads == 2
    assert prepared.launch_plan.resources.maximum_memory_gb == 2.0
    assert not (Path(prepared.request_path).parent / "forward").exists()
    assert not (Path(prepared.request_path).parent / "backward").exists()


def test_tier1_cartesian_scaffold_uses_local_tangent_and_active_convergence():
    manifest = {"selection_status": "REQUIRES_TIER1_ORTHOGONAL_RELAXATION"}

    assert relaxed_scan._uses_local_scaffold_tangent(manifest)
    settings = relaxed_scan._tier1_optimizer_settings(37)
    assert settings.max_steps == 37
    assert settings.freeze_inactive_sonic is True
    assert settings.convergence_profile == "geometry_seed"


def test_resolved_tier1_path_does_not_force_cartesian_scaffold():
    assert not relaxed_scan._uses_local_scaffold_tangent(
        {"selection_status": "PENDING_ENERGY_SCAN"}
    )


def test_exploration_orthogonal_model_uses_recentered_sonic_definition(
    tmp_path, monkeypatch
):
    frozen = SimpleNamespace(
        fragment_mode="NONE",
        gics=(
            SimpleNamespace(name="Q1", identifier="G1"),
            SimpleNamespace(name="Q2", identifier="G2"),
        ),
    )
    recentered = SimpleNamespace(fragment_mode="NONE", gics=frozen.gics)
    full = SimpleNamespace(
        labels=("Q1", "Q2"),
        directions_angstrom=np.asarray(
            (
                (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
            )
        ),
    )
    captured = {}

    monkeypatch.setattr(
        relaxed_scan,
        "analyze_structure",
        lambda *args, **kwargs: SimpleNamespace(status="PASS"),
    )
    monkeypatch.setattr(
        relaxed_scan, "write_oracle_sonic_contract_from_xyzin", lambda *args: None
    )
    monkeypatch.setattr(
        relaxed_scan, "write_exploration_coordinate_atlas_contract", lambda *args: None
    )
    monkeypatch.setattr(
        relaxed_scan,
        "recenter_sonic_definition_from_xyzin",
        lambda *args, **kwargs: recentered,
    )

    def coordinate_model(*args, **kwargs):
        captured["definition"] = kwargs["sonic_definition"]
        return full

    monkeypatch.setattr(relaxed_scan, "coordinate_model_from_xyzin", coordinate_model)
    monkeypatch.setattr(
        relaxed_scan,
        "evaluate_gic_values",
        lambda *args, **kwargs: np.zeros(2),
    )
    monkeypatch.setattr(
        relaxed_scan,
        "endpoint_path_coordinate_frame",
        lambda *args: SimpleNamespace(),
    )
    monkeypatch.setattr(
        relaxed_scan,
        "endpoint_path_orthogonal_basis",
        lambda *args: np.asarray(((0.0,), (1.0,))),
    )

    definition, model = relaxed_scan.build_exploration_orthogonal_model(
        tmp_path / "node.xyz",
        tmp_path / "node.xyzin",
        frozen,
        np.zeros((2, 3)),
        np.ones((2, 3)),
        path_tangent_sonic=np.asarray((1.0, 0.0)),
    )

    assert definition is recentered
    assert captured["definition"] is recentered
    assert model.sonic_definition is recentered


def test_tier1_branch_audit_requires_geometry_energy_and_profile_agreement(
    tmp_path, monkeypatch
):
    manifest_path = tmp_path / "guess-manifest.json"
    request_path = tmp_path / "relaxed-scan-request.json"
    result_path = tmp_path / "relaxed-scan-results.json"
    manifest_path.write_text(
        json.dumps(
            {
                "path_fractions": [index / 6.0 for index in range(7)],
                "endpoint_sonic_definitions": [
                    str(tmp_path / "endpoint-a.json"),
                    str(tmp_path / "endpoint-b.json"),
                ],
            }
        ),
        encoding="utf-8",
    )
    request_path.write_text(
        json.dumps(
            {
                "exploration_manifest": str(manifest_path),
                "branch_tolerance_angstrom": 1.0e-6,
            }
        ),
        encoding="utf-8",
    )
    profile = (-10.0, -9.8, -9.7, -9.8, -10.0)

    def write_result(backward_profile):
        directions = {
            name: {
                str(index): {"energy_hartree": float(energies[index - 1])}
                for index in range(1, 6)
            }
            for name, energies in (
                ("forward", profile),
                ("backward", backward_profile),
            )
        }
        result_path.write_text(
            json.dumps(
                {
                    "schema": relaxed_scan.TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA,
                    "request_path": str(request_path),
                    "all_images_converged": True,
                    "directions": directions,
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr(relaxed_scan, "read_molecular_symmetry", lambda path: object())
    monkeypatch.setattr(
        relaxed_scan,
        "_compare_complete_branches",
        lambda *args: (
            [],
            {
                "orientation": "SAME_PROGRESS",
                "same_unoriented_path": True,
                "maximum_rms_angstrom": 0.004,
                "path_rms_angstrom": 0.002,
                "symmetry_operation": "E",
            },
        ),
    )
    write_result(tuple(value + 1.0e-6 for value in profile))
    accepted = relaxed_scan.audit_transition_state_relaxed_scan_branches(result_path)
    assert accepted["status"] == "TIER1_BRANCHES_EQUIVALENT"
    assert all(accepted["checks"].values())

    mismatched = list(profile)
    mismatched[2] += 1.0e-4
    write_result(tuple(mismatched))
    rejected = relaxed_scan.audit_transition_state_relaxed_scan_branches(result_path)
    assert rejected["status"] == "TIER2_REQUIRED_BRANCH_DISAGREEMENT"
    assert rejected["checks"]["energy_equivalent"] is False
