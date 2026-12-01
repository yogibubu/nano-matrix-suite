"""SOOP through ordinary serialized SMITH and LINK realization interfaces."""
from pathlib import Path
import numpy as np
import pytest

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_fragments import write_fragment_build_section
from matrix_oracle import write_oracle_sonic_contract_from_xyzin
from matrix_smith import (write_gic_definition_from_oracle_contract,
    read_gic_definition_from_xyzin, evaluate_gic_values, build_gic_b_matrix,
    write_gicforge_build_sections, audit_soop_derivatives,
    analytic_primitive_hessian, audit_soop_geometric_validity)
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative
from matrix_link.internal_coordinates import nonlinear_internal_coordinate_step


def _rigid_cartesian_tangents(coordinates):
    xyz = np.asarray(coordinates, dtype=float)
    centered = xyz - xyz.mean(axis=0)
    columns = [np.tile(axis, (len(xyz), 1)).reshape(-1) for axis in np.eye(3)]
    columns.extend(np.cross(axis, centered).reshape(-1) for axis in np.eye(3))
    matrix = np.column_stack(columns)
    left, values, _ = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.count_nonzero(values > 1.0e-12 * values[0]))
    return left[:, :rank]


def test_smith_rejects_incomplete_oracle_soop_pool(tmp_path):
    from dataclasses import replace
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith.contracts import (
        GICForgeContractError, validate_complete_frozen_oracle_semantics,
    )

    source = Path(__file__).parent / "fixtures/lcb25/naphthalene.xyz"
    target = tmp_path / "naphthalene.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    contract = read_oracle_sonic_contract(target)
    assert contract.selective_out_of_plane_primitives
    with pytest.raises(GICForgeContractError, match="SOOP primitives are incomplete"):
        validate_complete_frozen_oracle_semantics(
            replace(contract, selective_out_of_plane_primitives=())
        )


def test_frozen_cyclic_partition_protocol():
    from matrix_chem.soop_contract import (
        CYCLIC_PARTITION_MANIFEST_SHA256, frozen_cyclic_partition_manifest,
    )

    manifest = frozen_cyclic_partition_manifest()
    assert len(CYCLIC_PARTITION_MANIFEST_SHA256) == 64
    assert manifest["status"] == "frozen"
    assert manifest["oracle"]["soop_centers"] == [3, 4]
    assert manifest["smith"]["cyclic_gaussian_u_fallback"] is False


def test_public_smith_builder_rejects_legacy_out_of_plane(tmp_path):
    source = Path(__file__).parent / "fixtures/test_molecules/molecules/uracil.inp"
    target = tmp_path / "uracil.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)

    with pytest.raises(ValueError, match="legacy out-of-plane is unsupported"):
        write_gicforge_build_sections(target, out_of_plane_model="legacy")


def test_soop_geometric_validity_tracks_frozen_frame_radius(tmp_path):
    from matrix_chem import read_enriched_xyz, read_oracle_sonic_contract

    source = Path(__file__).parent / "fixtures/test_molecules/molecules/uracil.inp"
    target = tmp_path / "uracil.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    contract = read_oracle_sonic_contract(target)
    reference = np.asarray(read_enriched_xyz(target).coordinates_angstrom, dtype=float)

    translated = reference + np.array([1.25, -0.75, 0.5])
    valid = audit_soop_geometric_validity(contract, translated)
    assert valid.status == "VALID"
    assert valid.atom_indices_zero_based == ()

    def rotate(angle_degree):
        angle = np.deg2rad(angle_degree)
        axis = np.array([1.0, 0.0, 0.0])
        cross = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
        )
        rotation = (
            np.eye(3) * np.cos(angle)
            + (1.0 - np.cos(angle)) * np.outer(axis, axis)
            + np.sin(angle) * cross
        )
        center = reference.mean(axis=0)
        return (reference - center) @ rotation.T + center

    warning = audit_soop_geometric_validity(
        contract,
        rotate(20.0),
        warning_angle_degree=10.0,
        failure_angle_degree=30.0,
    )
    assert warning.status == "WARN"
    assert warning.warning_primitive_ids

    invalid = audit_soop_geometric_validity(
        contract,
        rotate(45.0),
        warning_angle_degree=10.0,
        failure_angle_degree=30.0,
    )
    assert invalid.status == "INVALID"
    assert invalid.invalid_primitive_ids
    assert invalid.fragment_ids
    assert set(invalid.atom_indices_zero_based) == set(range(len(reference)))
    assert not invalid.scientific_validation_record().passed


def test_cubane_face_local_soop_closes_full_symmetry_chart(tmp_path):
    from matrix_chem import read_oracle_sonic_contract

    source = Path(__file__).parent / "fixtures/test_molecules/molecules/cubane.inp"
    target = tmp_path / "cubane.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    contract = read_oracle_sonic_contract(target)
    records = contract.selective_out_of_plane_primitives
    # Tetracoordinate cubane carbons use redundant valence angles for the
    # saturated local angular space.  ORACLE therefore emits only the 40
    # face-owned ring directions, not eight extra C--H umbrella records.
    assert len(records) == 40
    assert len({(p.center_atom, p.moving_atom, p.endocyclic_ring_ids) for p in records}) == 40
    assert sum(bool(p.endocyclic_ring_ids) for p in records) == 40
    assert all(len(p.endocyclic_ring_ids) == 1 for p in records if p.endocyclic)
    definition = write_gicforge_build_sections(
        target, symmetrize=True, out_of_plane_model="soop"
    )
    assert definition.target_rank == 42
    assert sum(p.function == "SOOP" for p in definition.primitives) == 3
    assert not any(p.function == "U" for p in definition.primitives)
    b = np.asarray(build_gic_b_matrix(definition).rows)
    assert np.linalg.matrix_rank(b) == 42
    assert np.linalg.cond(b / np.linalg.norm(b, axis=1)[:, None]) < 10


def test_saturated_center_selected_u_is_reexpressed_in_oracle_angles(tmp_path):
    from dataclasses import replace
    from matrix_smith.oracle_contract_consumer import (
        build_gic_definition_from_oracle_contract,
        load_validated_oracle_candidate_pool,
    )
    from matrix_smith.soop_definition import materialize_soop_definition

    source = tmp_path / "methane.xyz"
    source.write_text(
        "5\nmethane\nC 0 0 0\nH 0.629 0.629 0.629\n"
        "H -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\n"
        "H 0.629 -0.629 -0.629\n",
        encoding="utf-8",
    )
    target = tmp_path / "methane.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    pool = load_validated_oracle_candidate_pool(target)
    reference = build_gic_definition_from_oracle_contract(
        target, symmetrize=False, materialize_soop=False
    )
    assert not pool.contract.selective_out_of_plane_primitives
    candidate = next(item for item in pool.candidates if item.function == "U")
    u_primitive = candidate
    bend_indices = [
        index for index, gic in enumerate(reference.gics) if gic.family == "BEND"
    ]
    provisional = None
    for index in bend_indices:
        gics = list(reference.gics)
        gics[index] = replace(
            gics[index], family="OUT_OF_PLANE", primitive_id=u_primitive.identifier,
            coefficients=((u_primitive.identifier, 1.0),),
        )
        trial = replace(
            reference,
            primitives=(*reference.primitives, u_primitive),
            gics=tuple(gics),
        )
        if np.linalg.matrix_rank(np.asarray(build_gic_b_matrix(trial).rows)) == 9:
            provisional = trial
            break
    assert provisional is not None
    frozen = materialize_soop_definition(provisional, pool.contract)
    assert len(frozen.gics) == frozen.target_rank == 9
    assert not any(item.function in {"U", "IMPD"} for item in frozen.primitives)
    assert np.linalg.matrix_rank(np.asarray(build_gic_b_matrix(frozen).rows)) == 9


@pytest.mark.parametrize(
    ("fixture", "structural_class", "maximum_condition"),
    (
        ("lcb25/naphthalene.xyz", "fused", 15.0),
        ("test_molecules/molecules/norbornane.inp", "bridged", 15.0),
        ("test_molecules/molecules/spiro.inp", "spiro", 15.0),
        ("test_molecules/molecules/cyclottane.inp", "macrocycle", 15.0),
        ("golden_corpus/formic_acid_water.xyz", "weak_fragment", 20.0),
    ),
)
def test_hard_structural_soop_corpus_is_full_rank_and_conditioned(
    tmp_path, fixture, structural_class, maximum_condition
):
    source = Path(__file__).parent / "fixtures" / fixture
    target = tmp_path / f"{structural_class}.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    frozen = write_gicforge_build_sections(
        target, symmetrize=True, out_of_plane_model="soop"
    )
    b_matrix = np.asarray(build_gic_b_matrix(frozen).rows, dtype=float)
    normalized = b_matrix / np.linalg.norm(b_matrix, axis=1)[:, None]
    assert np.linalg.matrix_rank(b_matrix, tol=1.0e-9) == frozen.target_rank
    assert np.linalg.cond(normalized) < maximum_condition
    assert any(primitive.function == "SOOP" for primitive in frozen.primitives)


@pytest.fixture(scope="module")
def definition(tmp_path_factory):
    target = tmp_path_factory.mktemp("soop-runtime")/"uracil.xyzin"
    source = Path(__file__).parent/"fixtures/test_molecules/molecules/uracil.inp"
    preprocess_to_enriched_xyz(source,target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    written = write_gic_definition_from_oracle_contract(target,out_of_plane_model="soop")
    restored = read_gic_definition_from_xyzin(target)
    assert restored.primitives == written.primitives
    assert restored.gics == written.gics
    return restored


def test_full_definition_roundtrip_and_analytic_derivatives(definition):
    d = definition
    assert len(d.gics)==30
    assert sum(p.function=="SOOP" for p in d.primitives)==9
    assert not any(p.function=="U" for p in d.primitives)
    assert any(row == "SOOP_FINAL_RANK=30" for row in d.semantic_diagnostics)
    assert any(row.startswith("SOOP_FINAL_NORMALIZED_CONDITION=")
               for row in d.semantic_diagnostics)
    xyz=np.array(d.reference_coordinates_angstrom)
    xyz[-1,2]+=.01  # Evaluate away from the planar reference, without re-freezing.
    b=np.array(build_gic_b_matrix(d,coordinates_angstrom=xyz).rows)
    assert np.linalg.matrix_rank(b)==30
    np.testing.assert_allclose(
        b @ _rigid_cartesian_tangents(xyz), 0.0, atol=2.0e-10, rtol=0.0
    )
    assert "SOOP_SOURCE_POOL=ORACLE_PHYSICAL_SOOP_ONLY" in d.semantic_diagnostics
    assert "SOOP_PROVISIONAL_U_COMPLETION=DISABLED" in d.semantic_diagnostics
    bp=build_sparse_gic_b_matrix_derivative(d,coordinates_angstrom=xyz,parallel_workers=0)
    assert not bp.numerical_fallback_primitives
    eps=1e-6
    numerical=np.column_stack([(evaluate_gic_values(d,coordinates_angstrom=xyz+eps*e.reshape(xyz.shape))-
                               evaluate_gic_values(d,coordinates_angstrom=xyz-eps*e.reshape(xyz.shape)))/(2*eps)
                               for e in np.eye(xyz.size)])
    np.testing.assert_allclose(b,numerical,atol=2e-8,rtol=1e-7)
    weights=np.zeros(30)
    for i,gic in enumerate(d.gics):
        if gic.name.startswith("SOOP"):
            weights[i]=1.
    np.testing.assert_array_equal(bp.contract_internal_gradient(weights),0.)


def test_soop_derivative_audit_spans_planar_and_quasi_planar_geometries(definition):
    reference = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
    quasi_planar = reference.copy()
    quasi_planar[-1, 2] += 0.01
    audit = audit_soop_derivatives(
        definition,
        {
            "symmetric_planar_reference": reference,
            "quasi_planar": quasi_planar,
        },
        gradient_tolerance=2.0e-8,
        hessian_tolerance=1.0e-10,
    )
    assert audit.passed
    assert {row.geometry for row in audit.rows} == {
        "symmetric_planar_reference",
        "quasi_planar",
    }
    assert audit.max_gradient_error < 2.0e-8
    assert audit.max_hessian_error == 0.0
    telemetry = audit.scientific_validation_record().to_dict()
    assert telemetry["owner"] == "SMITH"
    assert telemetry["status"] == "PASS"
    assert telemetry["context"]["geometry_count"] == 2
    soop = next(p for p in definition.primitives if p.function == "SOOP")
    np.testing.assert_array_equal(
        analytic_primitive_hessian(soop, quasi_planar),
        np.zeros((quasi_planar.size, quasi_planar.size)),
    )


def test_sonic_b_derivative_ensemble_is_reproducible(definition):
    from matrix_smith import audit_gic_b_matrix_ensemble

    first = audit_gic_b_matrix_ensemble(definition, sample_count=3, seed=90210)
    second = audit_gic_b_matrix_ensemble(definition, sample_count=3, seed=90210)
    assert first.passed
    assert first == second


def test_frozen_soop_rows_are_affine_under_seeded_random_displacements(definition):
    reference = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
    reference_values = evaluate_gic_values(definition, coordinates_angstrom=reference)
    reference_b = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=reference).rows,
        dtype=float,
    )
    primitive_by_id = {
        primitive.identifier: primitive for primitive in definition.primitives
    }
    soop_indices = tuple(
        index
        for index, gic in enumerate(definition.gics)
        if all(
            primitive_by_id[primitive_id].function == "SOOP"
            for primitive_id, _coefficient in (
                gic.coefficients or ((gic.primitive_id, 1.0),)
            )
        )
    )
    assert soop_indices
    generator = np.random.default_rng(20260923)
    for scale in np.geomspace(1.0e-7, 3.0e-2, 16):
        displacement = generator.normal(size=reference.shape)
        displacement *= scale / np.linalg.norm(displacement)
        displaced = reference + displacement
        values = evaluate_gic_values(definition, coordinates_angstrom=displaced)
        b_matrix = np.asarray(
            build_gic_b_matrix(definition, coordinates_angstrom=displaced).rows,
            dtype=float,
        )
        np.testing.assert_allclose(
            values[list(soop_indices)] - reference_values[list(soop_indices)],
            reference_b[list(soop_indices)] @ displacement.reshape(-1),
            atol=2.0e-14,
            rtol=2.0e-13,
        )
        np.testing.assert_array_equal(
            b_matrix[list(soop_indices)], reference_b[list(soop_indices)]
        )


@pytest.mark.parametrize("coordinate",[15,24,29])
def test_link_realizes_finite_soop_steps(definition,coordinate):
    xyz=np.array(definition.reference_coordinates_angstrom)
    target=evaluate_gic_values(definition)
    target[coordinate]+=.03
    def evaluate(x):
        return evaluate_gic_values(definition,coordinates_angstrom=x),np.array(build_gic_b_matrix(definition,coordinates_angstrom=x).rows)
    result=nonlinear_internal_coordinate_step(xyz,target,evaluate)
    assert result.converged
    assert np.max(abs(result.residual))<1e-9


def test_hessian_transport_retains_nonzero_gradient_curvature(definition):
    from matrix_architect import cartesian_hessian_to_internal
    from matrix_architect.multilevel import BOHR_TO_ANGSTROM
    xyz=np.array(definition.reference_coordinates_angstrom)
    xyz[-1,2]+=.02
    b=np.array(build_gic_b_matrix(definition,coordinates_angstrom=xyz).rows)
    bp=build_sparse_gic_b_matrix_derivative(definition,coordinates_angstrom=xyz,parallel_workers=0)
    assert not bp.numerical_fallback_primitives
    gq=np.linspace(-.02,.03,len(definition.gics))
    hq=np.diag(np.linspace(.1,1.,len(definition.gics)))
    curvature=bp.contract_internal_gradient(gq)
    assert np.linalg.norm(curvature)>1e-5
    gx=b.T@gq
    hx=b.T@hq@b+curvature
    restored,audit=cartesian_hessian_to_internal(definition,xyz,
        gx*BOHR_TO_ANGSTROM,hx*BOHR_TO_ANGSTROM**2,b_derivative_workers=0)
    np.testing.assert_allclose(restored,hq,atol=1e-10,rtol=1e-9)
    assert audit['relative_cartesian_reconstruction_error']<1e-10


def test_default_soop_chart_handles_fused_rings_and_d2h_lifecycle(tmp_path):
    """The public default closes fused rings and reframes a symmetry task block."""
    from matrix_chem import read_enriched_xyz, read_oracle_sonic_contract
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        chart_lifecycle_controller_from_xyzin,
        coordinate_model_from_xyzin,
        internal_from_cartesian_jacobian,
        transport_internal_hessian,
    )
    from matrix_link.optimizer import (
        OptimizerEvaluation,
        _apply_chart_lifecycle_transition,
    )
    from matrix_link.scan import PointEvaluationResult
    from matrix_smith import build_ring_soop_displacements

    source = Path(__file__).parent / "fixtures/lcb25/naphthalene.xyz"
    target = tmp_path / "naphthalene.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    oracle_contract = read_oracle_sonic_contract(target)
    reference_geometry = np.asarray(
        read_enriched_xyz(target).coordinates_angstrom, dtype=float
    )
    ring_plan = build_ring_soop_displacements(
        oracle_contract,
        reference_geometry,
        target_rank=6,
    )
    records = {
        primitive.identifier: primitive
        for primitive in oracle_contract.selective_out_of_plane_primitives
    }
    ordered = [records[identifier] for identifier in ring_plan.primitive_ids]
    for column, name in enumerate(ring_plan.names):
        ring_id = int(name.split("RING", 1)[1].split("_", 1)[0])
        ring = oracle_contract.primary_topology.rings[ring_id - 1]
        ring_xyz = reference_geometry[np.asarray(ring, dtype=int) - 1]
        normal = np.cross(
            ring_xyz - ring_xyz.mean(axis=0),
            np.roll(ring_xyz, -1, axis=0) - ring_xyz.mean(axis=0),
        ).sum(axis=0)
        normal /= np.linalg.norm(normal)
        for center in ring:
            indices = [
                index
                for index, primitive in enumerate(ordered)
                if primitive.center_atom == center
                and ring_id in primitive.endocyclic_ring_ids
            ]
            assert len(indices) == 2
            oriented = [
                ring_plan.coefficients[index, column]
                * float(np.dot(ordered[index].normal, normal))
                for index in indices
            ]
            np.testing.assert_allclose(oriented[0], oriented[1], atol=1.0e-14)
    shared = {}
    for index, primitive in enumerate(ordered):
        shared.setdefault((primitive.center_atom, primitive.moving_atom), []).append(index)
    shared = [indices for indices in shared.values() if len(indices) == 2]
    assert shared
    for indices in shared:
        assert {ordered[index].endocyclic_ring_ids for index in indices} == {(1,), (2,)}
        for index in indices:
            ring_id = ordered[index].endocyclic_ring_ids[0]
            assert any(
                abs(ring_plan.coefficients[index, column]) > 1.0e-14
                and ring_plan.names[column].startswith(f"SOOP_RING{ring_id:04d}_")
                for column in range(len(ring_plan.names))
            )
    fused = write_gicforge_build_sections(
        target, symmetrize=True, out_of_plane_model="soop"
    )
    assert fused.point_group.upper() == "D2H"
    assert fused.target_rank == 48
    assert sum(p.function == "SOOP" for p in fused.primitives) == 15
    assert not any(p.function == "U" for p in fused.primitives)
    assert (
        "SOOP_COUPLED_RING_REDUCTION="
        "JOINT_ENDO_EXO_PER_COMPONENT_ORBIT_THEN_IRREP"
        in fused.semantic_diagnostics
    )
    coupled_domains = tuple(
        record
        for record in fused.semantic_diagnostics
        if record.startswith("SOOP_COUPLED_RING_DOMAIN=")
    )
    assert len(coupled_domains) == 1
    assert "RINGS=1,2" in coupled_domains[0]
    assert "ATTACHED_EXO=8" in coupled_domains[0]
    b = np.asarray(build_gic_b_matrix(fused).rows)
    assert np.linalg.matrix_rank(b, tol=1.0e-9) == 48

    active = coordinate_model_from_xyzin(
        target,
        kind="sonic",
        sonic_definition=fused,
        task_regime="MINIMUM",
    )
    assert len(active.labels) < fused.target_rank
    controller = chart_lifecycle_controller_from_xyzin(
        target,
        run_dir=tmp_path / "run",
        coordinate_model=active,
        stationary_point="minimum",
        smith_refresh_interval=1,
    )
    geometry = read_enriched_xyz(target)
    atoms = tuple(geometry.atoms)
    reference = np.asarray(geometry.coordinates_angstrom, dtype=float)
    controller.validate_initial_chart(
        atoms,
        reference,
        active,
        task_regime="MINIMUM",
    )
    direction = np.asarray(active.directions_angstrom[0], dtype=float)
    direction /= np.linalg.norm(direction)
    accepted = reference + 2.0e-4 * direction.reshape(reference.shape)
    transition = controller.evaluate_accepted_geometry(
        atoms, accepted, accepted_step_index=1
    )
    assert transition.status == "REFRAMED"
    assert transition.current.epoch == 1
    assert transition.current.candidate.identity.target_rank == 48
    assert np.linalg.matrix_rank(transition.current.candidate.b_matrix, tol=1.0e-9) == 48
    np.testing.assert_allclose(
        transition.current.candidate.reference_coordinates_angstrom,
        accepted,
        atol=0.0,
        rtol=0.0,
    )
    assert transition.current.candidate.identity.smith_definition_sha256 != (
        transition.previous.candidate.identity.smith_definition_sha256
    )
    settings = OptimizerSettings(stationary_point="minimum")
    service = GeometryEvaluationService(
        xyzin_path=target,
        run_dir=tmp_path / "service",
        coordinate_model=active,
        settings=settings,
    )
    current = OptimizerEvaluation(
        q=np.zeros(len(active.labels)),
        coordinates_angstrom=accepted,
        result=PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=-1.0,
        ),
    )
    old_cartesian_from_q = service.coordinate_directions(accepted).T
    old_b_matrix = internal_from_cartesian_jacobian(old_cartesian_from_q)
    old_hessian = np.eye(len(active.labels))
    next_model, _current, _q, next_hessian, status, _inactive = (
        _apply_chart_lifecycle_transition(
            service,
            current,
            old_hessian,
            transition,
            settings,
        )
    )
    assert status == "chart_epoch_hessian_transported"
    assert next_hessian.shape == (len(next_model.labels), len(next_model.labels))
    expected_hessian = transport_internal_hessian(
        old_hessian,
        old_b_matrix,
        np.asarray(next_model.directions_angstrom, dtype=float).T,
    )
    np.testing.assert_allclose(next_hessian, expected_hessian, atol=1.0e-12)
    np.testing.assert_allclose(next_hessian, next_hessian.T, atol=1.0e-12)
    assert np.min(np.linalg.eigvalsh(next_hessian)) > 0.0


def test_macrocycle_two_mode_soop_pseudorotation_trajectory(tmp_path):
    source = (
        Path(__file__).parent
        / "fixtures/test_molecules/molecules/cyclottane.inp"
    )
    target = tmp_path / "cyclooctane.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    definition = write_gicforge_build_sections(
        target,
        symmetrize=False,
        out_of_plane_model="soop",
    )
    primitive_by_id = {
        primitive.identifier: primitive for primitive in definition.primitives
    }
    soop_indices = tuple(
        index
        for index, coordinate in enumerate(definition.gics)
        if all(
            primitive_by_id[primitive_id].function == "SOOP"
            for primitive_id, _coefficient in (
                coordinate.coefficients or ((coordinate.primitive_id, 1.0),)
            )
        )
    )
    assert len(soop_indices) >= 2
    active = soop_indices[:2]
    reference = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
    reference_values = evaluate_gic_values(definition, coordinates_angstrom=reference)
    current = reference.copy()

    def evaluate(coordinates):
        return (
            evaluate_gic_values(definition, coordinates_angstrom=coordinates),
            np.asarray(
                build_gic_b_matrix(
                    definition,
                    coordinates_angstrom=coordinates,
                ).rows
            ),
        )

    realized = []
    for phase in np.linspace(0.0, 2.0 * np.pi, 9):
        requested = reference_values.copy()
        requested[active[0]] += 0.015 * np.cos(phase)
        requested[active[1]] += 0.015 * np.sin(phase)
        step = nonlinear_internal_coordinate_step(
            current,
            requested,
            evaluate,
        )
        assert step.converged
        assert np.max(np.abs(step.residual)) < 1.0e-9
        current = np.asarray(step.coordinates_angstrom, dtype=float)
        values, b_matrix = evaluate(current)
        assert np.linalg.matrix_rank(b_matrix, tol=1.0e-9) == definition.target_rank
        realized.append(values[list(active)] - reference_values[list(active)])

    realized = np.asarray(realized)
    assert np.max(np.linalg.norm(np.diff(realized, axis=0), axis=1)) < 0.02
    np.testing.assert_allclose(realized[0], realized[-1], atol=1.0e-9, rtol=0.0)


@pytest.mark.parametrize(
    "source_name,point_group,target_rank,soop_count",
    [
        ("azulene.inp", "C2V", 48, 15),
        ("pyrene.inp", "D2H", 72, 23),
    ],
)
def test_soop_fused_polycycles_remain_well_conditioned(
    tmp_path, source_name, point_group, target_rank, soop_count
):
    """Ring-local SOOP assembly must not collapse condensed polycycles."""
    source = Path(__file__).parent / "fixtures/test_molecules/molecules" / source_name
    target = tmp_path / f"{Path(source_name).stem}.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    definition = write_gicforge_build_sections(
        target, symmetrize=True, out_of_plane_model="soop"
    )
    assert definition.point_group.upper() == point_group
    assert definition.target_rank == target_rank
    assert sum(p.function == "SOOP" for p in definition.primitives) == soop_count
    b = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    assert np.linalg.matrix_rank(b, tol=1.0e-9) == target_rank
    normalized = b / np.linalg.norm(b, axis=1)[:, None]
    assert np.linalg.cond(normalized) < 50.0
