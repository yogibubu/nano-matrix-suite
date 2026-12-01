from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from matrix_core import (
    CALCULATION_AUTHORIZATION_BUNDLE_ENV,
    CalculationResources,
    authorize_calculation_launch,
    build_calculation_launch_plan,
    write_calculation_authorization_bundle,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _authorized_synthetic_evaluator(tmp_path, monkeypatch):
    source = tmp_path / "authorized-chart-lifecycle-test.inp"
    source.write_text("synthetic chart lifecycle evaluator\n", encoding="utf-8")
    plan = build_calculation_launch_plan(
        backend="pytest/chart-lifecycle-synthetic",
        input_path=source,
        command=("pytest-chart-lifecycle", str(source)),
        resources=CalculationResources(
            process_count=4,
            threads_per_process=4,
            memory_per_job_gb=4.0,
            concurrent_jobs=4,
        ),
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
        authorized_by="pytest",
    )
    bundle = write_calculation_authorization_bundle(
        tmp_path / "calculation-authorization.json",
        plan,
        authorization,
    )
    monkeypatch.setenv(CALCULATION_AUTHORIZATION_BUNDLE_ENV, str(bundle))


class _KeepOracle:
    def __init__(self, contract: str, topology: str) -> None:
        self.contract = contract
        self.topology = topology
        self.calls = 0

    def assess_accepted_geometry(self, snapshot, atoms, coordinates_angstrom):
        from matrix_link import OracleChartDecision

        self.calls += 1
        return OracleChartDecision(
            action="KEEP",
            task_regime=snapshot.candidate.identity.task_regime,
            reason="UNIT_TEST_KEEP",
            oracle_contract_sha256=self.contract,
            oracle_topology_sha256=self.topology,
            persistence_certificate="",
        )

    def commit_rebuild(self, decision) -> None:
        raise AssertionError("KEEP must not be committed as a rebuild")


class _NeverSmith:
    def rebuild_chart(self, decision, snapshot, atoms, coordinates_angstrom):
        raise AssertionError("SMITH must not run for KEEP")


class _RebuildOnceOracle(_KeepOracle):
    def __init__(self, old_contract: str, new_contract: str, topology: str) -> None:
        super().__init__(old_contract, topology)
        self.new_contract = new_contract
        self.commits = 0

    def assess_accepted_geometry(self, snapshot, atoms, coordinates_angstrom):
        from matrix_link import OracleChartDecision

        self.calls += 1
        if self.commits == 0:
            return OracleChartDecision(
                action="REBUILD",
                task_regime="MINIMUM",
                reason="UNIT_TEST_PERSISTENT_CHANGE",
                oracle_contract_sha256=self.new_contract,
                oracle_topology_sha256=self.topology,
                persistence_certificate="f" * 64,
            )
        return OracleChartDecision(
            action="KEEP",
            task_regime="MINIMUM",
            reason="UNIT_TEST_NEW_IDENTITY_STABLE",
            oracle_contract_sha256=self.new_contract,
            oracle_topology_sha256=self.topology,
            persistence_certificate="",
        )

    def commit_rebuild(self, decision) -> None:
        assert decision.oracle_contract_sha256 == self.new_contract
        self.contract = self.new_contract
        self.commits += 1


class _ScaledSmith:
    def rebuild_chart(self, decision, snapshot, atoms, coordinates_angstrom):
        from matrix_link import ChartCandidate, ChartIdentity, OptimizerCoordinateModel

        directions = 0.5 * np.asarray(
            snapshot.candidate.coordinate_model.directions_angstrom,
            dtype=float,
        )
        model = OptimizerCoordinateModel(
            kind="cartesian",
            labels=snapshot.candidate.coordinate_model.labels,
            directions_angstrom=directions,
            metric_diagonal=np.sum(directions * directions, axis=1),
        )
        b_matrix = np.linalg.pinv(directions.T)
        return ChartCandidate(
            identity=ChartIdentity(
                task_regime=decision.task_regime,
                atom_order_sha256=snapshot.candidate.identity.atom_order_sha256,
                oracle_contract_sha256=decision.oracle_contract_sha256,
                oracle_topology_sha256=decision.oracle_topology_sha256,
                smith_definition_sha256="d" * 64,
                target_rank=len(model.labels),
            ),
            coordinate_model=model,
            reference_coordinates_angstrom=coordinates_angstrom,
            b_matrix=b_matrix,
        )


class _UnavailableSmith:
    def rebuild_chart(self, decision, snapshot, atoms, coordinates_angstrom):
        from matrix_link import ChartCandidateUnavailable

        raise ChartCandidateUnavailable("UNIT_TEST_EXACT_RANK_UNAVAILABLE")


def _synthetic_h2_case(tmp_path: Path, *, fail_above: float | None = None):
    from matrix_link import OptimizerCoordinateModel

    xyzin = tmp_path / "h2.xyzin"
    xyzin.write_text(
        "2\nH2\nH -0.350000 0.0 0.0\nH 0.350000 0.0 0.0\n",
        encoding="utf-8",
    )
    evaluator = tmp_path / "point.py"
    lines = [
        "import json, sys",
        "from pathlib import Path",
        "xyz, out = Path(sys.argv[1]), Path(sys.argv[2])",
        "rows = xyz.read_text(encoding='utf-8').splitlines()[2:4]",
        "x1, x2 = (float(row.split()[1]) for row in rows)",
        "bond = x2 - x1",
    ]
    if fail_above is not None:
        lines.extend([f"if bond > {fail_above!r}:", "    raise SystemExit(2)"])
    lines.extend(
        [
            "delta = bond - 0.9",
            "payload = {",
            " 'schema': 'oracle.link.point_result.v1',",
            " 'point_index': int(sys.argv[3]),",
            " 'displacement': 0.0,",
            " 'energy_hartree': delta * delta,",
            " 'gradient_hartree_per_bohr': [-2*delta*0.52917721092, 0, 0, 2*delta*0.52917721092, 0, 0],",
            "}",
            "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
        ]
    )
    evaluator.write_text("\n".join(lines) + "\n", encoding="utf-8")
    directions = np.asarray([[-0.5, 0.0, 0.0, 0.5, 0.0, 0.0]])
    model = OptimizerCoordinateModel(
        kind="cartesian",
        labels=("R(H1,H2)",),
        directions_angstrom=directions,
        metric_diagonal=np.asarray([0.5]),
    )
    return xyzin, evaluator, model


def _controller(model, coordinates, oracle, smith, *, smith_refresh_interval=0):
    from matrix_link import (
        ChartCandidate,
        ChartIdentity,
        ChartLifecycleController,
        ChartSnapshot,
        atom_order_sha256,
    )

    candidate = ChartCandidate(
        identity=ChartIdentity(
            task_regime="MINIMUM",
            atom_order_sha256=atom_order_sha256(("H", "H")),
            oracle_contract_sha256=oracle.contract,
            oracle_topology_sha256=oracle.topology,
            smith_definition_sha256="e" * 64,
            target_rank=1,
        ),
        coordinate_model=model,
        reference_coordinates_angstrom=coordinates,
        b_matrix=np.linalg.pinv(model.directions_angstrom.T),
    )
    return ChartLifecycleController(
        ChartSnapshot(0, candidate),
        oracle=oracle,
        smith=smith,
        smith_refresh_interval=smith_refresh_interval,
    )


def test_periodic_smith_refresh_keeps_oracle_identity_and_starts_new_epoch(tmp_path):
    _xyzin, _evaluator, model = _synthetic_h2_case(tmp_path)
    coordinates = np.asarray([[-0.35, 0.0, 0.0], [0.35, 0.0, 0.0]])
    oracle = _KeepOracle("a" * 64, "b" * 64)
    controller = _controller(
        model,
        coordinates,
        oracle,
        _ScaledSmith(),
        smith_refresh_interval=1,
    )

    result = controller.evaluate_accepted_geometry(
        ("H", "H"),
        coordinates,
        accepted_step_index=1,
    )

    assert result.status == "SMITH_REFRESH"
    assert result.coordinate_changed is True
    assert result.requires_commit is True
    assert result.previous.epoch == 0
    assert result.current.epoch == 1
    assert result.current.candidate.identity.oracle_contract_sha256 == "a" * 64
    assert result.current.candidate.identity.oracle_topology_sha256 == "b" * 64
    controller.commit_transition(result)
    assert controller.snapshot.epoch == 1
    assert oracle.calls == 1


def test_unavailable_rebuild_candidate_preserves_current_chart_without_commit(tmp_path):
    xyzin, _evaluator, model = _synthetic_h2_case(tmp_path)
    assert xyzin.is_file()
    coordinates = np.asarray([[-0.35, 0.0, 0.0], [0.35, 0.0, 0.0]])
    oracle = _RebuildOnceOracle("a" * 64, "c" * 64, "b" * 64)
    controller = _controller(model, coordinates, oracle, _UnavailableSmith())
    previous = controller.snapshot

    result = controller.evaluate_accepted_geometry(("H", "H"), coordinates)

    assert result.status == "REBUILD_DEFERRED"
    assert result.decision.action == "REBUILD"
    assert result.previous is result.current is previous
    assert result.coordinate_changed is False
    assert result.requires_commit is False
    assert "UNIT_TEST_EXACT_RANK_UNAVAILABLE" in result.reason
    assert controller.snapshot is previous
    assert oracle.commits == 0


def test_unavailable_rebuild_fails_closed_when_fixed_chart_is_invalid(
    tmp_path,
    monkeypatch,
):
    from matrix_link import ChartLifecycleError

    xyzin, _evaluator, model = _synthetic_h2_case(tmp_path)
    assert xyzin.is_file()
    coordinates = np.asarray([[-0.35, 0.0, 0.0], [0.35, 0.0, 0.0]])
    oracle = _RebuildOnceOracle("a" * 64, "c" * 64, "b" * 64)
    controller = _controller(model, coordinates, oracle, _UnavailableSmith())
    monkeypatch.setattr(
        controller,
        "_revalidate_fixed_ts_chart",
        lambda *_args: (None, "UNIT_TEST_FIXED_CHART_INVALID", False),
    )

    with pytest.raises(
        ChartLifecycleError,
        match="cannot replace a numerically invalid fixed chart",
    ):
        controller.evaluate_accepted_geometry(("H", "H"), coordinates)


def test_smith_contract_rejection_is_a_typed_unavailable_candidate(
    tmp_path,
    monkeypatch,
):
    from matrix_link import (
        ChartCandidateUnavailable,
        OracleChartDecision,
        SmithXyzinChartRebuilder,
    )
    from matrix_smith import GICForgeContractError

    artifact = tmp_path / "candidate.xyzin"
    artifact.write_text("1\ncandidate\nH 0 0 0\n", encoding="utf-8")
    rebuilder = SmithXyzinChartRebuilder(
        lambda _decision, _atoms, _coordinates: artifact
    )
    decision = OracleChartDecision(
        action="REBUILD",
        task_regime="TRANSITION_STATE",
        reason="UNIT_TEST_REBUILD",
        oracle_contract_sha256="a" * 64,
        oracle_topology_sha256="b" * 64,
        persistence_certificate="c" * 64,
    )

    def reject_candidate(*_args, **_kwargs):
        raise GICForgeContractError("UNIT_TEST_CONDITION_GATE")

    monkeypatch.setattr("matrix_smith.write_gicforge_build_sections", reject_candidate)
    with pytest.raises(
        ChartCandidateUnavailable,
        match="UNIT_TEST_CONDITION_GATE",
    ):
        rebuilder.rebuild_chart(
            decision,
            object(),
            ("H",),
            np.zeros((1, 3)),
        )


def _full_lifecycle_service(
    tmp_path: Path,
    source: Path,
    *,
    stationary_point: str,
):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        chart_lifecycle_controller_from_xyzin,
        coordinate_model_from_xyzin,
    )
    from matrix_link.optimizer import _lifecycle_task_coordinate_model
    from matrix_oracle import (
        write_oracle_sonic_contract_from_xyzin,
        write_oracle_transition_state_geometry_contract_from_xyzin,
    )
    from matrix_smith import write_gicforge_build_sections

    case = tmp_path / source.stem
    case.mkdir()
    xyzin = case / f"{source.stem}.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    if stationary_point == "transition_state":
        write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        fragment_context=stationary_point,
    )
    labels = tuple(gic.name or gic.identifier for gic in definition.gics)
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        coordinates=labels,
        sonic_definition=definition,
    )
    controller = chart_lifecycle_controller_from_xyzin(
        xyzin,
        run_dir=case / "lifecycle",
        coordinate_model=model,
        stationary_point=stationary_point,
    )
    settings = OptimizerSettings(stationary_point=stationary_point)
    runtime_model, inactive_labels = _lifecycle_task_coordinate_model(
        model,
        settings,
        np.asarray(definition.reference_coordinates_angstrom, dtype=float),
        xyzin_path=xyzin,
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=case / "service",
        coordinate_model=runtime_model,
        settings=settings,
    )
    return definition, model, runtime_model, inactive_labels, controller, service


def test_optimizer_assesses_only_accepted_steps(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin, evaluator, model = _synthetic_h2_case(tmp_path, fail_above=1.05)
    # Exercise rejection independently of the force-adaptive trust radius.
    marker = tmp_path / "failed-once"
    source = evaluator.read_text(encoding="utf-8")
    source = source.replace("delta = bond", f"marker = Path({str(marker)!r})\nif abs(bond - 0.7) > 1.e-6 and not marker.exists():\n    marker.write_text('failed')\n    raise SystemExit(2)\ndelta = bond")
    evaluator.write_text(source, encoding="utf-8")
    coordinates = np.asarray([[-0.35, 0.0, 0.0], [0.35, 0.0, 0.0]])
    oracle = _KeepOracle("a" * 64, "b" * 64)
    controller = _controller(model, coordinates, oracle, _NeverSmith())
    result = optimize_geometry(
        xyzin,
        run_dir=tmp_path / "accepted-only",
        coordinate_model=model,
        allow_non_sonic_coordinates=True,  # Synthetic chart-controller fixture.
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(max_steps=10, trust_radius=0.3, max_trust_radius=0.3),
        initial_hessian=np.asarray([[0.8]]),
        chart_lifecycle_controller=controller,
    )

    accepted = sum(item.status.startswith("accepted") for item in result.iterations)
    assert marker.is_file()
    assert any(item.status.startswith("rejected") for item in result.iterations)
    assert oracle.calls == accepted
    assert len(result.chart_lifecycle_events) == accepted


def test_optimizer_rebases_and_serializes_a_valid_chart_epoch(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin, evaluator, model = _synthetic_h2_case(tmp_path)
    coordinates = np.asarray([[-0.35, 0.0, 0.0], [0.35, 0.0, 0.0]])
    oracle = _RebuildOnceOracle("a" * 64, "c" * 64, "b" * 64)
    controller = _controller(model, coordinates, oracle, _ScaledSmith())
    result = optimize_geometry(
        xyzin,
        run_dir=tmp_path / "epoch",
        coordinate_model=model,
        allow_non_sonic_coordinates=True,  # Synthetic chart-controller fixture.
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(max_steps=10, trust_radius=0.15),
        initial_hessian=np.asarray([[0.8]]),
        chart_lifecycle_controller=controller,
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert oracle.commits == 1
    assert controller.snapshot.epoch == 1
    assert summary["chart_lifecycle"][0]["status"] == "REBUILT"
    assert summary["chart_lifecycle"][0]["current_epoch"] == 1
    assert any(item["chart_epoch"] == 1 for item in summary["iterations"])
    assert any(
        "cross_epoch_secant_skipped" in item["hessian_update_status"]
        for item in summary["iterations"]
    )
    assert summary["optimization_task_subspace"] == {
        "active_count": 1,
        "active_labels": ["R(H1,H2)"],
        "inactive_count": 0,
        "inactive_labels": [],
    }


def test_oracle_minimum_and_transition_state_chart_identities_are_distinct():
    from matrix_oracle import optimization_chart_identity, perceive_oracle_state

    state = perceive_oracle_state((1, 1), np.asarray([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]))
    minimum = optimization_chart_identity(state, "MINIMUM")
    transition_state = optimization_chart_identity(state, "TRANSITION_STATE")

    assert minimum.contract_sha256 != transition_state.contract_sha256
    assert minimum.topology_sha256 == transition_state.topology_sha256


def test_oracle_chart_identity_ignores_equivalence_jitter_but_not_basin_changes():
    from dataclasses import replace

    from matrix_oracle import optimization_chart_identity, perceive_oracle_state

    state = perceive_oracle_state(
        (8, 1, 1),
        np.asarray(
            [[0.0, 0.0, 0.0], [0.758602, 0.0, 0.504284], [-0.758602, 0.0, 0.504284]]
        ),
    )
    jitter = replace(
        state,
        atom_class_signatures=("H:1", "H:1", "O:1"),
        local_signatures=("numerically-split-local-equivalence",),
    )
    changed_contact = replace(state, contact_signatures=("HYDROGEN_BOND:H-O",))

    for regime in ("MINIMUM", "TRANSITION_STATE"):
        reference = optimization_chart_identity(state, regime)
        assert optimization_chart_identity(jitter, regime).contract_sha256 == (
            reference.contract_sha256
        )
        assert optimization_chart_identity(changed_contact, regime).contract_sha256 != (
            reference.contract_sha256
        )

    changed_transition = replace(state, transition_signatures=("FORMING:1-3",))
    assert optimization_chart_identity(changed_transition, "MINIMUM").contract_sha256 == (
        optimization_chart_identity(state, "MINIMUM").contract_sha256
    )
    assert optimization_chart_identity(
        changed_transition, "TRANSITION_STATE"
    ).contract_sha256 != optimization_chart_identity(
        state, "TRANSITION_STATE"
    ).contract_sha256


@pytest.mark.parametrize(
    ("source", "expected_point_group", "expected_rank", "expected_active_rank"),
    (
        (
            ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz",
            "Cs",
            12,
            9,
        ),
        (
            ROOT / "benchmarks/link/noncovalent_optimizer_publication/methane_dimer.xyz",
            "Ci",
            24,
            12,
        ),
        (
            ROOT / "benchmarks/link/noncovalent_optimizer_publication/benzene_dimer.xyz",
            "Cs",
            66,
            35,
        ),
    ),
    ids=("water-dimer", "methane-dimer", "benzene-dimer"),
)
def test_minimum_lifecycle_keeps_full_chart_and_optimizes_total_symmetry_subspace(
    tmp_path,
    source,
    expected_point_group,
    expected_rank,
    expected_active_rank,
):
    definition, model, runtime_model, inactive_labels, controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="minimum",
        )
    )

    assert definition.symmetrize is True
    assert definition.point_group == expected_point_group
    assert len(model.labels) == definition.target_rank == expected_rank
    assert len(runtime_model.labels) == expected_active_rank
    assert len(runtime_model.labels) + len(inactive_labels) == expected_rank
    assert controller.snapshot.candidate.coordinate_model is model
    assert service.coordinate_model is runtime_model
    assert runtime_model.sonic_definition.target_rank in {
        expected_active_rank,
        expected_rank,
    }
    if runtime_model.sonic_definition.target_rank == expected_rank:
        assert runtime_model.sonic_from_coordinates is not None
        assert runtime_model.sonic_from_coordinates.shape == (
            expected_rank,
            expected_active_rank,
        )
    assert controller.smith.symmetrize is True
    service.assert_frozen_symmetry_contract()
    controller.validate_initial_chart(
        service.atoms,
        service.reference_coordinates,
        model,
        task_regime="MINIMUM",
    )


@pytest.mark.parametrize(
    ("case", "point_group", "complete_rank", "active_rank"),
    (
        ("ethane", "D3d", 18, 3),
        ("benzene", "D6h", 30, 2),
        ("isobutane", "C3v", 36, 8),
    ),
)
def test_spectral_sonic_intersection_preserves_high_symmetry_minima(
    tmp_path,
    case,
    point_group,
    complete_rank,
    active_rank,
):
    source = ROOT / f"data/lcb26/geometries/PCS2/{case}.xyz"
    definition, model, runtime_model, inactive, _controller, service = (
        _full_lifecycle_service(tmp_path, source, stationary_point="minimum")
    )

    assert definition.point_group == point_group
    assert model.sonic_definition.target_rank == complete_rank
    assert len(runtime_model.labels) == active_rank
    assert len(runtime_model.labels) + len(inactive) == complete_rank
    assert runtime_model.exact_projected_targets is True
    assert runtime_model.projected_unit_scales.tolist() == [1.0] * active_rank
    service.assert_frozen_symmetry_contract()


def test_transition_state_lifecycle_matches_readallgic_active_frozen_split(tmp_path):
    from matrix_smith.symmetry_labels import is_total_symmetric_irrep

    source = ROOT / "benchmarks/smith/baker_ts/geometries/02_hcch.xyz"
    definition, model, runtime_model, inactive_labels, controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="transition_state",
        )
    )

    assert definition.point_group == "Cs"
    assert len(model.labels) == definition.target_rank == 6
    assert len(runtime_model.labels) == 5
    assert runtime_model.sonic_definition.target_rank == 6
    assert len(inactive_labels) == 1
    assert all(
        is_total_symmetric_irrep(
            definition.point_group,
            gic.irrep,
        )
        for gic in runtime_model.sonic_definition.gics
        if (gic.name or gic.identifier) in runtime_model.labels
    )
    assert controller.smith.symmetrize is True
    service.assert_frozen_symmetry_contract()
    controller.validate_initial_chart(
        service.atoms,
        service.reference_coordinates,
        model,
        task_regime="TRANSITION_STATE",
    )


def test_well_conditioned_ts_step_skips_oracle_until_search_irregularity(tmp_path):
    source = ROOT / "benchmarks/smith/baker_ts/geometries/02_hcch.xyz"
    definition, _model, _runtime, _inactive, controller, service = (
        _full_lifecycle_service(
            tmp_path, source, stationary_point="transition_state"
        )
    )
    assert all(item.function != "SOOP" for item in definition.primitives)
    oracle = _KeepOracle(
        controller.snapshot.candidate.identity.oracle_contract_sha256,
        controller.snapshot.candidate.identity.oracle_topology_sha256,
    )
    controller.oracle = oracle
    controller.oracle_condition_threshold = 1.0e3

    normal = controller.evaluate_accepted_geometry(
        service.atoms, service.reference_coordinates
    )
    assert normal.status == "KEEP"
    assert oracle.calls == 0

    irregular = controller.evaluate_accepted_geometry(
        service.atoms,
        service.reference_coordinates,
        search_irregularity=True,
    )
    assert irregular.status == "KEEP"
    assert oracle.calls == 1


def test_ts2_lifecycle_rebuilds_when_ordinary_bend_reaches_linear_domain(tmp_path):
    source = ROOT / "benchmarks/smith/baker_ts/geometries/02_hcch.xyz"
    _definition, _model, _runtime, _inactive, controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="transition_state",
        )
    )
    accepted_coordinates = np.asarray(
        [
            (0.4437607627058321, -0.08318818536001654, -0.0001073446755302742),
            (-0.822113994958558, -0.04587985382085712, 0.00005233483736336404),
            (-0.117022796797384, 1.149791021230123, -0.000002494109576445383),
            (1.529653741156133, -0.1147942089411622, -0.0002443098365107632),
        ],
        dtype=float,
    )

    rebuilt = controller.evaluate_accepted_geometry(service.atoms, accepted_coordinates)

    assert rebuilt.status == "REBUILT"
    assert rebuilt.decision.reason == "ORACLE_REBUILD_REQUIRED_BY_INVALID_FIXED_CHART"
    assert rebuilt.decision.action == "REBUILD"
    assert rebuilt.current.epoch == 1
    assert rebuilt.coordinate_changed is True
    assert rebuilt.previous_chart_valid_for_hessian_transport is False
    assert rebuilt.current.candidate.identity.target_rank == 6
    assert np.linalg.matrix_rank(
        rebuilt.current.candidate.b_matrix,
        tol=1.0e-10,
    ) == 6
    assert "TS_FIXED_CHART_ORDINARY_ANGLE_DOMAIN_INVALID=P004" in rebuilt.reason
    assert rebuilt.current.candidate.coordinate_model.kind == "sycart"
    assert all(
        gic.family == "SYCART"
        for gic in rebuilt.current.candidate.coordinate_model.sonic_definition.gics
    )
    assert controller.snapshot.epoch == 0


def test_ts3_lifecycle_rebuilds_when_ordinary_bend_reaches_linear_domain(tmp_path):
    source = ROOT / "benchmarks/smith/baker_ts/geometries/03_h2co.xyz"
    _definition, _model, _runtime, _inactive, controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="transition_state",
        )
    )
    accepted_coordinates = np.asarray(
        [
            (0.2405916390932226, 0.1293557416378405, 3.071827432506923e-07),
            (-0.7460286600404665, 0.6344289955547424, -3.446191404056646e-07),
            (2.169282458138249, -1.563676537591411, -9.980388043819657e-07),
            (1.342946802808996, -0.4349649496011727, 1.035475201536938e-06),
        ],
        dtype=float,
    )

    rebuilt = controller.evaluate_accepted_geometry(service.atoms, accepted_coordinates)

    assert rebuilt.status == "REBUILT"
    assert rebuilt.decision.reason == "ORACLE_REBUILD_REQUIRED_BY_INVALID_FIXED_CHART"
    candidate = rebuilt.current.candidate
    assert candidate.identity.target_rank == 6
    assert np.linalg.matrix_rank(candidate.b_matrix, tol=1.0e-10) == 6
    assert rebuilt.coordinate_changed is True
    assert rebuilt.current.epoch == 1
    assert rebuilt.previous_chart_valid_for_hessian_transport is False
    assert "TS_FIXED_CHART_ORDINARY_ANGLE_DOMAIN_INVALID=P004" in rebuilt.reason
    assert candidate.coordinate_model.kind == "sycart"
    assert all(
        gic.family == "SYCART"
        for gic in candidate.coordinate_model.sonic_definition.gics
    )
    assert controller.snapshot.epoch == 0


def test_ts_lifecycle_rebuilds_immediately_after_fixed_chart_rank_loss(
    tmp_path,
    monkeypatch,
):
    from types import SimpleNamespace

    import matrix_smith
    from matrix_link import ChartCandidate, ChartIdentity

    source = ROOT / "benchmarks/smith/baker_ts/geometries/02_hcch.xyz"
    _definition, _model, _runtime, _inactive, controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="transition_state",
        )
    )
    accepted_coordinates = np.asarray(
        [
            (0.4437607627058321, -0.08318818536001654, -0.0001073446755302742),
            (-0.822113994958558, -0.04587985382085712, 0.00005233483736336404),
            (-0.117022796797384, 1.149791021230123, -0.000002494109576445383),
            (1.529653741156133, -0.1147942089411622, -0.0002443098365107632),
        ],
        dtype=float,
    )

    monkeypatch.setattr(
        matrix_smith,
        "build_gic_b_matrix",
        lambda *_args, **_kwargs: SimpleNamespace(rows=np.zeros((6, 12))),
    )
    monkeypatch.setattr(
        "matrix_link.chart_lifecycle.near_linear_ordinary_angle_ids",
        lambda *_args, **_kwargs: (),
    )

    class ExactReplacement:
        def rebuild_chart(self, decision, snapshot, atoms, coordinates_angstrom):
            return ChartCandidate(
                identity=ChartIdentity(
                    task_regime=decision.task_regime,
                    atom_order_sha256=snapshot.candidate.identity.atom_order_sha256,
                    oracle_contract_sha256=decision.oracle_contract_sha256,
                    oracle_topology_sha256=decision.oracle_topology_sha256,
                    smith_definition_sha256="f" * 64,
                    target_rank=6,
                ),
                coordinate_model=snapshot.candidate.coordinate_model,
                reference_coordinates_angstrom=coordinates_angstrom,
                b_matrix=np.eye(6, 12),
                source_xyzin_path=snapshot.candidate.source_xyzin_path,
            )

    controller.smith = ExactReplacement()
    rebuilt = controller.evaluate_accepted_geometry(service.atoms, accepted_coordinates)

    assert rebuilt.status == "REBUILT"
    assert rebuilt.decision.reason == "ORACLE_REBUILD_REQUIRED_BY_INVALID_FIXED_CHART"
    assert "TS_FIXED_CHART_ZERO_OR_NONFINITE_ROW" in rebuilt.reason
    assert rebuilt.coordinate_changed is True


def test_ts3_numeric_fallback_preserves_reaction_anchor_and_excludes_linear_bends(
    tmp_path,
):
    from matrix_chem import (
        read_oracle_coordinate_atlas_contract,
        read_oracle_transition_state_geometry_contract,
    )
    from matrix_oracle import (
        materialize_optimization_chart_artifact,
        optimization_chart_identity,
        perceive_oracle_state,
    )
    from matrix_smith import (
        SOOPMaterializationError,
        write_gicforge_build_sections,
        write_sycart_build_section,
    )

    source = ROOT / "benchmarks/smith/baker_ts/geometries/03_h2co.xyz"
    _definition, _model, _runtime, _inactive, controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="transition_state",
        )
    )
    accepted_coordinates = np.asarray(
        [
            (0.2405916390932226, 0.1293557416378405, 3.071827432506923e-07),
            (-0.7460286600404665, 0.6344289955547424, -3.446191404056646e-07),
            (2.169282458138249, -1.563676537591411, -9.980388043819657e-07),
            (1.342946802808996, -0.4349649496011727, 1.035475201536938e-06),
        ],
        dtype=float,
    )
    identity = optimization_chart_identity(
        perceive_oracle_state((6, 8, 1, 1), accepted_coordinates),
        "TRANSITION_STATE",
    )
    target = tmp_path / "03_h2co_numeric_fallback.xyzin"
    materialize_optimization_chart_artifact(
        controller.snapshot.candidate.source_xyzin_path,
        target,
        service.atoms,
        accepted_coordinates,
        task_regime="TRANSITION_STATE",
        expected_contract_sha256=identity.contract_sha256,
    )
    with pytest.raises(SOOPMaterializationError):
        write_gicforge_build_sections(
            target,
            symmetrize=True,
            fragment_context="transition_state",
        )
    sycart = write_sycart_build_section(target)
    rebuilt_b = np.asarray(sycart.vectors, dtype=float)
    assert sycart.target_rank == 6
    assert np.linalg.matrix_rank(rebuilt_b, tol=1.0e-10) == 6
    contract = read_oracle_transition_state_geometry_contract(target)
    atlas = read_oracle_coordinate_atlas_contract(target)
    assert {(edge.atoms, edge.role) for edge in contract.reaction_kernel} == {
        ((1, 3), "BREAKING"),
        ((1, 4), "FORMING"),
        ((3, 4), "FORMING"),
    }
    assert (
        dict(contract.descriptors)["LIFECYCLE_REACTION_KERNEL_ANCHOR"]
        == "1-3,1-4,3-4"
    )
    assert atlas.reactive_zones[0].atoms == (1, 3, 4)
    assert atlas.reactive_zones[0].excluded_primitive_functions == ("L",)


def test_c1_minimum_lifecycle_keeps_complete_runtime_model(tmp_path):
    from dataclasses import replace

    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _lifecycle_task_coordinate_model

    source = ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz"
    definition, complete_model, _runtime, _inactive, _controller, _service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="minimum",
        )
    )
    c1_definition = replace(definition, point_group="C1", symmetrize=False)
    c1_model = replace(complete_model, sonic_definition=c1_definition)
    runtime_model, inactive_labels = _lifecycle_task_coordinate_model(
        c1_model,
        OptimizerSettings(stationary_point="minimum"),
        np.asarray(definition.reference_coordinates_angstrom, dtype=float),
        xyzin_path=source,
    )

    assert runtime_model is c1_model
    assert inactive_labels == ()


def test_linear_infinite_group_sample_builds_an_exact_invariant_projector() -> None:
    from matrix_chem import MolecularGeometry, analyze_molecular_symmetry
    from matrix_link.optimizer import _totally_symmetric_cartesian_projector

    geometry = MolecularGeometry(
        atoms=("H", "H"),
        coordinates_angstrom=np.asarray(((-0.375, 0.0, 0.0), (0.375, 0.0, 0.0))),
        comment="linear hydrogen",
    )
    symmetry = analyze_molecular_symmetry(
        geometry,
        distance_tolerance=1.0e-3,
        inertia_tolerance=1.0e-6,
        max_rotation_order=6,
    )
    assert symmetry.point_group == "Dinfh"
    projector = _totally_symmetric_cartesian_projector(symmetry, natoms=2)

    np.testing.assert_allclose(projector @ projector, projector, atol=1.0e-10)
    assert np.linalg.matrix_rank(projector, tol=1.0e-10) == 1
    stretch = np.asarray((-1.0, 0.0, 0.0, 1.0, 0.0, 0.0)) / np.sqrt(2.0)
    np.testing.assert_allclose(projector @ stretch, stretch, atol=1.0e-10)


def test_baker_ts11_historical_chart_is_rejected_by_active_consumers():
    from matrix_link.optimizer import coordinate_model_from_xyzin
    from matrix_smith import GICForgeContractError

    xyzin = ROOT / "benchmarks/smith/baker_ts/gdv_sonic_reference/charts/11_trans_butadiene.xyzin"
    with pytest.raises(
        GICForgeContractError,
        match="incorrect molecular vibrational irrep counts for C2",
    ):
        coordinate_model_from_xyzin(
            xyzin,
            kind="sonic",
            task_regime="TRANSITION_STATE",
        )


def test_baker_ts15_historical_chart_is_rejected_by_active_consumers():
    from matrix_link.optimizer import coordinate_model_from_xyzin
    from matrix_smith import GICForgeContractError

    xyzin = ROOT / "benchmarks/smith/baker_ts/gdv_sonic_reference/charts/15_hocl.xyzin"
    with pytest.raises(
        GICForgeContractError,
        match="incorrect molecular vibrational irrep counts for Cs",
    ):
        coordinate_model_from_xyzin(
            xyzin,
            kind="sonic",
            task_regime="TRANSITION_STATE",
        )


def test_active_runtime_rejects_unassigned_historical_irrep_rows():
    from matrix_link.optimizer import coordinate_model_from_xyzin
    from matrix_smith import GICForgeContractError

    xyzin = ROOT / "benchmarks/smith/baker_ts/gdv_sonic_reference/charts/11_trans_butadiene.xyzin"
    with pytest.raises(
        GICForgeContractError,
        match="unexpected labels.*UNASSIGNED",
    ):
        coordinate_model_from_xyzin(
            xyzin,
            kind="sonic",
            task_regime="TRANSITION_STATE",
        )


def test_minimum_lifecycle_transports_complete_initial_hessian_to_runtime(tmp_path):
    from matrix_link.optimizer import _lifecycle_runtime_initial_hessian

    source = ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz"
    _definition, complete_model, runtime_model, _inactive, _controller, _service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="minimum",
        )
    )
    complete_hessian = np.diag(np.linspace(0.1, 1.2, len(complete_model.labels)))
    complete_hessian[0, -1] = complete_hessian[-1, 0] = 0.02
    runtime_hessian, transported = _lifecycle_runtime_initial_hessian(
        complete_model,
        runtime_model,
        complete_hessian,
    )

    assert transported is True
    assert runtime_hessian.shape == (9, 9)
    assert np.all(np.isfinite(runtime_hessian))
    assert np.allclose(runtime_hessian, runtime_hessian.T, rtol=0.0, atol=1.0e-12)
    assert np.min(np.linalg.eigvalsh(runtime_hessian)) > 0.0


def test_minimum_lifecycle_runtime_backtransform_moves_in_compact_subspace(tmp_path):
    source = ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz"
    _definition, complete_model, runtime_model, inactive_labels, _controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="minimum",
        )
    )
    q0 = np.zeros(len(runtime_model.labels), dtype=float)
    service.initialize_coordinate_projector(q0, service.reference_coordinates)
    q1 = q0.copy()
    q1[0] = 1.0e-3
    moved = service.coordinates_from_q(q1)

    assert len(complete_model.labels) == 12
    assert len(runtime_model.labels) == 9
    assert len(inactive_labels) == 3
    assert np.sqrt(np.mean((moved - service.reference_coordinates) ** 2)) > 1.0e-8
    assert np.max(
        np.abs(service._evaluate_active_sonic_values(moved) - service.sonic_values_from_q(q1))
    ) < 1.0e-8


def test_minimum_lifecycle_rebuild_rederives_compact_runtime_model(tmp_path):
    from dataclasses import replace

    from matrix_link import (
        ChartLifecycleResult,
        ChartSnapshot,
        OptimizerEvaluation,
        OptimizerSettings,
        OracleChartDecision,
        PointEvaluationResult,
    )
    from matrix_link.optimizer import _apply_chart_lifecycle_transition

    source = ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz"
    _definition, _complete, runtime, _inactive, controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="minimum",
        )
    )
    previous = controller.snapshot
    next_identity = replace(
        previous.candidate.identity,
        smith_definition_sha256="f" * 64,
    )
    candidate = replace(previous.candidate, identity=next_identity)
    decision = OracleChartDecision(
        action="REBUILD",
        task_regime="MINIMUM",
        reason="UNIT_TEST_REBUILD",
        oracle_contract_sha256=next_identity.oracle_contract_sha256,
        oracle_topology_sha256=next_identity.oracle_topology_sha256,
        persistence_certificate="e" * 64,
    )
    lifecycle_result = ChartLifecycleResult(
        status="REBUILT",
        reason=decision.reason,
        decision=decision,
        previous=previous,
        current=ChartSnapshot(epoch=1, candidate=candidate),
    )
    current = OptimizerEvaluation(
        q=np.zeros(len(runtime.labels), dtype=float),
        coordinates_angstrom=service.reference_coordinates,
        result=PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=-1.0,
        ),
    )
    next_model, next_current, next_q, next_hessian, status, inactive = (
        _apply_chart_lifecycle_transition(
            service,
            current,
            np.eye(len(runtime.labels)),
            lifecycle_result,
            OptimizerSettings(stationary_point="minimum"),
        )
    )

    assert len(next_model.labels) == 9
    assert len(inactive) == 3
    assert next_q.shape == (9,)
    assert next_hessian.shape == (9, 9)
    assert next_current.chart_epoch == 1
    assert service.coordinate_model is next_model
    assert len(candidate.coordinate_model.labels) == 12
    assert status == "chart_epoch_hessian_transported"


def test_lifecycle_invalid_previous_chart_forces_canonical_hessian_seed(
    tmp_path,
    monkeypatch,
):
    from dataclasses import replace

    from matrix_link import (
        ChartLifecycleResult,
        ChartSnapshot,
        OptimizerEvaluation,
        OptimizerSettings,
        OracleChartDecision,
        PointEvaluationResult,
    )
    from matrix_link.optimizer import _apply_chart_lifecycle_transition

    source = ROOT / "benchmarks/link/noncovalent_optimizer_publication/water_dimer.xyz"
    _definition, _complete, runtime, _inactive, controller, service = (
        _full_lifecycle_service(
            tmp_path,
            source,
            stationary_point="minimum",
        )
    )
    previous = controller.snapshot
    next_identity = replace(
        previous.candidate.identity,
        smith_definition_sha256="f" * 64,
    )
    candidate = replace(previous.candidate, identity=next_identity)
    decision = OracleChartDecision(
        action="REBUILD",
        task_regime="MINIMUM",
        reason="UNIT_TEST_INVALID_PREVIOUS_CHART",
        oracle_contract_sha256=next_identity.oracle_contract_sha256,
        oracle_topology_sha256=next_identity.oracle_topology_sha256,
        persistence_certificate="e" * 64,
    )
    lifecycle_result = ChartLifecycleResult(
        status="REBUILT",
        reason=decision.reason,
        decision=decision,
        previous=previous,
        current=ChartSnapshot(epoch=1, candidate=candidate),
        previous_chart_valid_for_hessian_transport=False,
    )
    current = OptimizerEvaluation(
        q=np.zeros(len(runtime.labels), dtype=float),
        coordinates_angstrom=service.reference_coordinates,
        result=PointEvaluationResult(
            point_index=0,
            displacement=0.0,
            energy_hartree=-1.0,
        ),
    )
    canonical_seed = 2.0 * np.eye(len(runtime.labels))
    monkeypatch.setattr(
        "matrix_link.optimizer._initial_optimizer_hessian",
        lambda *_args, **_kwargs: canonical_seed,
    )

    _model, _current, _q, next_hessian, status, _inactive = (
        _apply_chart_lifecycle_transition(
            service,
            current,
            np.eye(len(runtime.labels)),
            lifecycle_result,
            OptimizerSettings(stationary_point="minimum"),
        )
    )

    assert status == (
        "chart_epoch_canonical_chemical_hessian_rebuilt_"
        "previous_chart_numerically_invalid"
    )
    np.testing.assert_allclose(next_hessian, canonical_seed, atol=0.0)


def test_oracle_materializer_preserves_the_accepted_frame_and_removes_stale_smith(
    tmp_path,
):
    from matrix_chem import (
        preprocess_to_enriched_xyz,
        read_enriched_xyz,
        read_geometry_identity_certificate,
        write_validation_section,
    )
    from matrix_core import read_sectioned_lines, section_content
    from matrix_oracle import (
        materialize_optimization_chart_artifact,
        optimization_chart_identity,
        perceive_oracle_state,
        write_oracle_sonic_contract_from_xyzin,
    )
    from matrix_link import (
        chart_lifecycle_controller_from_xyzin,
        coordinate_model_from_xyzin,
    )
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\n"
        "O 0.000000000000 0.000000000000 0.000000000000\n"
        "H 0.758602000000 0.000000000000 0.504284000000\n"
        "H -0.758602000000 0.000000000000 0.504284000000\n",
        encoding="utf-8",
    )
    source = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, source)
    write_oracle_sonic_contract_from_xyzin(source)
    write_validation_section(source)
    write_gicforge_build_sections(source)
    model = coordinate_model_from_xyzin(source, kind="sonic")
    controller = chart_lifecycle_controller_from_xyzin(
        source,
        run_dir=tmp_path / "run",
        coordinate_model=model,
        stationary_point="minimum",
    )
    assert controller.snapshot.candidate.coordinate_model is model
    assert controller.snapshot.candidate.identity.target_rank == 3
    geometry = read_enriched_xyz(source)
    accepted = np.asarray(geometry.coordinates_angstrom, dtype=float).copy()
    accepted[1, 1] += 2.5e-4
    identity = optimization_chart_identity(
        perceive_oracle_state((8, 1, 1), accepted),
        "MINIMUM",
    )
    target = tmp_path / "accepted.xyzin"

    materialize_optimization_chart_artifact(
        source,
        target,
        geometry.atoms,
        accepted,
        task_regime="MINIMUM",
        expected_contract_sha256=identity.contract_sha256,
    )

    restored = read_enriched_xyz(target)
    lines = read_sectioned_lines(target)
    certificate = read_geometry_identity_certificate(target)
    assert np.allclose(restored.coordinates_angstrom, accepted, rtol=0.0, atol=1.0e-15)
    assert certificate.relation == "IDENTICAL"
    assert not section_content(lines, "GIC")
    assert section_content(lines, "ORACLE_SONIC_CONTRACT")
    assert section_content(lines, "ORACLE_COORDINATE_ATLAS")


def test_transition_state_lifecycle_rebuilds_singleton_fragments_before_validation(
    tmp_path,
):
    from matrix_chem import (
        preprocess_to_enriched_xyz,
        read_enriched_xyz,
        write_validation_section,
    )
    from matrix_core import read_sectioned_lines, section_content
    from matrix_fragments import write_fragment_build_section
    from matrix_link import (
        chart_lifecycle_controller_from_xyzin,
        coordinate_model_from_xyzin,
    )
    from matrix_oracle import (
        materialize_optimization_chart_artifact,
        write_oracle_sonic_contract_from_xyzin,
        write_oracle_transition_state_geometry_contract_from_xyzin,
    )
    from matrix_smith import (
        sonic_definition_identity_sha256,
        write_gicforge_build_sections,
    )

    source = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "smith"
        / "baker_ts"
        / "geometries"
        / "02_hcch.xyz"
    )
    xyzin = tmp_path / "02_hcch.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_fragment_build_section(xyzin)
    write_validation_section(xyzin)
    write_oracle_sonic_contract_from_xyzin(xyzin)
    write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=False,
        fragment_context="transition_state",
    )
    labels = tuple(gic.name or gic.identifier for gic in definition.gics)
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        coordinates=labels,
        sonic_definition=definition,
    )
    controller = chart_lifecycle_controller_from_xyzin(
        xyzin,
        run_dir=tmp_path / "run",
        coordinate_model=model,
        stationary_point="transition-state",
    )
    assert controller.smith.symmetrize is False
    geometry = read_enriched_xyz(xyzin)
    replay = tmp_path / "02_hcch_replay.xyzin"

    materialize_optimization_chart_artifact(
        xyzin,
        replay,
        geometry.atoms,
        geometry.coordinates_angstrom,
        task_regime="TRANSITION_STATE",
        expected_contract_sha256=(
            controller.snapshot.candidate.identity.oracle_contract_sha256
        ),
    )

    replay_lines = read_sectioned_lines(replay)
    validation = section_content(replay_lines, "VALIDATION")
    assert "STATUS PASS" in validation
    assert section_content(replay_lines, "FRAGMENTS")
    assert not section_content(replay_lines, "GIC")
    replay_definition = write_gicforge_build_sections(
        replay,
        symmetrize=False,
        fragment_context="transition_state",
    )
    replay_geometry = read_enriched_xyz(replay)
    assert np.array_equal(
        replay_geometry.coordinates_angstrom,
        geometry.coordinates_angstrom,
    )
    assert sonic_definition_identity_sha256(replay_definition) == (
        sonic_definition_identity_sha256(definition)
    )


def test_semantic_rebuild_with_same_smith_chart_is_committed_without_new_epoch(tmp_path):
    from matrix_link import ChartCandidate, ChartIdentity

    _xyzin, _evaluator, model = _synthetic_h2_case(tmp_path)
    coordinates = np.asarray([[-0.35, 0.0, 0.0], [0.35, 0.0, 0.0]])
    oracle = _RebuildOnceOracle("a" * 64, "c" * 64, "b" * 64)

    class SameSmith:
        def rebuild_chart(self, decision, snapshot, atoms, coordinates_angstrom):
            return ChartCandidate(
                identity=ChartIdentity(
                    task_regime="MINIMUM",
                    atom_order_sha256=snapshot.candidate.identity.atom_order_sha256,
                    oracle_contract_sha256=decision.oracle_contract_sha256,
                    oracle_topology_sha256=decision.oracle_topology_sha256,
                    smith_definition_sha256=(
                        snapshot.candidate.identity.smith_definition_sha256
                    ),
                    target_rank=1,
                ),
                coordinate_model=model,
                reference_coordinates_angstrom=coordinates_angstrom,
                b_matrix=np.linalg.pinv(model.directions_angstrom.T),
            )

    controller = _controller(model, coordinates, oracle, SameSmith())
    result = controller.evaluate_accepted_geometry(("H", "H"), coordinates)

    assert result.status == "REVALIDATED"
    assert result.changed is False
    assert result.requires_commit is True
    controller.commit_transition(result)
    assert oracle.commits == 1
    assert controller.snapshot.epoch == 0


def test_chart_rebuild_fails_closed_on_rank_loss(tmp_path):
    from matrix_link import ChartCandidate, ChartIdentity, ChartLifecycleError

    coordinates = np.asarray([[-0.35, 0.0, 0.0], [0.35, 0.0, 0.0]])
    _xyzin, _evaluator, model = _synthetic_h2_case(tmp_path)
    oracle = _RebuildOnceOracle("a" * 64, "c" * 64, "b" * 64)

    class RankDeficientSmith:
        def rebuild_chart(self, decision, snapshot, atoms, coordinates_angstrom):
            return ChartCandidate(
                identity=ChartIdentity(
                    task_regime="MINIMUM",
                    atom_order_sha256=snapshot.candidate.identity.atom_order_sha256,
                    oracle_contract_sha256=decision.oracle_contract_sha256,
                    oracle_topology_sha256=decision.oracle_topology_sha256,
                    smith_definition_sha256="d" * 64,
                    target_rank=1,
                ),
                coordinate_model=model,
                reference_coordinates_angstrom=coordinates_angstrom,
                b_matrix=np.zeros((1, 6)),
            )

    controller = _controller(model, coordinates, oracle, RankDeficientSmith())
    with pytest.raises(ChartLifecycleError, match="rank-deficient"):
        controller.evaluate_accepted_geometry(("H", "H"), coordinates)
    assert oracle.commits == 0
