from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest


def test_morpheus_public_facade_has_one_explicit_trinity_handoff() -> None:
    import matrix_morpheus
    from matrix_morpheus import trinity_deltabvib

    assert len(matrix_morpheus.__all__) == len(set(matrix_morpheus.__all__))
    assert all(hasattr(matrix_morpheus, name) for name in matrix_morpheus.__all__)
    assert (
        matrix_morpheus.fit_semiexperimental_with_trinity
        is trinity_deltabvib.fit_semiexperimental_with_trinity
    )
    assert (
        matrix_morpheus.resolve_xyzin_deltabvib
        is trinity_deltabvib.resolve_xyzin_deltabvib
    )
    assert "DEFAULT_INITIAL_GEOMETRY_PREDICATE_SCOPE" in matrix_morpheus.__all__


def test_morpheus_latex_compilation_falls_back_to_tectonic(tmp_path, monkeypatch):
    from matrix_cli import command_helpers

    source = tmp_path / "report.tex"
    source.write_text("\\documentclass{article}\\begin{document}ok\\end{document}\n")
    calls = []

    def fake_which(name):
        return {"pdflatex": "/tools/pdflatex", "tectonic": "/tools/tectonic"}.get(name)

    def fake_run(command, **_kwargs):
        calls.append(tuple(command))
        if command[0].endswith("pdflatex"):
            return subprocess.CompletedProcess(command, 1, stdout="broken format")
        source.with_suffix(".pdf").write_bytes(b"%PDF-1.7\n")
        return subprocess.CompletedProcess(command, 0, stdout="ok")

    monkeypatch.setattr("shutil.which", fake_which)
    monkeypatch.setattr(command_helpers.subprocess, "run", fake_run)

    assert command_helpers._compile_semiexperimental_latex(source) == source.with_suffix(".pdf")
    assert [Path(command[0]).name for command in calls] == ["pdflatex", "tectonic"]


def test_matrix_morpheus_imports_and_data_library():
    import matrix_morpheus as morpheus

    assert morpheus.SEMIEXP_JOB_SCHEMA == "oracle.semiexp.job.v1"
    assert morpheus.XYZIN_ISOTOPOLOGUES_SCHEMA == "oracle.xyz.isotopologues.v1"
    assert morpheus.DEFAULT_SE_GEOMETRY_LIBRARY.is_dir()
    assert (morpheus.DEFAULT_SE_GEOMETRY_LIBRARY / "manifest.csv").is_file()
    assert morpheus.DEFAULT_SEMIEXP_BENCHMARK_SNAPSHOT.parts[:2] == (
        "benchmarks",
        "semiexp_msr",
    )


def test_morpheus_excludes_only_explicit_rotational_constants(tmp_path):
    from matrix_morpheus import (
        IsotopologueObservation,
        RotationalConstants,
        SemiexperimentalFitRequest,
    )
    from matrix_morpheus.measurement_model import _retained_experimental_row_indices

    observations = (
        IsotopologueObservation("parent", RotationalConstants(10.0, 8.0, 6.0)),
        IsotopologueObservation("iso_002", RotationalConstants(9.0, 7.0, 5.0)),
    )
    request = SemiexperimentalFitRequest(
        tmp_path / "molecule.xyz",
        observations,
        excluded_rotational_constants=("iso_002:B",),
    )
    request.validate()

    retained = _retained_experimental_row_indices(
        request,
        [
            ("parent", "Ia"),
            ("parent", "Ib"),
            ("parent", "Ic"),
            ("iso_002", "Ia"),
            ("iso_002", "Ib"),
            ("iso_002", "Ic"),
        ],
    )

    assert retained == (0, 1, 2, 3, 5)


def test_morpheus_standalkeymaker_cli_reports_version_doctor_and_examples(tmp_path, capsys):
    from matrix_morpheus import __version__
    from matrix_morpheus.cli import main

    assert main(["--version"]) == 0
    assert f"MORPHEUS {__version__}" in capsys.readouterr().out
    assert main(["doctor", "--json"]) == 0
    assert '"status": "PASS"' in capsys.readouterr().out
    examples = tmp_path / "examples"
    assert main(["examples", str(examples)]) == 0
    assert (examples / "water" / "parent.xyz").is_file()
    assert (examples / "water" / "isotopologues.toml").is_file()


def test_morpheus_standalone_cli_dispatches_fit_without_matrix_cli(monkeypatch):
    from matrix_morpheus.cli import main
    import matrix_morpheus.cli_commands

    observed = {}

    def fake_dispatch(args, parser, root):
        observed["command"] = args.command
        observed["xyzin"] = args.xyzin
        observed["outdir"] = args.outdir
        observed["prog"] = parser.prog
        observed["root"] = root
        return 17

    monkeypatch.setattr(matrix_morpheus.cli_commands, "dispatch", fake_dispatch)
    assert main(["fit", "--xyzin", "molecule.xyzin", "--outdir", "run"]) == 17
    assert observed["command"] == "semiexp"
    assert observed["xyzin"] == Path("molecule.xyzin")
    assert observed["outdir"] == Path("run")
    assert observed["prog"] == "MORPHEUS"


def test_morpheus_fragment_chart_is_selected_only_by_oracle_atlas(monkeypatch, tmp_path):
    from matrix_morpheus.coordinate_model import _make_gicforge_backend
    from matrix_smith import read_gic_definition_from_xyzin

    monkeypatch.setenv("MATRIX_MORPHEUS_FRAGMENT_MODE", "pseudo-bonds")
    backend = _make_gicforge_backend(("O", "H", "H", "O", "H", "H"), tmp_path)

    assert not hasattr(backend, "fragment_mode")
    primitives, u_matrix, labels = backend.model(
        np.asarray(
            (
                (-1.29843366, -0.02829720, 0.09484283),
                (-1.89045639, -0.47633517, -0.50930087),
                (-1.36840894, 0.89645453, -0.14216302),
                (1.44453123, -0.10433901, 0.00057088),
                (0.49141671, -0.19269170, -0.00003229),
                (1.59866811, 0.83366202, -0.11181348),
            ),
            dtype=float,
        )
    )
    assert backend.last_workdir is not None
    frozen = read_gic_definition_from_xyzin(backend.last_workdir / "molecule.xyzin")
    assert frozen.pseudo_bonds == ((1, 5),)
    assert frozen.rank == frozen.target_rank == 12
    assert u_matrix.shape[1] == len(labels) == 12
    assert primitives


def test_morpheus_native_smith_backend_needs_no_repository_executable(monkeypatch, tmp_path):
    from matrix_morpheus import coordinate_model as fit_module

    def forbidden_legacy_backend(*args, **kwargs):
        raise AssertionError("installed MORPHEUS must not require repository-local GICForge")

    monkeypatch.setattr(fit_module.GICForge, "compute", forbidden_legacy_backend)
    backend = fit_module._make_gicforge_backend(("O", "H", "H"), tmp_path)
    primitives, u_matrix, labels = backend.model(
        np.asarray(
            (
                (0.000000, 0.000000, 0.000000),
                (0.757160, 0.586260, 0.000000),
                (-0.757160, 0.586260, 0.000000),
            ),
            dtype=float,
        )
    )

    assert len(primitives) >= 3
    assert u_matrix.shape[1] == 3
    assert len(labels) == 3
    assert backend.definition is not None
    assert backend.definition.source == "matrix-smith-native"


def test_morpheus_native_smith_backend_accepts_frozen_soop_b_rows(tmp_path):
    from matrix_morpheus.coordinate_model import _make_gicforge_backend
    from matrix_smith.coordinate_kernel.pipeline import b_matrix_analytic

    coordinates = np.asarray(
        (
            (0.000000, 0.000000, 0.120000),
            (0.940000, 0.000000, -0.280000),
            (-0.470000, 0.814064, -0.280000),
            (-0.470000, -0.814064, -0.280000),
        ),
        dtype=float,
    )
    backend = _make_gicforge_backend(("N", "H", "H", "H"), tmp_path)
    primitives, u_matrix, labels = backend.model(coordinates)

    soops = tuple(
        primitive
        for primitive in primitives
        if primitive.kind == "selective_out_of_plane"
    )
    assert soops
    assert all(primitive.function == "SOOP" for primitive in soops)
    assert all(primitive.chart == "FROZEN_REFERENCE_CARTESIAN" for primitive in soops)
    b_matrix = b_matrix_analytic(primitives, coordinates)
    assert b_matrix.shape == (len(primitives), coordinates.size)
    assert np.all(np.isfinite(b_matrix))
    assert np.linalg.matrix_rank(u_matrix.T @ b_matrix) == len(labels)

    displaced = coordinates.copy()
    displaced[1, 2] += 0.015
    displaced_b = b_matrix_analytic(primitives, displaced)
    soop_indices = tuple(
        index
        for index, primitive in enumerate(primitives)
        if primitive.kind == "selective_out_of_plane"
    )
    np.testing.assert_allclose(
        displaced_b[np.asarray(soop_indices)],
        b_matrix[np.asarray(soop_indices)],
        atol=0.0,
        rtol=0.0,
    )


def test_morpheus_adapter_accepts_complete_smith_primitive_atlas(monkeypatch):
    from matrix_chem.face_primitives import FACE_OPERATORS
    from matrix_smith.evaluation import _COMPILED_GIC_FUNCTION_CODES
    from matrix_smith import numerics
    from matrix_smith.models import GICPrimitive
    from matrix_smith.coordinate_kernel.primitives import (
        _as_gic_primitive,
        eval_primitive,
        grad_primitive,
        primitive_from_gic,
    )

    value_calls = []
    gradient_calls = []

    def fake_value(primitive, coords, *, reference_coords=None):
        value_calls.append(primitive.function)
        return 0.25

    def fake_gradient(primitive, coords, *, reference_coords=None):
        gradient_calls.append(primitive.function)
        return np.zeros(np.asarray(coords).size, dtype=float)

    monkeypatch.setattr(numerics, "_primitive_value", fake_value)
    monkeypatch.setattr(numerics, "_analytic_b_row", fake_gradient)

    functions = set(_COMPILED_GIC_FUNCTION_CODES) | set(FACE_OPERATORS.values()) | {"SOOP"}
    for function in sorted(functions):
        source = GICPrimitive(
            identifier=f"TEST_{function}",
            name=function,
            family=f"FAMILY_{function}",
            function=function,
            atoms=(1, 2, 3, 4),
            mode=1,
            ref_atoms=(5, 6),
            refs=("1.0:1-2-3-4",),
            frame_atoms=(2, 3),
            ref_frame_atoms=(5, 6),
            chart="TEST_CHART",
            chart_reference_radian=0.125,
        )
        adapted = primitive_from_gic(source)
        restored = _as_gic_primitive(adapted)
        assert restored.identifier == source.identifier
        assert restored.family == source.family
        assert restored.function == source.function
        assert restored.atoms == source.atoms
        assert restored.mode == source.mode
        assert restored.ref_atoms == source.ref_atoms
        assert restored.refs == source.refs
        assert restored.frame_atoms == source.frame_atoms
        assert restored.ref_frame_atoms == source.ref_frame_atoms
        assert restored.chart == source.chart
        assert restored.chart_reference_radian == source.chart_reference_radian
        assert eval_primitive(adapted, np.zeros((6, 3))) == 0.25
        assert grad_primitive(adapted, np.zeros((6, 3))).shape == (6, 3)

    assert value_calls == sorted(functions)
    assert gradient_calls == sorted(functions)


def test_morpheus_uses_link_hybrid_sonic_backtransform_before_generic(monkeypatch):
    from matrix_morpheus import measurement_model as fit_module

    coordinates = np.asarray(((0.0, 0.0, 0.0),), dtype=float)
    realized = np.asarray(((0.01, 0.0, 0.0),), dtype=float)
    definition = object()
    calls: list[str] = []

    monkeypatch.setattr(
        fit_module,
        "_gic_values",
        lambda _prims, _u_matrix, trial: np.asarray((float(trial[0, 0]),)),
    )

    def hybrid(received_definition, received_coordinates, target, evaluate, *, tolerance):
        calls.append("hybrid")
        assert tolerance == fit_module.GIC_BACKTRANSFORM_TOLERANCE
        assert received_definition is definition
        assert received_coordinates is coordinates
        assert target == pytest.approx((0.01,))
        return SimpleNamespace(
            converged=True,
            coordinates_angstrom=realized,
            residual=np.zeros(1),
        )

    def forbidden_generic(*args, **kwargs):
        raise AssertionError("generic pseudoinverse back-transform must not be primary")

    monkeypatch.setattr(fit_module, "hybrid_internal_coordinate_step", hybrid)
    monkeypatch.setattr(fit_module, "nonlinear_internal_coordinate_step", forbidden_generic)

    result = fit_module._displace_along_gics(
        coordinates,
        (),
        np.eye(1),
        np.asarray((0.01,)),
        cartesian_from_q=np.asarray(((1.0,), (0.0,), (0.0,))),
        sonic_definition=definition,
    )

    assert calls == ["hybrid"]
    assert result is realized


def test_morpheus_consumes_frozen_oracle_symmetry_without_reperception(monkeypatch, tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, read_enriched_xyz, read_molecular_symmetry
    from matrix_morpheus.cartesian_coordinates import cartesian_symmetry_coordinate_model

    angle = 0.731
    axis = np.asarray((1.0, 2.0, -0.5), dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    one_c = 1.0 - c
    rotation = np.asarray(
        (
            (c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s),
            (y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s),
            (z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c),
        )
    )
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.63, 0.63, 0.63),
            (0.63, -0.63, -0.63),
            (-0.63, 0.63, -0.63),
            (-0.63, -0.63, 0.63),
        )
    ) @ rotation.T + np.asarray((2.3, -1.7, 0.4))
    source = tmp_path / "methane.xyz"
    source.write_text(
        "5\nrotated methane\n"
        + "\n".join(
            f"{atom} {row[0]:.12f} {row[1]:.12f} {row[2]:.12f}"
            for atom, row in zip(("C", "H", "H", "H", "H"), coordinates)
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "methane.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    geometry = read_enriched_xyz(xyzin)
    symmetry = read_molecular_symmetry(xyzin)

    def forbidden_reperception(*args, **kwargs):
        raise AssertionError("MORPHEUS must consume the frozen ORACLE operation set")

    monkeypatch.setattr(
        "matrix_morpheus.cartesian_coordinates.analyze_molecular_symmetry",
        forbidden_reperception,
    )
    model = cartesian_symmetry_coordinate_model(
        geometry.atoms,
        geometry.coordinates_angstrom,
        symmetry=symmetry,
    )

    assert model.point_group == "Td"
    assert model.cartesian_from_q.shape == (15, 9)
    assert all("source=oracle" in label for label in model.labels)
    assert np.linalg.matrix_rank(model.cartesian_from_q, tol=1.0e-9) == 9


def test_semiexp_paper_benchmark_paths_resolve_from_repo_root():
    from matrix_morpheus.paper_benchmarks import repository_root

    root = Path(__file__).resolve().parents[1]

    # APFS is normally case-insensitive but preserves the spelling used to
    # enter the checkout (``Documents/Git`` versus ``Documents/git``).
    assert repository_root().samefile(root)


def test_semiexp_weight_diagnostics_track_robust_and_influence_terms():
    from matrix_morpheus.statistics import weight_diagnostic_rows, weight_diagnostics_csv

    model = SimpleNamespace(
        labels=(("parent", "A"), ("d1", "A"), ("predicate", "CC_class")),
        observed=np.array([10.0, 20.0, 0.0]),
        weights=np.array([1.0, 4.0, 9.0]),
        n_experimental_rows=2,
    )
    calculated = np.array([9.0, 18.0, 0.5])
    residual = model.observed - calculated
    robust_sqrt = np.array([1.0, 0.5, 1.0])
    weighted_residual = residual * np.sqrt(model.weights) * robust_sqrt
    rows = weight_diagnostic_rows(
        model,
        calculated,
        residual,
        np.eye(3, 2),
        weighted_residual,
        robust_sqrt,
    )

    assert len(rows) == 3
    assert rows[1].sigma == 0.5
    assert rows[1].robust_weight == 0.25
    assert rows[1].effective_weight == 1.0
    assert rows[2].kind == "predicate"
    assert rows[0].leverage > 0.0
    assert "total_weight_fraction" in weight_diagnostics_csv(rows).splitlines()[0]


def test_semiexp_final_validation_writes_audit_artifacts(tmp_path):
    from matrix_morpheus import (
        HYDROGEN_PARAMETER_CONSTRAINT,
        QMParameterPredicate,
        SemiexperimentalFinalValidationOptions,
        SemiexperimentalFitRequest,
        run_semiexperimental_final_validation,
    )

    geometry = tmp_path / "parent.xyz"
    geometry.write_text(
        "3\ncamphor fragment\nC 0.0 0.0 0.0\nH 1.0 0.0 0.0\nH 0.0 1.0 0.0\n",
        encoding="utf-8",
    )
    diagnostics = SimpleNamespace(
        observable="moments",
        components=("Ia", "Ib", "Ic"),
        rank=2,
        n_optimized_parameters=2,
        condition_number=25.0,
        convergence_reason="objective_tolerance",
        weighted_rms=0.2,
        reduced_chi_square=0.04,
        robust_downweighted_observations=0,
    )
    result = SimpleNamespace(
        atoms=("C", "H", "H"),
        initial_coordinates_angstrom=np.zeros((3, 3)),
        final_coordinates_angstrom=np.zeros((3, 3)),
        diagnostics=diagnostics,
        stationary_point="minimum",
        rotational_constants=(SimpleNamespace(difference_MHz=0.1),),
        hessian_eigenvalues=np.array([1.0, 2.0]),
        correlation=np.eye(2),
        covariance=np.eye(2),
        weight_diagnostics=(),
        leave_one_out=(),
        geometry_parameters=(
            SimpleNamespace(
                kind="bond",
                atom_symbols=("C", "H"),
                sigma_angstrom=0.003,
                sigma_degree=None,
            ),
        ),
        gic_labels=("GIC001 AStr [ R(1,2) ]",),
        manifest=None,
    )
    request = SemiexperimentalFitRequest(
        initial_geometry=geometry,
        observations=(),
        fixed_parameters=(HYDROGEN_PARAMETER_CONSTRAINT,),
        qm_predicates=(
            QMParameterPredicate("R(1,2)", 1.09, 0.003, "BDPCS3_CH_bond"),
            QMParameterPredicate("A(1,2,3)", 109.5, 0.3, "BDPCS3_CH_angle"),
        ),
    )

    validation = run_semiexperimental_final_validation(
        request,
        result,
        tmp_path / "validation",
        options=SemiexperimentalFinalValidationOptions(
            coordinate_check=False,
            huber_check=False,
            predicate_scan_scales=(),
            leave_predicate_groups=False,
            multistart=0,
        ),
    )

    assert validation.summary_path.is_file()
    assert validation.runs_path.is_file()
    assert validation.predicate_audit_path.is_file()
    assert validation.issues_path.is_file()
    assert validation.summary["predicate_audit"]["hydrogen_blocked"] is True
    assert {row.sigma for row in validation.predicate_audit} == {0.003, 0.3}
    assert any(issue.code == "hydrogen_parameters_blocked" for issue in validation.issues)
    assert "BDPCS3_CH_bond" in validation.predicate_audit_path.read_text(encoding="utf-8")


def test_semiexp_rejects_underdetermined_free_refinement():
    import pytest

    from matrix_core import ScientificValidationError
    from matrix_morpheus.coordinate_model import _validate_observation_budget
    from matrix_morpheus.models import MeasurementModel

    model = MeasurementModel(
        observable="moments",
        components=("Ia", "Ib", "Ic"),
        labels=(("parent", "Ia"), ("parent", "Ib"), ("parent", "Ic")),
        observed=np.ones(3),
        weights=np.ones(3),
        n_experimental_rows=3,
        planar=False,
    )

    with pytest.raises(ScientificValidationError, match="Underdetermined MORPHEUS"):
        _validate_observation_budget(model, 4, coordinate_model="gic")


def test_semiexp_covariance_uses_declared_weights_not_residual_rescaling():
    from matrix_morpheus.measurement_model import _covariance

    jac = np.eye(2)
    small_residual = np.array([0.1, 0.2])
    large_residual = np.array([100.0, -50.0])

    expected = np.eye(2)
    assert np.allclose(_covariance(jac, small_residual), expected)
    assert np.allclose(_covariance(jac, large_residual), expected)


def test_correlated_whitener_matches_gls_and_is_basis_invariant():
    from matrix_morpheus.measurement_model import _covariance_whitener

    covariance = np.array(
        [[4.0, 1.2, -0.4], [1.2, 2.5, 0.7], [-0.4, 0.7, 1.8]], dtype=float
    )
    residual = np.array([0.8, -1.1, 0.3], dtype=float)
    whitener = _covariance_whitener(covariance)
    expected = float(residual @ np.linalg.inv(covariance) @ residual)
    assert np.isclose(float(np.linalg.norm(whitener @ residual) ** 2), expected)
    assert np.allclose(whitener.T @ whitener, np.linalg.inv(covariance))

    rotation, _ = np.linalg.qr(
        np.array([[1.0, 2.0, 0.0], [-2.0, 1.0, 1.0], [1.0, 0.0, 2.0]])
    )
    transformed = _covariance_whitener(rotation @ covariance @ rotation.T)
    assert np.isclose(
        float(np.linalg.norm(transformed @ (rotation @ residual)) ** 2), expected
    )


def test_correlated_whitener_recovers_diagonal_and_semidefinite_limits():
    from matrix_morpheus.measurement_model import _covariance_whitener

    diagonal = np.diag([4.0, 9.0, 16.0])
    assert np.allclose(
        _covariance_whitener(diagonal), np.diag([0.5, 1.0 / 3.0, 0.25])
    )
    semidefinite = np.array([[1.0, 1.0], [1.0, 1.0]])
    whitener = _covariance_whitener(semidefinite)
    assert np.allclose(whitener.T @ whitener, np.linalg.pinv(semidefinite))


def test_xyzin_preserves_correlated_isotopologue_covariance(tmp_path):
    from matrix_morpheus import (
        IsotopologueObservation,
        RotationalConstants,
        read_xyzin_isotopologues,
        write_xyzin_isotopologues,
    )

    path = tmp_path / "water.xyzin"
    path.write_text("3\nwater\nO 0 0 0\nH 0 0 1\nH 1 0 0\n", encoding="utf-8")
    covariance = ((4.0, 1.0, 0.0), (1.0, 9.0, 0.5), (0.0, 0.5, 16.0))
    observation = IsotopologueObservation(
        "parent",
        RotationalConstants(10.0, 8.0, 6.0),
        covariance_MHz2=covariance,
    )
    write_xyzin_isotopologues(path, (observation,))
    recovered = read_xyzin_isotopologues(path)
    assert recovered[0].covariance_MHz2 == covariance
    assert "COVARIANCE_MHZ2" in path.read_text(encoding="utf-8")


def test_semiexp_geometry_report_includes_smith_primitives_outside_covalent_graph():
    from matrix_morpheus.fit_outputs import _geometry_parameters
    from matrix_smith.coordinate_kernel.primitives import Primitive

    atoms = ("H", "O", "H")
    coords = np.array(
        [
            [-0.75, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.75, 0.0, 0.0],
        ],
        dtype=float,
    )

    rows = _geometry_parameters(atoms, coords, fit_prims=(Primitive("bond", (0, 2)),))

    assert any(row.kind == "smith_bond" and row.label == "SMITH:R(1,3)" for row in rows)


def test_legacy_msr_zmatrix_constraints_import():
    from matrix_morpheus.msr_legacy import read_msr_legacy_input

    root = Path(__file__).resolve().parents[1]
    legacy = read_msr_legacy_input(root / "tests/fixtures/morpheus/legacy_msr_zmatrix.msr.inp")

    assert legacy.geometry.source_format == "msr_legacy_zmatrix"
    assert len(legacy.geometry.atoms) == 15
    assert len(legacy.observations) == 11
    assert "CC2=R(1,2)" in legacy.geometry.fixed_parameters
    assert "cc2 - cc4 Frozen" not in legacy.geometry.fixed_parameters
    assert "cc2 - cc4 Frozen" in legacy.diagnostic_constraints


def test_legacy_msr_parser_accepts_dvib_alias(tmp_path):
    from matrix_morpheus.msr_legacy import read_msr_legacy_input

    root = Path(__file__).resolve().parents[1]
    source = root / "tests/fixtures/morpheus/legacy_msr_zmatrix.msr.inp"
    target = tmp_path / "legacy_msr_zmatrix_dvib.msr.inp"
    target.write_text(source.read_text(encoding="utf-8").replace("dbvib", "dvib"), encoding="utf-8")

    legacy = read_msr_legacy_input(target)

    assert len(legacy.observations) == 11
    assert legacy.observations[0].correction.source == "MSR dbvib"
    assert any(value != 0.0 for value in legacy.observations[0].correction.as_tuple())


def test_legacy_msr_content_detection_and_error_controls_do_not_require_special_suffix(tmp_path):
    from matrix_morpheus.msr_legacy import is_msr_legacy_file, read_msr_legacy_input

    root = Path(__file__).resolve().parents[1]
    source = root / "tests/fixtures/morpheus/legacy_msr_zmatrix.msr.inp"
    target = tmp_path / "molecule.inp"
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    assert is_msr_legacy_file(target)
    legacy = read_msr_legacy_input(target)
    assert legacy.controls.outlier_active
    assert legacy.controls.condition_active
    assert legacy.controls.propagation == "input"


def test_semiexp_geometry_safety_ignores_rigid_translation_and_rotation():
    from types import SimpleNamespace

    from matrix_core.cli import _semiexp_aligned_displacements

    initial = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.8, 0.1]])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    final = initial @ rotation + np.array([4.0, -2.0, 0.5])

    maximum, rms = _semiexp_aligned_displacements(
        SimpleNamespace(
            initial_coordinates_angstrom=initial,
            final_coordinates_angstrom=final,
        )
    )

    assert maximum == pytest.approx(0.0, abs=1.0e-12)
    assert rms == pytest.approx(0.0, abs=1.0e-12)


def test_semiexp_job_accepts_only_the_current_oracle_schema(tmp_path):
    from matrix_morpheus import read_semiexperimental_job

    body = """
title = "water inline"

[geometry]
units = "angstrom"
atoms = [
  ["O", 0.0, 0.0, 0.0],
  ["H", 0.0, 0.0, 0.9572],
  ["H", 0.9266, 0.0, -0.2396],
]
"""
    oracle_job = tmp_path / "water_oracle.mse.toml"
    obsolete_job = tmp_path / "water_obsolete.mse.toml"
    oracle_job.write_text('schema = "oracle.semiexp.job.v1"\n' + body, encoding="utf-8")
    obsolete_job.write_text('schema = "obsolete.semiexp.job.v1"\n' + body, encoding="utf-8")

    assert read_semiexperimental_job(oracle_job).geometry.source_format == "matrix_morpheus_job"
    with pytest.raises(ValueError, match="oracle.semiexp.job.v1"):
        read_semiexperimental_job(obsolete_job)


def test_prepare_semiexp_xyzin_supports_custom_path(tmp_path):
    from matrix_morpheus import prepare_semiexperimental_xyzin, read_geometry_input

    root = Path(__file__).resolve().parents[1]
    xyzin = tmp_path / "water_container"
    result = prepare_semiexperimental_xyzin(
        root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz",
        observations_source=root
        / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml",
        xyzin_path=xyzin,
    )

    assert result.xyzin == xyzin
    assert "SCHEMA oracle.xyz.isotopologues.v1" in xyzin.read_text(encoding="utf-8")
    assert read_geometry_input(xyzin).source_format == "xyzin"


def test_prepare_semiexp_xyzin_accepts_geometry_only_container(tmp_path):
    from matrix_morpheus import prepare_semiexperimental_xyzin

    xyzin = tmp_path / "geometry_only.xyzin"
    xyzin.write_text(
        "3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n",
        encoding="utf-8",
    )

    result = prepare_semiexperimental_xyzin(xyzin)

    assert result.xyzin == xyzin
    assert result.observations == ()
    assert result.created_or_updated_geometry is False


def test_primitive_class_advisor_maps_user_classes_to_gics():
    from matrix_morpheus import derive_primitive_class_plan, parse_primitive_class_spec

    labels = (
        "GIC001 AStr [ 0.75*R(1,2)+0.10*R(7,13)]",
        "GIC002 AStr [ 0.25*R(1,2)+0.74*R(7,13)]",
        "GIC003 AStr [ 0.74*R(1,2)+0.74*R(7,13)]",
        "GIC004 AStr [ 0.60*R(1,2)]",
    )
    classes = (
        parse_primitive_class_spec("CC_skeleton:R(2,1)"),
        parse_primitive_class_spec("CO_stretches:R(7,13)"),
    )

    plan = derive_primitive_class_plan(
        labels,
        classes,
        min_fraction=0.70,
        cross_fraction_max=0.20,
    )

    assert [(item.name, item.patterns) for item in plan.parameter_classes] == [
        ("CO_stretches", ("GIC002", "GIC003")),
        ("CC_skeleton", ("GIC001",)),
    ]
    assert ("CC_skeleton", 1, 0.75) in plan.class_support
    assert "GIC003" in plan.ambiguous_labels
    assert plan.fixed_patterns == ("GIC004",)
    assert plan.rejected_labels == ("GIC004",)


def test_primitive_class_advisor_respects_data_budget():
    from matrix_morpheus import derive_primitive_class_plan, parse_primitive_class_spec

    labels = (
        "GIC001 AStr [ 0.90*R(1,2)]",
        "GIC002 AStr [ 0.80*R(2,3)]",
        "GIC003 AStr [ 0.75*R(3,4)]",
        "GIC004 AStr [ 0.78*R(4,5)]",
    )
    classes = (
        parse_primitive_class_spec("class_a:R(1,2)|R(2,3)"),
        parse_primitive_class_spec("class_b:R(3,4)"),
        parse_primitive_class_spec("class_c:R(4,5)"),
    )

    plan = derive_primitive_class_plan(labels, classes, max_classes=1)

    assert [(item.name, item.patterns) for item in plan.parameter_classes] == [
        ("class_a", ("GIC001", "GIC002")),
    ]
    assert plan.budget_limited_classes == ("class_b", "class_c")
    assert plan.fixed_patterns == ("GIC003", "GIC004")


def test_primitive_class_advisor_supports_nonbond_primitives():
    from matrix_morpheus import derive_primitive_class_plan, parse_primitive_class_spec

    labels = (
        "GIC001 ABend [ 0.80*A(1,2,3)]",
        "GIC002 ATor [ 0.72*D(1,2,3,4)]",
        "GIC003 ABend [ 0.69*A(5,6,7)]",
    )
    classes = (
        parse_primitive_class_spec("bends:A(3,2,1)"),
        parse_primitive_class_spec("torsions:D(4,3,2,1)"),
    )

    plan = derive_primitive_class_plan(labels, classes)

    assert [(item.name, item.patterns) for item in plan.parameter_classes] == [
        ("bends", ("GIC001",)),
        ("torsions", ("GIC002",)),
    ]
    assert plan.fixed_patterns == ("GIC003",)


def test_synthon_advisor_builds_topology_classes_for_equivalent_bonds():
    from matrix_morpheus import synthon_primitive_class_specs

    atoms = ("O", "H", "H")
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.9572],
            [0.9266, 0.0, -0.2396],
        ]
    )

    specs = synthon_primitive_class_specs(atoms, coords, include_angles=False)
    patterns = {pattern for spec in specs for pattern in spec.patterns}

    assert {"R(1,2)", "R(1,3)"} <= patterns


def test_synthon_advisor_refinement_level_changes_class_granularity():
    from matrix_morpheus import synthon_level_for_budget, synthon_primitive_class_specs

    atoms = ("C", "C", "O", "H", "H", "H", "H", "H")
    coords = np.array(
        [
            [0.000, 0.000, 0.000],
            [1.520, 0.000, 0.000],
            [2.900, 0.000, 0.000],
            [-0.540, 0.930, 0.000],
            [-0.540, -0.930, 0.000],
            [1.520, 1.030, 0.000],
            [1.520, -1.030, 0.000],
            [3.240, 0.900, 0.000],
        ]
    )

    coarse = synthon_primitive_class_specs(atoms, coords, level="coarse")
    fine = synthon_primitive_class_specs(atoms, coords, level="fine")

    assert len(coarse) <= len(fine)
    assert synthon_level_for_budget(4) == "coarse"
    assert synthon_level_for_budget(8) == "medium"
    assert synthon_level_for_budget(20) == "fine"


def test_semiexp_advisor_suggests_disjoint_dominant_gic_classes():
    from matrix_morpheus import suggest_parameter_classes

    labels = (
        "GIC001 AStr [ 0.90*R(1,2)+0.10*R(2,3)]",
        "GIC002 AStr [ 0.88*R(2,3)+0.05*R(1,4)]",
        "GIC003 AAng [ 0.82*A(1,2,3)]",
        "GIC004 AAng [ 0.78*A(2,3,4)]",
        "GIC005 AAng [ 0.91*A(1,5,2)]",
    )

    classes = suggest_parameter_classes(("C", "C", "C", "C", "H"), labels)

    assert (
        "CC_stretches",
        ("GIC001", "GIC002"),
        "shared",
    ) in [(item.name, item.patterns, item.mode) for item in classes]
    assert (
        "CCC_bends",
        ("GIC003", "GIC004"),
        "shared",
    ) in [(item.name, item.patterns, item.mode) for item in classes]
    assert (
        "XH_angle_directions",
        ("GIC005",),
        "fixed",
    ) in [(item.name, item.patterns, item.mode) for item in classes]


def test_morpheus_xyzin_config_reads_auto_predicates_and_synthon_advisor():
    from matrix_morpheus import parse_morpheus_input_config

    xyzin = """#MORPHEUS
COORDINATE_MODEL = gic
OBSERVABLE = moments
COMPONENTS = Ia,Ib,Ic
PREDICATES = INITIAL_GEOMETRY REFERENCE_LEVEL=high DISTANCE_SIGMA=AUTO ANGLE_SIGMA=AUTO
PREDICATE_SCOPE = xy_bonds,xh_bonds
PRIMITIVE_CLASS_ADVISOR = AUTO_SYNTHON INCLUDE=bonds MIN_GROUP_SIZE=2
SYNTHON_LEVEL = fine
PRIMITIVE_CLASS_BUDGET = auto
"""

    config = parse_morpheus_input_config(xyzin.splitlines()[1:])

    assert config.initial_geometry_predicates.distance_sigma_angstrom == pytest.approx(0.0015)
    assert config.initial_geometry_predicates.angle_sigma_degree == pytest.approx(0.15)
    assert config.synthon_primitive_classes.enabled
    assert config.synthon_primitive_classes.level == "fine"
    assert config.synthon_primitive_classes.include_bonds
    assert not config.synthon_primitive_classes.include_angles
    assert config.primitive_class_budget == "auto"


def test_morpheus_xyzin_config_normalizes_rotational_component_lists():
    from matrix_morpheus import parse_morpheus_input_config

    config = parse_morpheus_input_config(
        [
            "COORDINATE_MODEL = gic",
            "OBSERVABLE = rotational_constants",
            "COMPONENTS = A,B,C",
        ]
    )

    assert config.components == "ABC"


def test_initial_geometry_predicates_separate_xy_and_xh_bonds():
    from matrix_morpheus import initial_geometry_predicates

    atoms = ("C", "O", "H", "H")
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [-0.7, 0.9, 0.0],
            [1.8, 0.9, 0.0],
        ]
    )

    xy = initial_geometry_predicates(
        atoms,
        coords,
        distance_sigma_angstrom=0.003,
        angle_sigma_degree=0.3,
        dihedral_sigma_degree=0.5,
        scope=("xy_bonds",),
    )
    xh = initial_geometry_predicates(
        atoms,
        coords,
        distance_sigma_angstrom=0.003,
        angle_sigma_degree=0.3,
        dihedral_sigma_degree=0.5,
        scope=("xh_bonds",),
    )

    assert {item.label_pattern for item in xy} == {"R(1,2)"}
    assert {item.label_pattern for item in xh} == {"R(1,3)", "R(2,4)"}


def test_initial_geometry_predicates_include_hydrogen_angles_dihedrals_and_oops():
    from matrix_morpheus import initial_geometry_predicates

    atoms = ("C", "O", "H", "H", "H")
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [-0.7, 0.9, 0.1],
            [0.0, -0.9, 0.1],
            [1.8, 0.9, 0.1],
        ]
    )

    predicates = initial_geometry_predicates(
        atoms,
        coords,
        distance_sigma_angstrom=0.003,
        angle_sigma_degree=0.3,
        dihedral_sigma_degree=0.5,
        scope=("xh_angles", "dihedrals", "oops"),
    )
    labels = {item.label_pattern for item in predicates}

    assert {"A(2,1,3)", "A(2,1,4)", "A(3,1,4)"} <= labels
    assert "D(3,1,2,5)" in labels
    assert {"U(1,2,3,4)", "U(1,2,4,3)", "U(1,3,4,2)"} <= labels


def test_initial_geometry_predicates_include_interfragment_distances():
    from matrix_morpheus import initial_geometry_predicates

    atoms = ("O", "H", "O", "H", "H")
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.95, 0.0],
            [2.7, 0.0, 0.0],
            [2.7, 0.95, 0.0],
            [2.7, -0.95, 0.0],
        ]
    )

    predicates = initial_geometry_predicates(
        atoms,
        coords,
        distance_sigma_angstrom=0.003,
        angle_sigma_degree=0.3,
        dihedral_sigma_degree=0.5,
        scope=("interfragment_distances",),
    )
    labels = {item.label_pattern for item in predicates}

    assert "R(1,3)" in labels
    assert "R(2,3)" in labels
    assert "R(2,4)" not in labels
    assert all(item.source == "initial_geometry_interfragment_distance" for item in predicates)


def test_initial_geometry_predicates_reject_unknown_scope():
    from matrix_morpheus import initial_geometry_predicates

    with pytest.raises(ValueError, match="Unknown initial-geometry predicate scope"):
        initial_geometry_predicates(
            ("H", "H"),
            np.array([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]]),
            distance_sigma_angstrom=0.003,
            angle_sigma_degree=0.3,
            dihedral_sigma_degree=0.5,
            scope=("not_a_scope",),
        )


def test_fragment_internal_coordinates_are_auto_protected():
    from matrix_morpheus.coordinate_model import (
        _fragment_atom_sets_from_primitives,
        _fragment_internal_fixed_primitives,
        _fragment_internal_gic_patterns,
    )
    from matrix_smith.coordinate_kernel.primitives import Primitive

    atoms = ("O", "H", "H", "O", "H", "H")
    coords = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.95, 0.0, 0.0],
            [-0.25, 0.9, 0.0],
            [3.0, 0.0, 0.0],
            [3.95, 0.0, 0.0],
            [2.75, 0.9, 0.0],
        ],
        dtype=float,
    )
    prims = (
        Primitive("frag_dist", (0, 1, 2), ref=(3, 4, 5)),
        Primitive("frag_trans", (3, 4, 5), ref=(0, 1, 2), mode=0),
        Primitive("bond", (0, 1)),
        Primitive("bond", (3, 4)),
        Primitive("bond", (2, 3)),
    )
    u_matrix = np.eye(len(prims))
    labels = (
        "GIC001 SMITH FCDi0001 irrep=A NONE",
        "GIC002 SMITH FTrn0001 irrep=A NONE",
        "GIC003 SMITH Str0001 irrep=A R(1,2)",
        "GIC004 SMITH Str0002 irrep=A R(4,5)",
        "GIC005 SMITH Str0003 irrep=A R(3,4)",
    )

    fragments = _fragment_atom_sets_from_primitives(prims)
    fixed = _fragment_internal_fixed_primitives(atoms, coords, prims, fragments)
    fixed_patterns = _fragment_internal_gic_patterns(prims, u_matrix, labels, fragments)

    assert fragments == (frozenset({0, 1, 2}), frozenset({3, 4, 5}))
    assert {item.atoms for item in fixed if item.kind == "bond"} >= {(0, 1), (0, 2), (3, 4), (3, 5)}
    assert labels[2] in fixed_patterns
    assert labels[3] in fixed_patterns
    assert labels[0] not in fixed_patterns
    assert labels[1] not in fixed_patterns
    assert labels[4] not in fixed_patterns


def test_kraitchman_seed_predicates_can_use_partial_seed_atoms():
    from matrix_morpheus import (
        kraitchman_seed_predicates,
        read_geometry_input,
        read_observations_toml,
    )

    root = Path(__file__).resolve().parents[1]
    geometry = read_geometry_input(
        root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz"
    )
    observations = read_observations_toml(
        root / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml"
    )

    conservative = kraitchman_seed_predicates(
        geometry.atoms,
        geometry.coordinates_angstrom,
        observations,
    )
    partial = kraitchman_seed_predicates(
        geometry.atoms,
        geometry.coordinates_angstrom,
        observations,
        require_all_atoms_seeded=False,
    )

    assert conservative == ()
    assert {item.label_pattern for item in partial} == {"R(1,2)", "R(1,3)", "A(2,1,3)"}
    assert all(item.source.startswith("kraitchman_seed") for item in partial)


def test_semiexp_sensitivity_advisor_generates_gic_predicates(tmp_path):
    from matrix_morpheus import (
        SemiexperimentalFitRequest,
        advise_semiexperimental_gic_sensitivity,
        read_observations_toml,
    )

    root = Path(__file__).resolve().parents[1]
    geometry = root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz"
    observations = read_observations_toml(
        root / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml"
    )
    request = SemiexperimentalFitRequest(geometry, observations)

    advisor = advise_semiexperimental_gic_sensitivity(
        request,
        fit_relative_threshold=1.1,
        fixed_relative_threshold=-1.0,
        min_fit_count=0,
    )
    csv_path = tmp_path / "advisor.csv"
    csv_path.write_text(advisor.csv, encoding="utf-8")

    assert advisor.predicate_count == len(advisor.predicates) > 0
    assert advisor.fit_count == 0
    assert all(item.source == "morpheus_sensitivity_advisor" for item in advisor.predicates)
    assert "relative_sensitivity,chemical_role,current_state,suggested_state" in (
        csv_path.read_text(encoding="utf-8")
    )


def test_semiexp_conditioning_preview_counts_expression_constraints():
    from matrix_morpheus import (
        SemiexperimentalFitRequest,
        preview_semiexperimental_conditioning,
        read_observations_toml,
    )

    root = Path(__file__).resolve().parents[1]
    geometry = root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz"
    observations = read_observations_toml(
        root / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml"
    )
    unconstrained = preview_semiexperimental_conditioning(
        SemiexperimentalFitRequest(geometry, observations)
    )
    constrained = preview_semiexperimental_conditioning(
        SemiexperimentalFitRequest(
            geometry,
            observations,
            fixed_parameters=("HOH(Frozen,Value=104.5)=A(2,1,3)",),
        )
    )

    assert unconstrained.n_effective_parameters == 2
    assert constrained.n_effective_parameters == 1
    assert constrained.rank == 1


def test_semiexp_sensitivity_advisor_keeps_isotopologue_coverage():
    from matrix_morpheus import (
        SemiexperimentalFitRequest,
        advise_semiexperimental_gic_sensitivity,
        read_observations_toml,
    )

    root = Path(__file__).resolve().parents[1]
    geometry = root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz"
    observations = read_observations_toml(
        root / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml"
    )
    expanded = observations * 12
    request = SemiexperimentalFitRequest(geometry, expanded)

    advisor = advise_semiexperimental_gic_sensitivity(
        request,
        fit_relative_threshold=2.0,
    )

    assert advisor.fit_count == 2
    assert any(row.reason == "minimum_isotopologue_coverage" for row in advisor.rows)


def test_semiexp_sensitivity_advisor_prefers_soft_inter_coordinates():
    from matrix_morpheus.report import _sensitivity_selected_fit_labels

    candidates = [
        ("GIC001 SMITH AStr0001 irrep=A R(1,2)", 1.0, 100.0, 1.0, ""),
        ("GIC002 SMITH APsAn0001 irrep=A NONE", 0.0, 10.0, 0.1, ""),
        ("GIC003 SMITH APsTo0001 irrep=A NONE", 0.0, 9.0, 0.09, ""),
        ("GIC004 SMITH AStrD001 irrep=A LINEAR_COMBINATION", 0.0, 8.0, 0.08, ""),
        ("GIC005 SMITH ABendD001 irrep=A LINEAR_COMBINATION", 0.0, 7.0, 0.07, ""),
    ]

    selected = _sensitivity_selected_fit_labels(
        candidates,
        free_budget=3,
        required_fit=3,
        fit_relative_threshold=0.5,
    )

    assert selected == {"GIC002", "GIC003", "GIC004"}


def test_semiexp_sensitivity_advisor_scales_soft_gic_predicates():
    from matrix_morpheus.report import (
        _sensitivity_fit_regularization_sigma,
        _sensitivity_predicate_sigma,
    )

    soft = "GIC001 SMITH APsAn0001 irrep=A NONE"
    hard = "GIC002 SMITH AStr0001 irrep=A R(1,2)"
    soft_sigma = _sensitivity_predicate_sigma(
        soft,
        relative=0.01,
        fit_relative_threshold=0.5,
        distance_sigma_angstrom=0.003,
        angle_sigma_degree=0.3,
        torsion_sigma_degree=0.5,
        soft_predicate_scale=0.5,
        null_predicate_scale=0.25,
    )
    hard_fit_sigma = _sensitivity_fit_regularization_sigma(
        hard,
        relative=1.0,
        fit_regularization_scale=2.0,
        distance_sigma_angstrom=0.003,
        angle_sigma_degree=0.3,
        torsion_sigma_degree=0.5,
    )
    soft_fit_sigma = _sensitivity_fit_regularization_sigma(
        soft,
        relative=1.0,
        fit_regularization_scale=2.0,
        distance_sigma_angstrom=0.003,
        angle_sigma_degree=0.3,
        torsion_sigma_degree=0.5,
    )

    assert soft_sigma == pytest.approx(np.deg2rad(0.5) * 0.5 * 0.25)
    assert hard_fit_sigma == 0.0
    assert soft_fit_sigma == pytest.approx(np.deg2rad(0.5) * 4.0)


def test_oracle_semiexp_cli_runs_water_gic(tmp_path):
    from matrix_core.cli import main
    from matrix_morpheus import read_morpheus_section

    root = Path(__file__).resolve().parents[1]
    outdir = tmp_path / "run"
    xyzin = tmp_path / "xyzin"
    status = main(
        [
            "semiexp",
            "--xyz",
            str(root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz"),
            "--observations",
            str(root / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml"),
            "--xyzin",
            str(xyzin),
            "--outdir",
            str(outdir),
            "--coordinate-model",
            "gic",
            "--include-r0-report",
            "--max-iter",
            "2",
        ],
        repo_root=root,
    )

    manifest = json.loads((outdir / "semiexp_manifest.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((outdir / "semiexp_checkpoint.json").read_text(encoding="utf-8"))
    section = read_morpheus_section(xyzin)
    weight_diagnostics = (outdir / "semiexp_weight_diagnostics.csv").read_text(encoding="utf-8")

    assert status == 0
    assert manifest["schema_version"] == "oracle.run.v1"
    assert manifest["backend"]["backtransform"].startswith("LINK hybrid typed SONIC")
    assert manifest["outputs"]["weight_diagnostics"].endswith("semiexp_weight_diagnostics.csv")
    assert checkpoint["schema"] == "oracle.semiexp.checkpoint.v1"
    assert section.status == "complete"
    assert section.run_dir == outdir
    assert section.manifest_path == outdir / "semiexp_manifest.json"
    assert section.html_report_path == outdir / "semiexp_report.html"
    assert section.latex_tables_path == outdir / "semiexp_results.tex"
    assert section.coordinate_model == "gic"
    assert section.iterations <= 2
    assert section.parameter_count > 0
    assert "MATRIX/MORPHEUS semiexperimental equilibrium-geometry fit" in (
        outdir / "semiexp_report.txt"
    ).read_text(encoding="utf-8")
    assert "Publishable Summary" in (outdir / "semiexp_report.html").read_text(encoding="utf-8")
    assert (outdir / "semiexp_report.html").is_file()
    standalone = (outdir / "semiexp_results.tex").read_text(encoding="utf-8")
    assert standalone.startswith("\\documentclass")
    assert "\\section*{Final Cartesian geometry}" in standalone
    assert "\\section*{Molecular structure}" in standalone
    assert "Structural path: input, $r_0$, $r_s$, and $r_e^{\\rm SE}$" in standalone
    assert "$\\sigma(r_0)$" in standalone
    assert "$\\sigma(r_e^{\\rm SE})$" in standalone
    assert "substitution coordinates" in standalone
    assert "\\begin{tikzpicture}" in standalone
    assert "\\section*{Final SONIC geometry and uncertainties}" in standalone
    assert "posterior s.d." in standalone
    assert "ID & SONIC & Value & $\\sigma$ & Unit & Uncertainty" in standalone
    assert "\\subsection*{Exact SONIC definitions}" in standalone
    assert standalone.rstrip().endswith("\\end{document}")
    assert (outdir / "semiexp_results.pdf").read_bytes().startswith(b"%PDF-")
    assert "base_weight,robust_weight,effective_weight" in weight_diagnostics
    assert "studentized_residual,cooks_distance" in weight_diagnostics


def test_semiexp_reliable_delivery_cleanup_keeps_only_shareable_outputs(tmp_path):
    from matrix_core.cli import _prune_semiexp_delivery_artifacts

    keep = {
        "semiexp_geometry.xyz",
        "semiexp_report.html",
        "semiexp_results.tex",
        "semiexp_results.pdf",
        "semiexp_manifest.json",
        "semiexp_geometry_safety.json",
    }
    for name in keep:
        (tmp_path / name).write_text("{}\n" if name.endswith(".json") else "result\n")
    (tmp_path / "semiexp_covariance.csv").write_text("diagnostic\n")
    intermediate = tmp_path / "_sensitivity_gate"
    intermediate.mkdir()
    (intermediate / "scratch.txt").write_text("scratch\n")
    (tmp_path / "semiexp_manifest.json").write_text(
        json.dumps({"outputs": {"old": "removed"}, "output_sha256": {}, "parameters": {}})
    )

    retained = _prune_semiexp_delivery_artifacts(tmp_path, keep)

    assert set(retained) == keep
    assert not (tmp_path / "semiexp_covariance.csv").exists()
    assert not intermediate.exists()
    manifest = json.loads((tmp_path / "semiexp_manifest.json").read_text())
    assert manifest["parameters"]["delivery_cleanup"] == "reliable_result_minimal"
    assert set(manifest["outputs"]) == {
        "geometry",
        "html_report",
        "latex_standalone",
        "latex_pdf",
        "geometry_safety",
    }


def test_semiexp_cli_writes_sensitivity_advisor_csv(tmp_path):
    from matrix_core.cli import main

    root = Path(__file__).resolve().parents[1]
    outdir = tmp_path / "run"
    xyzin = tmp_path / "xyzin"
    status = main(
        [
            "semiexp",
            "--xyz",
            str(root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz"),
            "--observations",
            str(root / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml"),
            "--xyzin",
            str(xyzin),
            "--outdir",
            str(outdir),
            "--coordinate-model",
            "gic",
            "--sensitivity-advisor",
            "--sensitivity-fit-threshold",
            "1.1",
            "--sensitivity-fixed-threshold",
            "-1.0",
            "--sensitivity-min-fit",
            "none",
            "--max-iter",
            "1",
        ],
        repo_root=root,
    )

    advisor_csv = (outdir / "semiexp_sensitivity_advisor.csv").read_text(encoding="utf-8")
    weight_diagnostics = (outdir / "semiexp_weight_diagnostics.csv").read_text(encoding="utf-8")

    assert status == 0
    assert "below_fit_threshold" in advisor_csv
    assert ",predicate," in advisor_csv
    assert "morpheus_sensitivity_advisor" not in weight_diagnostics


def test_semiexp_cli_applies_sensitivity_advisor_only_when_requested(tmp_path):
    from matrix_core.cli import main

    root = Path(__file__).resolve().parents[1]
    outdir = tmp_path / "run"
    xyzin = tmp_path / "xyzin"
    status = main(
        [
            "semiexp",
            "--xyz",
            str(root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz"),
            "--observations",
            str(root / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml"),
            "--xyzin",
            str(xyzin),
            "--outdir",
            str(outdir),
            "--coordinate-model",
            "gic",
            "--sensitivity-advisor",
            "--apply-sensitivity-advisor",
            "--sensitivity-fit-threshold",
            "1.1",
            "--sensitivity-fixed-threshold",
            "-1.0",
            "--sensitivity-min-fit",
            "none",
            "--max-iter",
            "1",
        ],
        repo_root=root,
    )

    weight_diagnostics = (outdir / "semiexp_weight_diagnostics.csv").read_text(encoding="utf-8")

    assert status == 0
    assert "morpheus_sensitivity_advisor" in weight_diagnostics


def test_semiexp_sensitivity_gate_rejects_invalid_chemical_model(tmp_path):
    from matrix_core.cli import _sensitivity_safe_apply_gate

    class InvalidChemicalModel(Exception):
        pass

    def fit_stub(request, **kwargs):
        raise InvalidChemicalModel("base model is underdetermined")

    gate = _sensitivity_safe_apply_gate(
        base_request=object(),
        candidate_request=object(),
        fit_semiexperimental_geometry=fit_stub,
        outdir=tmp_path / "gate",
        max_iter=1,
        step=1.0e-3,
        damping=1.0,
        max_step=0.05,
        prune_condition=1.0e8,
        rot_rel_tol=0.02,
        rot_abs_tol=1.0e-3,
        condition_factor=10.0,
        max_bond_delta=0.01,
        max_angle_delta=1.0,
    )

    assert gate["accepted"] is False
    assert gate["reason"] == "chemical_model_invalid"
    assert "base model is underdetermined" in gate["base_error"]
    assert "chemical predicates" in gate["action"]


def test_semiexp_cli_accepts_standard_xyzin_morpheus_input(tmp_path):
    from matrix_core.cli import main
    from matrix_morpheus import prepare_semiexperimental_xyzin, read_morpheus_section

    root = Path(__file__).resolve().parents[1]
    xyzin = tmp_path / "water.xyzin"
    prepare_semiexperimental_xyzin(
        root / "packages/matrix-morpheus/examples/semiexp/water/parent.xyz",
        observations_source=root
        / "packages/matrix-morpheus/examples/semiexp/water/isotopologues.toml",
        xyzin_path=xyzin,
    )
    xyzin.write_text(
        xyzin.read_text(encoding="utf-8")
        + """

#MORPHEUS
COORDINATE_MODEL = cartesian_symmetry
OBSERVABLE = moments
COMPONENTS = Ia,Ib
FIT_COORDINATES = cartesian_symmetry
PREDICATES = INITIAL_GEOMETRY DISTANCE_SIGMA=0.003 ANGLE_SIGMA=0.3 DIHEDRAL_SIGMA=0.5
PREDICATE_SCOPE = xh_bonds
""",
        encoding="utf-8",
    )
    outdir = tmp_path / "run"

    status = main(
        [
            "semiexp",
            "--xyzin",
            str(xyzin),
            "--outdir",
            str(outdir),
            "--max-iter",
            "1",
            "--no-write-section",
        ],
        repo_root=root,
    )

    report = (outdir / "semiexp_report.txt").read_text(encoding="utf-8")
    weights = (outdir / "semiexp_weight_diagnostics.csv").read_text(encoding="utf-8")
    standalone = (outdir / "semiexp_results.tex").read_text(encoding="utf-8")
    section = read_morpheus_section(xyzin)

    assert status == 0
    assert "coordinate_model = cartesian_symmetry" in report
    assert "qm_predicate = R(1,2); value=0.9572; sigma=0.003" in report
    assert "qm_predicate = R(1,3); value=" in report
    assert ",predicate," in weights
    assert "\\section*{Final SONIC geometry and uncertainties}" in standalone
    assert "GIC001" in standalone
    assert "posterior s.d." in standalone
    assert section.coordinate_model == "cartesian_symmetry"
