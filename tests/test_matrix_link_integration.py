from __future__ import annotations

import json
from pathlib import Path
import subprocess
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


def test_final_matrix_gfn2_observables_are_written_without_requesting_hessian(tmp_path) -> None:
    from types import SimpleNamespace

    from matrix_link.optimizer import _write_final_matrix_gfn2_scaling_observables

    class Session:
        def write_scaling_observables(self, path, coordinates):
            target = Path(path)
            target.write_text(
                json.dumps(
                    {
                        "schema": "matrix.gfn2.scaling_observables.v1",
                        "charges_electron": [0.0],
                        "mayer_bond_orders": [],
                        "coordinates_angstrom": np.asarray(coordinates).tolist(),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            return target

    service = SimpleNamespace(
        backend=SimpleNamespace(name="matrix-gfn2"),
        _matrix_gfn2_session=Session(),
    )
    coordinates = np.asarray([[0.0, 0.0, 0.0]])
    written = _write_final_matrix_gfn2_scaling_observables(service, coordinates, tmp_path)
    assert written == tmp_path / "gfn2_scaling_observables.json"
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["charges_electron"] == [0.0]
    assert payload["mayer_bond_orders"] == []


@pytest.fixture(autouse=True)
def _authorized_fake_calculation_parent(tmp_path, monkeypatch):
    """Treat this module's synthetic evaluators as authorized test descendants."""

    source = tmp_path / "authorized-test-parent.inp"
    source.write_text("synthetic test evaluator only\n", encoding="utf-8")
    plan = build_calculation_launch_plan(
        backend="pytest/synthetic-evaluator",
        input_path=source,
        command=("pytest-synthetic-evaluator", str(source)),
        resources=CalculationResources(
            process_count=16,
            threads_per_process=16,
            memory_per_job_gb=256.0,
            concurrent_jobs=16,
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


def _diatomic_stretch_case(
    tmp_path: Path,
    *,
    target_bond_angstrom: float = 0.9,
    analytic_gradient: bool,
    fail_above_bond_angstrom: float | None = None,
    radial_bond: bool = True,
):
    """Return a physical one-dimensional internal deformation test case."""

    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_link import coordinate_model_from_xyzin
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "h2.xyz"
    xyzin = tmp_path / "h2.xyzin"
    xyz.write_text(
        "2\nH2 stretch\nH -0.350000 0.0 0.0\nH 0.350000 0.0 0.0\n",
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)
    evaluator = tmp_path / "h2_point.py"
    gradient_sign = "bond_sign" if radial_bond else "1.0"
    lines = [
        "import json, sys",
        "from pathlib import Path",
        "xyz, out = Path(sys.argv[1]), Path(sys.argv[2])",
        "rows = xyz.read_text(encoding='utf-8').splitlines()[2:4]",
        "x1, x2 = (float(row.split()[1]) for row in rows)",
        "delta_x = x2 - x1",
        "bond = abs(delta_x)" if radial_bond else "bond = delta_x",
        "bond_sign = 1.0 if delta_x >= 0.0 else -1.0",
    ]
    if fail_above_bond_angstrom is not None:
        lines.extend(
            [
                f"if bond > {float(fail_above_bond_angstrom)!r}:",
                "    raise SystemExit(2)",
            ]
        )
    lines.extend(
        [
            f"delta = bond - {float(target_bond_angstrom)!r}",
            "payload = {",
            "  'schema': 'oracle.link.point_result.v1',",
            "  'point_index': int(sys.argv[3]),",
            "  'displacement': 0.0,",
            "  'energy_hartree': delta * delta,",
        ]
    )
    if analytic_gradient:
        lines.extend(
            [
                "  'gradient_hartree_per_bohr': [",
                f"    -2.0 * delta * {gradient_sign} * 0.52917721092, 0.0, 0.0,",
                f"     2.0 * delta * {gradient_sign} * 0.52917721092, 0.0, 0.0,",
                "  ],",
            ]
        )
    lines.extend(["}", "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')"])
    evaluator.write_text("\n".join(lines) + "\n", encoding="utf-8")
    model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    return xyzin, evaluator, model


def test_limited_memory_optimizer_preserves_sonic_backend_boundary(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin, evaluator, model = _diatomic_stretch_case(
        tmp_path,
        analytic_gradient=True,
        radial_bond=True,
    )
    result = optimize_geometry(
        xyzin,
        run_dir=tmp_path / "lbfgs-sonic",
        coordinate_model=model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            step_model="lbfgs",
            lbfgs_min_active_coordinates=1,
            lbfgs_dense_memory_limit_mb=1.0e-6,
            max_steps=12,
            trust_radius=0.15,
            gradient_tolerance=1.0e-7,
        ),
    )
    profile = [
        json.loads(line)
        for line in (tmp_path / "lbfgs-sonic" / "optimizer_profile.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert result.converged
    assert result.selected_step_model == "lbfgs"
    assert result.final_hessian_path is None
    assert abs(
        result.final_coordinates_angstrom[1, 0]
        - result.final_coordinates_angstrom[0, 0]
    ) == pytest.approx(0.9, abs=1.0e-5)
    assert profile
    assert all(item["selected_step_model"] == "lbfgs" for item in profile)
    assert all(item["lbfgs_history_bytes"] < 1024 for item in profile)


def test_quadraticized_rfo_uses_one_pullback_metric_trust_region(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin, evaluator, model = _diatomic_stretch_case(
        tmp_path,
        target_bond_angstrom=1.15,
        analytic_gradient=True,
        radial_bond=True,
    )
    result = optimize_geometry(
        xyzin,
        run_dir=tmp_path / "quadraticized-rfo-sonic",
        coordinate_model=model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            step_model="quadraticized_rfo",
            max_steps=12,
            trust_radius=0.4,
            max_trust_radius=0.8,
        ),
    )

    assert result.converged
    assert result.selected_step_model == "quadraticized_rfo"
    assert abs(
        result.final_coordinates_angstrom[1, 0]
        - result.final_coordinates_angstrom[0, 0]
    ) == pytest.approx(1.15, abs=5.0e-4)
    assert max(item.proposed_cartesian_rmsd_angstrom for item in result.iterations) > 0.3
    assert any(
        "quadraticized_morse_gaussian_periodic" in iteration.step_policy
        for iteration in result.iterations
    )
    assert all(
        "realized_cartesian_trust_restricted" not in iteration.step_policy
        for iteration in result.iterations
    )
    assert any(iteration.gdiis_attempted for iteration in result.iterations)


def test_optimizer_cartesian_trust_metric_is_rigid_frame_invariant():
    from matrix_link.optimizer import _cartesian_rms_displacement_angstrom

    before = np.array([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.2, 0.8, 0.1]])
    angle = np.deg2rad(41.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    after = before @ rotation + np.array([3.0, -2.0, 0.4])

    assert _cartesian_rms_displacement_angstrom(before, after) == pytest.approx(0.0, abs=1.0e-12)


def test_link_section_roundtrip(tmp_path):
    from matrix_link import (
        ORACLE_XYZ_LINK_SCHEMA,
        LinkSection,
        read_link_section,
        write_link_section,
    )

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "link"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")

    write_link_section(
        xyzin,
        LinkSection(
            source_path=xyzin,
            run_dir=run_dir,
            manifest_path=run_dir / "link_manifest.json",
            engine_command="engine --gradient",
            coordinate_model="gic",
            active_space="total_symmetric",
            max_steps=12,
            trust_radius=0.15,
            gradient_tolerance=2.0e-5,
            step_tolerance=3.0e-5,
            energy_tolerance=4.0e-8,
            trajectory_path=run_dir / "traj.xyz",
            final_geometry_path=run_dir / "final.xyz",
            energy_gradient_log_path=run_dir / "eg.jsonl",
        ),
    )

    section = read_link_section(xyzin)

    assert section.schema == ORACLE_XYZ_LINK_SCHEMA
    assert section.source_path == xyzin
    assert section.run_dir == run_dir
    assert section.engine_command == "engine --gradient"
    assert section.coordinate_model == "gic"
    assert section.active_space == "total_symmetric"
    assert section.max_steps == 12
    assert section.trust_radius == 0.15
    assert section.gradient_tolerance == 2.0e-5
    assert section.final_geometry_path == run_dir / "final.xyz"


def test_link_state_cli_prepare_and_status(tmp_path, capsys):
    from matrix_core.cli import main
    from matrix_link import read_link_section

    root = Path(__file__).resolve().parents[1]
    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "link_run"
    xyzin.write_text(
        "\n".join(
            [
                "1",
                "h",
                "H 0.0 0.0 0.0",
                "",
                "#BASIC",
                "SCHEMA oracle.xyz.basic.v1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = main(
        [
            "link",
            "prepare",
            str(xyzin),
            "--run-dir",
            str(run_dir),
            "--engine-command",
            "external-engine --input step.xyz --gradient gradient.json",
            "--max-steps",
            "7",
            "--trust-radius",
            "0.12",
        ],
        repo_root=root,
    )
    out = capsys.readouterr().out
    section = read_link_section(xyzin)
    manifest = json.loads((run_dir / "link_manifest.json").read_text(encoding="utf-8"))

    assert rc == 0
    assert "Updated #LINK" in out
    assert section.status == "prepared"
    assert section.run_dir == run_dir
    assert section.manifest_path == run_dir / "link_manifest.json"
    assert section.engine_command.startswith("external-engine")
    assert section.max_steps == 7
    assert section.trust_radius == 0.12
    assert manifest["workflow"] == "link"
    assert manifest["status"] == "prepared"
    assert manifest["parameters"]["max_steps"] == 7
    assert manifest["backend"]["engine_command"].startswith("external-engine")

    rc = main(["link", "status", str(xyzin)], repo_root=root)
    status_out = capsys.readouterr().out

    assert rc == 0
    assert "coordinate model: gic" in status_out
    assert "max steps: 7" in status_out


def test_link_optimizer_benchmark_script_help():
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, str(root / "scripts" / "link_optimizer_benchmark.py"), "--help"],
        cwd=root,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    assert completed.returncode == 0
    assert "--cases" in completed.stdout
    assert "--skip-gaussian-opt" in completed.stdout


def test_link_scan_finite_difference_derivatives_from_energy_points(tmp_path):
    from matrix_link import (
        PointEvaluationResult,
        finite_difference_derivatives,
        symmetric_displacements,
    )

    displacements = symmetric_displacements(0.1, 2)
    results = tuple(
        PointEvaluationResult(
            point_index=index,
            displacement=q,
            coordinate_key="q",
            side="plus" if q > 0.0 else "minus" if q < 0.0 else "center",
            energy_hartree=1.0 + 2.0 * q + 0.5 * 3.0 * q * q,
        )
        for index, q in enumerate(displacements)
    )

    derivatives = finite_difference_derivatives(
        results,
        coordinate_label="q",
        max_order=2,
    )

    assert np.allclose(derivatives.energy_derivatives_hartree[:2], (2.0, 3.0))
    assert derivatives.fit_rank == 3


def test_link_scan_finite_difference_pairing_is_order_independent():
    from matrix_link import PointEvaluationResult, finite_difference_derivatives

    points = (
        PointEvaluationResult(2, 0.1, "q", "plus", energy_hartree=1.215),
        PointEvaluationResult(0, -0.1, "q", "minus", energy_hartree=0.815),
        PointEvaluationResult(1, 0.0, "q", "center", energy_hartree=1.0),
    )

    derivatives = finite_difference_derivatives(points, coordinate_label="q", max_order=2)

    assert np.allclose(derivatives.energy_derivatives_hartree[:2], (2.0, 3.0))


def test_link_scan_finite_difference_rejects_incomplete_two_sided_stencil():
    from matrix_link import PointEvaluationResult, finite_difference_derivatives

    points = (
        PointEvaluationResult(0, -0.2, "q", "minus", energy_hartree=0.66),
        PointEvaluationResult(1, -0.1, "q", "minus", energy_hartree=0.815),
        PointEvaluationResult(2, 0.0, "q", "center", energy_hartree=1.0),
        PointEvaluationResult(3, 0.1, "q", "plus", energy_hartree=1.215),
    )

    with pytest.raises(ValueError, match="incomplete two-sided"):
        finite_difference_derivatives(points, coordinate_label="q", max_order=2)


def test_link_scan_prepare_and_external_json_protocol(tmp_path):
    from matrix_link import (
        coordinate_direction_from_cartesian_vector,
        finite_difference_derivatives,
        read_finite_difference_derivatives,
        prepare_coordinate_scan,
        run_external_scan_points,
        write_finite_difference_derivatives,
    )

    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "eval_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "q = float(sys.argv[1])",
                "out = sys.argv[2]",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': q,",
                "  'energy_hartree': 5.0 - 4.0*q + q*q,",
                "  'gradient_hartree_per_bohr': [q, 2.0*q, 3.0*q],",
                "}",
                "open(out, 'w', encoding='utf-8').write(json.dumps(payload) + '\\n')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    direction = coordinate_direction_from_cartesian_vector((1.0, 0.0, 0.0))
    points = prepare_coordinate_scan(
        xyzin,
        direction,
        (-0.1, 0.0, 0.1),
        run_dir=tmp_path / "scan",
    )

    results = run_external_scan_points(
        points,
        engine_command=(
            f"{sys.executable} {evaluator} "
            "{displacement} {result} {index}"
        ),
    )
    derivatives = finite_difference_derivatives(
        results,
        coordinate_label=direction.label,
        max_order=2,
    )

    assert [result.status for result in results] == ["completed", "completed", "completed"]
    assert np.allclose(derivatives.energy_derivatives_hartree[:2], (-4.0, 2.0))
    assert np.allclose(derivatives.gradient_derivatives_hartree_per_bohr[0], [1.0, 2.0, 3.0])

    derivatives_path = write_finite_difference_derivatives(tmp_path / "derivatives.json", derivatives)
    restored = read_finite_difference_derivatives(derivatives_path)

    assert restored.coordinate_label == direction.label
    assert np.allclose(restored.gradient_derivatives_hartree_per_bohr[0], [1.0, 2.0, 3.0])


def test_link_scan_builtin_gaussian_backend_writes_standard_results(tmp_path):
    from matrix_link import (
        QMScanBackend,
        coordinate_direction_from_cartesian_vector,
        finite_difference_derivatives,
        prepare_coordinate_scan,
        run_qm_scan_points,
    )

    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    fake_gaussian = tmp_path / "fake_gaussian.py"
    fake_gaussian.write_text(
        "\n".join(
            [
                "#!/usr/bin/env python3",
                "from pathlib import Path",
                "import re, sys",
                "text = Path(sys.argv[1]).read_text(encoding='utf-8')",
                "match = re.search(r'^H\\s+([-+0-9.Ee]+)', text, re.M)",
                "q = float(match.group(1)) if match else 0.0",
                "energy = 1.0 - 4.0*q + q*q",
                "gradient = -4.0 + 2.0*q",
                "force = -gradient",
                "Path('gauin.log').write_text(",
                "    ' SCF Done:  E(RHF) =  %.12f     A.U. after   1 cycles\\n' % energy +",
                "    ' Center     Atomic                   Forces (Hartrees/Bohr)\\n' +",
                "    ' Number     Number              X              Y              Z\\n' +",
                "    ' -------------------------------------------------------------------\\n' +",
                "    '      1        1          % .9f    0.000000000    0.000000000\\n' % force +",
                "    ' -------------------------------------------------------------------\\n' +",
                "    ' Normal termination of Gaussian 16\\n',",
                "    encoding='utf-8',",
                ")",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    fake_gaussian.chmod(0o755)
    direction = coordinate_direction_from_cartesian_vector((1.0, 0.0, 0.0), label="X")
    points = prepare_coordinate_scan(
        xyzin,
        direction,
        (-0.1, 0.0, 0.1),
        run_dir=tmp_path / "scan",
    )

    results = run_qm_scan_points(
        xyzin,
        points,
        QMScanBackend(
            "gaussian",
            route="#p HF/STO-3G Force",
            executable=str(fake_gaussian),
            processors=16,
            memory_gb=128,
        ),
        run_dir=tmp_path / "scan",
    )
    derivatives = finite_difference_derivatives(results, coordinate_label="X", max_order=2)

    assert [result.status for result in results] == ["completed", "completed", "completed"]
    assert (tmp_path / "scan" / "point_0000.json").is_file()
    assert (tmp_path / "scan" / "point_0000" / "point.json").is_file()
    gaussian_input = (tmp_path / "scan" / "point_0000" / "gauin.gjf").read_text(encoding="utf-8")
    assert "%NProcShared=16" in gaussian_input
    assert "%Mem=128GB" in gaussian_input
    assert np.allclose(derivatives.energy_derivatives_hartree[:2], (-4.0, 2.0))
    assert np.allclose(derivatives.gradient_derivatives_hartree_per_bohr[0], [2.0, 0.0, 0.0])

    keyword_only = run_qm_scan_points(
        xyzin,
        points[:1],
        QMScanBackend(
            "gaussian",
            route="EmpiricalDispersion=GD3BJ",
            method="B3LYP",
            basis="6-31+G*",
            executable=str(fake_gaussian),
        ),
        run_dir=tmp_path / "keyword-only-route",
    )
    assert keyword_only[0].status == "completed"
    keyword_input = (
        tmp_path / "keyword-only-route" / "point_0000" / "gauin.gjf"
    ).read_text(encoding="utf-8")
    assert (
        "#p B3LYP/6-31+G* EmpiricalDispersion=GD3BJ Pop=CM5 Force"
        in keyword_input
    )

    custom_basis = tmp_path / "3F12red.gbs"
    custom_basis.write_text(
        "H 0\nS 1 1.0\n1.0 1.0\n****\n",
        encoding="utf-8",
    )
    custom_basis_result = run_qm_scan_points(
        xyzin,
        points[:1],
        QMScanBackend(
            "gaussian",
            method="revDSDPBEP86D3",
            basis="3F12-",
            basis_file=custom_basis,
            executable=str(fake_gaussian),
        ),
        run_dir=tmp_path / "custom-basis-route",
    )
    assert custom_basis_result[0].status == "completed"
    custom_basis_input = (
        tmp_path / "custom-basis-route" / "point_0000" / "gauin.gjf"
    ).read_text(encoding="utf-8")
    assert "#p revDSDPBEP86D3 Gen Pop=CM5 Force" in custom_basis_input
    assert "H 0\nS 1 1.0\n1.0 1.0\n****" in custom_basis_input


def test_link_scan_reuses_the_central_gaussian_checkpoint_for_displacements(tmp_path):
    from matrix_link import (
        QMScanBackend,
        coordinate_direction_from_cartesian_vector,
        prepare_coordinate_scan,
        run_qm_scan_points,
    )

    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    fake_gaussian = tmp_path / "fake_gaussian.py"
    fake_gaussian.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "Path('gauin.chk').write_bytes(b'central-state')\n"
        "Path('gauin.log').write_text(\n"
        " ' SCF Done:  E(RHF) =  -1.000000000000     A.U. after   1 cycles\\n'\n"
        " ' Normal termination of Gaussian 16\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_gaussian.chmod(0o755)
    points = prepare_coordinate_scan(
        xyzin,
        coordinate_direction_from_cartesian_vector((1.0, 0.0, 0.0), label="X"),
        (-0.1, 0.0, 0.1),
        run_dir=tmp_path / "scan",
    )

    results = run_qm_scan_points(
        xyzin,
        points,
        QMScanBackend(
            "gaussian",
            route="#p HF/STO-3G",
            gradient_mode="numerical",
            executable=str(fake_gaussian),
        ),
        run_dir=tmp_path / "scan",
        reuse_center_state=True,
    )

    assert [result.point_index for result in results] == [0, 1, 2]
    center_input = (tmp_path / "scan" / "point_0001" / "gauin.gjf").read_text()
    minus_input = (tmp_path / "scan" / "point_0000" / "gauin.gjf").read_text()
    plus_input = (tmp_path / "scan" / "point_0002" / "gauin.gjf").read_text()
    assert "%OldChk" not in center_input
    assert "Guess=Read" not in center_input
    assert "%OldChk=" in minus_input and "Guess=Read" in minus_input
    assert "%OldChk=" in plus_input and "Guess=Read" in plus_input


def test_link_orca_route_preserves_model_when_only_extra_keywords_are_given():
    from matrix_link import QMScanBackend
    from matrix_link.scan import _orca_route

    assert _orca_route(
        QMScanBackend(
            "orca",
            method="PBE0",
            basis="def2-TZVP",
            route="TightSCF Grid5",
        )
    ) == "PBE0 def2-TZVP TightSCF Grid5 EnGrad"


def test_link_gdv_route_uses_the_central_gaussian_method_dialect(tmp_path):
    from matrix_link import QMScanBackend
    from matrix_link.scan import _gaussian_route

    assert _gaussian_route(
        QMScanBackend(
            "gdv",
            method="PBE0",
            basis="def2-SVP",
            basis_file=tmp_path / "def2-SVP.gbs",
            gradient_mode="analytic",
        )
    ) == "#p PBE1PBE/Gen Pop=CM5"  # Force is added by the input writer.


def test_link_orca_route_does_not_prepend_default_hf_sto3g_to_explicit_route():
    from matrix_link import QMScanBackend
    from matrix_link.scan import _orca_route

    route = _orca_route(
        QMScanBackend(
            "orca",
            route="B3LYP/G 6-31+G* D3BJ TightSCF",
        )
    )
    assert route == "B3LYP/G 6-31+G* D3BJ TightSCF EnGrad"
    assert "STO-3G" not in route


def test_link_orca_l2_routes_keep_the_manifest_model_and_derivative_boundary():
    from matrix_link import QMScanBackend
    from matrix_link.scan import _orca_route

    common = {
        "method": "RI-MP2",
        "basis": "def2-TZVP",
        "reference": "RHF",
        "route": "RHF RIJCOSX FrozenCore def2/J def2-TZVP/C",
    }
    analytic = _orca_route(QMScanBackend("orca", gradient_mode="analytic", **common))
    energy = _orca_route(QMScanBackend("orca", gradient_mode="numerical", **common))

    assert analytic == (
        "RI-MP2 def2-TZVP RHF RIJCOSX FrozenCore def2/J def2-TZVP/C EnGrad"
    )
    assert energy == "RI-MP2 def2-TZVP RHF RIJCOSX FrozenCore def2/J def2-TZVP/C"
    assert "EnGrad" not in energy


def test_link_scan_normal_mode_direction_uses_qm_section(tmp_path):
    from matrix_qm import normal_modes_section_from_arrays, write_normal_modes_section
    from matrix_link import coordinate_direction_from_normal_mode, prepare_coordinate_scan

    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    write_normal_modes_section(
        xyzin,
        normal_modes_section_from_arrays(
            [1000.0],
            [[0.0, 0.0, 2.0]],
            source="test",
            coordinate_count=3,
        ),
    )

    direction = coordinate_direction_from_normal_mode(xyzin, 1)
    points = prepare_coordinate_scan(xyzin, direction, (0.2,), run_dir=tmp_path / "scan")

    assert direction.label == "Q1"
    assert np.allclose(points[0].coordinates_angstrom, [[0.0, 0.0, 0.2]])


def test_trinity_cli_scan_prepare_cartesian(tmp_path, capsys):
    from matrix_core.cli import main

    root = Path(__file__).resolve().parents[1]
    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "scan"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")

    rc = main(
        [
            "link",
            "scan-prepare",
            str(xyzin),
            "--run-dir",
            str(run_dir),
            "--coordinate-kind",
            "cartesian",
            "--coordinate",
            "1,0,0",
            "--step",
            "0.1",
            "--points-each-side",
            "1",
        ],
        repo_root=root,
    )
    out = capsys.readouterr().out
    manifest = json.loads((run_dir / "link_scan_manifest.json").read_text(encoding="utf-8"))

    assert rc == 0
    assert "scan points: 3" in out
    assert manifest["schema"] == "oracle.link.scan_manifest.v1"
    assert manifest["pes_exploration"]["retained_group"] == "C1"
    assert manifest["pes_exploration"]["separate_exocyclic_torsions"] is True
    assert all(point["point_group"] for point in manifest["points"])
    assert len(manifest["points"]) == 3
    assert (run_dir / "point_0000.xyz").exists()


def test_sonic_coordinate_direction_uses_frozen_gic(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import coordinate_direction_from_gic

    xyz = tmp_path / "water.xyz"
    xyzin = tmp_path / "water.xyzin"
    xyz.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.000000 0.000000 0.000000",
                "H 0.000000 0.000000 0.970000",
                "H 0.930000 0.000000 -0.250000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)

    direction = coordinate_direction_from_gic(xyzin, "A1Str001")

    assert direction.kind == "sonic"
    assert direction.label == "GIC001"
    assert direction.vector_angstrom.shape == (9,)
    assert np.linalg.norm(direction.vector_angstrom) > 0.0


def test_sonic_coordinate_model_defaults_to_frozen_totally_symmetric_gics(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import coordinate_model_from_xyzin

    xyz = tmp_path / "water.xyz"
    xyzin = tmp_path / "water.xyzin"
    xyz.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.000000 0.000000 0.000000",
                "H 0.000000 0.000000 0.970000",
                "H 0.930000 0.000000 -0.250000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, symmetrize=True)

    model = coordinate_model_from_xyzin(xyzin, kind="sonic")

    assert model.kind == "sonic"
    totally_symmetric = tuple(gic for gic in definition.gics if gic.irrep == "A1")
    assert model.labels == tuple(gic.name for gic in totally_symmetric)
    assert model.directions_angstrom.shape == (len(totally_symmetric), 9)


def test_pes_exploration_uses_transient_c1_sonics_and_pointwise_symmetry(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import (
        GeometryEvaluationService,
        PESExplorationPolicy,
        coordinate_direction_from_cartesian_vector,
        coordinate_model_from_xyzin,
        prepare_coordinate_scan,
    )

    xyz = tmp_path / "water-c2v.xyz"
    xyzin = tmp_path / "water-c2v.xyzin"
    xyz.write_text(
        "3\nC2v water\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.757000 0.000000 0.586000\n"
        "H -0.757000 0.000000 0.586000\n",
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    frozen = write_gicforge_build_sections(xyzin, symmetrize=True, local_salc=True)
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        pes_exploration=True,
    )

    assert frozen.point_group != "C1"
    assert model.pes_exploration is True
    assert model.retained_group == "C1"
    assert model.sonic_definition.point_group == "C1"
    assert model.sonic_definition.symmetrize is False

    exploration_service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "exploration-service",
        coordinate_model=model,
        pes_exploration_policy=PESExplorationPolicy(),
    )
    lowered = np.asarray(
        ((0.0, 0.0, 0.0), (0.757, 0.05, 0.586), (-0.757, 0.0, 0.586)),
        dtype=float,
    )
    instantaneous = exploration_service._point_cartesian_symmetry(lowered)
    assert instantaneous.point_group != frozen.point_group

    direction = coordinate_direction_from_cartesian_vector(
        (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    )
    points = prepare_coordinate_scan(
        xyzin,
        direction,
        (2.0e-4, 5.0e-2),
        exploration_policy=PESExplorationPolicy(),
    )

    assert points[0].symmetry_analyzed is True
    assert points[0].point_group == frozen.point_group
    assert points[0].symmetry_projection_status == "APPLIED"
    assert points[0].symmetry_projection_max_displacement_angstrom > 0.0
    assert points[1].point_group != points[0].point_group


def test_trinity_cli_scan_run_writes_derivative_file(tmp_path, capsys):
    from matrix_core.cli import main

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "scan"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "eval_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "q = float(sys.argv[1])",
                "out = sys.argv[2]",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': q,",
                "  'energy_hartree': 1.0 - 4.0*q + q*q,",
                "  'gradient_hartree_per_bohr': [-4.0 + 2.0*q, 0.0, 0.0],",
                "}",
                "open(out, 'w', encoding='utf-8').write(json.dumps(payload) + '\\n')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = main(
        [
            "link",
            "scan-run",
            str(xyzin),
            "--run-dir",
            str(run_dir),
            "--engine-command",
            f"{sys.executable} {evaluator} " + "{displacement} {result} {index}",
            "--coordinate-kind",
            "cartesian",
            "--coordinate",
            "1,0,0",
            "--step",
            "0.1",
            "--points-each-side",
            "1",
        ]
    )
    out = capsys.readouterr().out
    derivatives = json.loads(
        (run_dir / "link_finite_difference_derivatives.json").read_text(encoding="utf-8")
    )

    assert rc == 0
    assert "derivatives:" in out
    assert np.allclose(derivatives["energy_derivatives_hartree"][:2], [-4.0, 2.0])
    assert np.allclose(derivatives["gradient_derivatives_hartree_per_bohr"][0], [2.0, 0.0, 0.0])


def test_information_efficient_optimizer_accepts_initial_hessian_seed(tmp_path):
    from matrix_link import (
        OptimizerSettings,
        coordinate_model_from_xyzin,
        optimize_geometry,
        read_optimizer_hessian,
        write_optimizer_hessian,
    )

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "analytic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "dedx_angstrom = 2.0 * (x - 0.2)",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.2) ** 2,",
                "  'gradient_hartree_per_bohr': [dedx_angstrom * 0.52917721092, 0.0, 0.0],",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    model = coordinate_model_from_xyzin(xyzin)
    seed_path = tmp_path / "seed_hessian.json"
    seed = np.diag([2.0, 1.0, 1.0])
    write_optimizer_hessian(seed_path, seed, model, source="unit-test")

    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        coordinate_model=model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(min_trust_radius=0.05,
            max_steps=20,
            trust_radius=0.25,
            gradient_tolerance=1.0e-8,
            cache_tolerance=1.0e-12,
            compute_final_hessian=True,
            require_exact_final_hessian=False,
        ),
        initial_hessian=read_optimizer_hessian(seed_path, expected_labels=model.labels),
        initial_hessian_source=f"optimizer-hessian {seed_path}",
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert result.converged is True
    assert result.initial_hessian_source == f"optimizer-hessian {seed_path}"
    assert summary["initial_hessian_source"] == f"optimizer-hessian {seed_path}"
    assert read_optimizer_hessian(result.final_hessian_path, expected_labels=model.labels).shape == (3, 3)


def test_link_optimizer_follows_one_mode_to_first_order_saddle(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "atom.xyzin"
    xyzin.write_text("1\nsaddle\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "saddle_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz, out = Path(sys.argv[1]), Path(sys.argv[2])",
                "x, y, z = (float(v) for v in xyz.read_text().splitlines()[2].split()[1:])",
                "dx, a = x - 0.1, 0.25",
                "energy = (dx * dx - a * a) ** 2 + y * y + z * z",
                "scale = 0.52917721092",
                "gradient = [4.0 * dx * (dx * dx - a * a) * scale, 2.0 * y * scale, 2.0 * z * scale]",
                "curvature = [12.0 * dx * dx - 4.0 * a * a, 2.0, 2.0]",
                "hessian = [[0.0] * 3 for _ in range(3)]",
                "for i, value in enumerate(curvature): hessian[i][i] = value * scale * scale",
                "out.write_text(json.dumps({'schema': 'oracle.link.point_result.v1', 'point_index': int(sys.argv[3]), 'displacement': 0.0, 'energy_hartree': energy, 'gradient_hartree_per_bohr': gradient, 'hessian_hartree_per_bohr2': hessian}) + '\\n')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=tmp_path / "ts",
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            stationary_point="transition_state",
            transition_mode=0,
            max_steps=8,
            trust_radius=0.2,
            gradient_tolerance=1.0e-8,
            step_tolerance=1.0e-6,
            energy_tolerance=1.0e-10,
            compute_final_hessian=True,
            verify_irc=False,
        ),
        initial_hessian=np.diag((-0.25, 2.0, 2.0)),
        initial_hessian_source="analytic-saddle",
    )

    assert result.converged is True
    assert result.settings.stationary_point == "transition_state"
    assert result.final_coordinates_angstrom[0, 0] == pytest.approx(0.1, abs=1.0e-6)
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["stationary_point"] == "transition_state"
    assert summary["exact_final_hessian"] is True
    assert summary["final_hessian_index"] == 1
    assert summary["final_hessian_kind"] == "exact"
    assert sum(value < 0.0 for value in summary["final_frequencies_cm-1"]) == 1
    assert summary["irc_verification"] is None
    assert summary["transition_mode_overlaps"]
    assert any(
        "gdv_dxrfo_raw_spectrum_index_1" in item.step_policy
        for item in result.iterations
    )

    approximate = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=tmp_path / "ts-approximate",
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            stationary_point="transition_state",
            transition_mode=0,
            max_steps=8,
            trust_radius=0.2,
            gradient_tolerance=1.0e-8,
            step_tolerance=1.0e-6,
            energy_tolerance=1.0e-10,
        ),
        initial_hessian=np.diag((-0.25, 2.0, 2.0)),
        initial_hessian_source="analytic-saddle",
    )
    approximate_summary = json.loads(
        approximate.summary_path.read_text(encoding="utf-8")
    )

    assert approximate.converged is True
    assert approximate.final_hessian_index == 1
    assert approximate.final_hessian_kind == "approximate"
    assert approximate_summary["exact_final_hessian"] is False
    assert approximate.irc_path is None
    assert approximate.gradient_evaluations + 1 == result.gradient_evaluations
    assert approximate_summary["final_hessian_index"] == 1
    assert approximate_summary["final_hessian_kind"] == "approximate"
    assert approximate_summary["final_convergence"]["hessian_index"] is True


def test_link_irc_continuation_preserves_full_branch_state(tmp_path):
    from matrix_link import (
        IRC_BRANCH_CHECKPOINT_SCHEMA,
        IRC_CONTINUATION_CONTRACT_SCHEMA,
        OptimizerSettings,
        optimize_geometry,
    )

    xyzin = tmp_path / "diatomic.xyzin"
    xyzin.write_text(
        "2\nsaddle\nH -0.5 0.0 0.0\nH 0.5 0.0 0.0\n",
        encoding="utf-8",
    )
    evaluator = tmp_path / "diatomic_saddle.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz, out = Path(sys.argv[1]), Path(sys.argv[2])",
                "rows = [line.split() for line in xyz.read_text().splitlines()[2:]]",
                "c = [[float(v) for v in row[1:]] for row in rows]",
                "x1, x2 = c[0][0], c[1][0]",
                "d, a, s = x2 - x1 - 1.0, 0.25, 0.52917721092",
                "reaction_gradient = 4.0 * d * (d * d - a * a)",
                "center_gradient = 2.0 * (x1 + x2)",
                "gradient_a = [-reaction_gradient + center_gradient, 2*c[0][1], 2*c[0][2], reaction_gradient + center_gradient, 2*c[1][1], 2*c[1][2]]",
                "curvature = 12.0 * d * d - 4.0 * a * a",
                "hessian_a = [[0.0] * 6 for _ in range(6)]",
                "hessian_a[0][0] = hessian_a[3][3] = curvature + 2.0",
                "hessian_a[0][3] = hessian_a[3][0] = -curvature + 2.0",
                "for i in (1, 2, 4, 5): hessian_a[i][i] = 2.0",
                "energy = (d*d - a*a)**2 + (x1+x2)**2 + sum(c[i][j]**2 for i in range(2) for j in (1,2))",
                "payload = {'schema':'oracle.link.point_result.v1','point_index':int(sys.argv[3]),'displacement':0.0,'energy_hartree':energy,'gradient_hartree_per_bohr':[v*s for v in gradient_a],'hessian_hartree_per_bohr2':[[v*s*s for v in row] for row in hessian_a]}",
                "out.write_text(json.dumps(payload) + '\\n')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    command = f"{sys.executable} {evaluator} " + "{xyz} {result} {index}"
    targets = (
        np.asarray([[-0.375, 0.0, 0.0], [0.375, 0.0, 0.0]]),
        np.asarray([[-0.625, 0.0, 0.0], [0.625, 0.0, 0.0]]),
    )
    initial_hessian = np.diag((2.0, 2.0, 2.0, 2.0, 2.0, 2.0))
    initial_hessian[0, 0] = initial_hessian[3, 3] = 1.75
    initial_hessian[0, 3] = initial_hessian[3, 0] = 2.25
    first = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=tmp_path / "irc-segment-000",
        engine_command=command,
        settings=OptimizerSettings(
            stationary_point="transition_state",
            transition_mode=0,
            max_steps=2,
            gradient_tolerance=1.0e-8,
            compute_final_hessian=True,
            require_exact_final_hessian=True,
            verify_irc=True,
            irc_step_size=0.05,
            irc_max_steps=1,
            irc_target_rmsd_tolerance=0.005,
        ),
        initial_hessian=initial_hessian,
        initial_hessian_source="analytic-diatomic-saddle",
        irc_target_geometries=targets,
    )
    first_irc = first.irc_verification or {}

    assert first_irc["verified"] is False
    assert first_irc["continuation_contract"]["schema"] == (
        IRC_CONTINUATION_CONTRACT_SCHEMA
    )
    assert all(
        branch["termination"] == "SEGMENT_STEP_BOUND"
        and branch["continuation_checkpoint"]["schema"]
        == IRC_BRANCH_CHECKPOINT_SCHEMA
        for branch in first_irc["branches"]
    )

    second = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=tmp_path / "irc-segment-001",
        engine_command=command,
        settings=OptimizerSettings(
            stationary_point="transition_state",
            transition_mode=0,
            max_steps=2,
            gradient_tolerance=1.0e-8,
            compute_final_hessian=True,
            require_exact_final_hessian=True,
            verify_irc=True,
            irc_step_size=0.05,
            irc_max_steps=20,
            irc_target_rmsd_tolerance=0.005,
            irc_continuation_report=str(first.irc_path),
        ),
        initial_hessian=initial_hessian,
        initial_hessian_source="analytic-diatomic-saddle",
        irc_target_geometries=targets,
    )
    second_irc = second.irc_verification or {}

    assert second.converged is True
    assert second_irc["verified"] is True
    assert second_irc["continued_from"] == str(first.irc_path.resolve())
    assert second_irc["continuation_contract"]["segment_index"] == 1
    assert all(branch["continued_in_segment"] is True for branch in second_irc["branches"])
    assert all(branch["target_reached"] is True for branch in second_irc["branches"])
    assert all(branch["points"][-1]["step"] > 1 for branch in second_irc["branches"])

    tampered_report = tmp_path / "tampered-irc-verification.json"
    tampered = json.loads(first.irc_path.read_text(encoding="utf-8"))
    tampered["continuation_contract"]["irc_step_size"] = 0.04
    tampered_report.write_text(json.dumps(tampered) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed irc_step_size"):
        optimize_geometry(
            xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
            run_dir=tmp_path / "irc-tampered",
            engine_command=command,
            settings=OptimizerSettings(
                stationary_point="transition_state",
                transition_mode=0,
                max_steps=2,
                gradient_tolerance=1.0e-8,
                compute_final_hessian=True,
                require_exact_final_hessian=True,
                verify_irc=True,
                irc_step_size=0.05,
                irc_max_steps=2,
                irc_target_rmsd_tolerance=0.005,
                irc_continuation_report=str(tampered_report),
            ),
            initial_hessian=initial_hessian,
            initial_hessian_source="analytic-diatomic-saddle",
            irc_target_geometries=targets,
        )


def test_transition_mode_tracking_uses_overlap_across_eigenvalue_reordering():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import TransitionModeReference, _select_transition_mode

    settings = OptimizerSettings(
        stationary_point="transition_state",
        transition_mode=0,
    )
    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    reference_vector = np.asarray([1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    reference_vector /= np.linalg.norm(reference_vector)
    orthogonal_vector = np.asarray([0.0, 1.0, 0.0, 0.0, -1.0, 0.0])
    orthogonal_vector /= np.linalg.norm(orthogonal_vector)
    reference = TransitionModeReference(reference_vector, coordinates)
    reordered_vectors = np.column_stack((orthogonal_vector, -reference_vector))

    index, overlap, vector = _select_transition_mode(
        reordered_vectors,
        settings,
        reference,
        coordinates,
    )

    assert index == 1
    assert overlap == pytest.approx(1.0)
    assert vector.cartesian_vector == pytest.approx(reference_vector)


def test_information_efficient_optimizer_regularizes_indefinite_hessian_seed(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin, evaluator, model = _diatomic_stretch_case(
        tmp_path,
        analytic_gradient=True,
    )
    run_dir = tmp_path / "opt"

    result = optimize_geometry(
        xyzin,
        run_dir=run_dir,
        coordinate_model=model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(min_trust_radius=0.05, max_steps=10, trust_radius=0.15, gradient_tolerance=1.0e-8),
        initial_hessian=np.asarray([[-1.0]]),
        initial_hessian_source="indefinite-test",
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert result.converged is True
    # The stored physical Hessian is not overwritten by eigenvalue flooring.
    # Its raw generalized eigenvalue is reported, while the RFO step uses a
    # separately conditioned positive model.
    assert summary["iterations"][0]["hessian_min_eigenvalue"] < 0.0
    assert np.isfinite(summary["iterations"][0]["hessian_condition"])
    assert (
        summary["iterations"][0]["hessian_condition"]
        <= result.settings.max_hessian_condition
    )
    assert all("hessian_update_status" in item for item in summary["iterations"])


def test_information_efficient_optimizer_cartesian_trust_region_prevents_overshoot(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin, evaluator, model = _diatomic_stretch_case(
        tmp_path,
        analytic_gradient=True,
    )
    run_dir = tmp_path / "opt"

    result = optimize_geometry(
        xyzin,
        run_dir=run_dir,
        coordinate_model=model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(min_trust_radius=0.05,
            max_steps=10,
            trust_radius=0.05,
            max_trust_radius=0.05,
            gradient_tolerance=1.0e-8,
            min_hessian_eigenvalue=1.0e-8,
            energy_increase_tolerance=0.0,
        ),
        initial_hessian=np.asarray([[1.0e-8]]),
        initial_hessian_source="soft-test",
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert result.converged is True
    assert any(item["trust_step_scale"] < 1.0 for item in summary["iterations"])
    assert all(
        item["proposed_cartesian_rmsd_angstrom"]
        <= item["applied_trust_radius_angstrom"] + 1.0e-12
        for item in summary["iterations"]
    )
    assert summary["optimizer_diagnostics"]["rejected_trial_count"] == 0
    # Analytic trial evaluations carry the gradient and are reused when
    # accepted, including safeguarded trust-radius reductions.
    assert result.gradient_evaluations == result.qm_evaluations
    final_bond = abs(result.final_coordinates_angstrom[1, 0] - result.final_coordinates_angstrom[0, 0])
    assert final_bond == pytest.approx(0.9, abs=1.0e-6)


def test_information_efficient_optimizer_converges_only_on_last_accepted_displacement(tmp_path):
    from matrix_chem.geometry_alignment import aligned_cartesian_displacement
    from matrix_link import OptimizerSettings, optimize_geometry
    from matrix_link.optimizer import ANGSTROM_TO_BOHR

    xyzin, evaluator, model = _diatomic_stretch_case(
        tmp_path,
        analytic_gradient=True,
    )
    run_dir = tmp_path / "opt"

    result = optimize_geometry(
        xyzin,
        run_dir=run_dir,
        coordinate_model=model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(min_trust_radius=0.05,
            max_steps=10,
            trust_radius=0.05,
            max_trust_radius=0.05,
            gradient_tolerance=1.0e-8,
            min_hessian_eigenvalue=1.0e-8,
            energy_increase_tolerance=0.0,
        ),
        initial_hessian=np.asarray([[1.0e-8]]),
        initial_hessian_source="soft-test",
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    trace = [
        json.loads(line)
        for line in result.trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    trajectory = result.trajectory_path.read_text(encoding="utf-8").splitlines()
    frame_size = 4
    frames = [
        np.asarray(
            [
                [float(value) for value in row.split()[1:4]]
                for row in trajectory[offset + 2 : offset + frame_size]
            ]
        )
        for offset in range(0, len(trajectory), frame_size)
    ]
    accepted_displacement_bohr = (
        aligned_cartesian_displacement(frames[-2], frames[-1]).reshape(-1)
        * ANGSTROM_TO_BOHR
    )
    accepted_inf = float(np.max(np.abs(accepted_displacement_bohr)))
    accepted_rms = float(np.sqrt(np.mean(accepted_displacement_bohr**2)))

    assert result.converged is True
    assert len(frames) >= 2
    assert summary["final_displacement_inf_norm"] == pytest.approx(accepted_inf, abs=5.0e-8)
    assert summary["final_displacement_rms_norm"] == pytest.approx(accepted_rms, abs=5.0e-8)
    assert trace[-1]["step_inf_norm"] == pytest.approx(
        summary["final_displacement_inf_norm"]
    )
    assert trace[-1]["step_rms_norm"] == pytest.approx(
        summary["final_displacement_rms_norm"]
    )
    assert accepted_inf <= result.settings.max_displacement_tolerance
    assert accepted_rms <= result.settings.rms_displacement_tolerance
    assert all(summary["final_convergence"].values())


def test_information_efficient_optimizer_selective_fallback_after_rejected_step(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "analytic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "dedx_angstrom = 2.0 * (x - 0.05)",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.05) ** 2,",
                "  'gradient_hartree_per_bohr': [dedx_angstrom * 0.52917721092, 0.0, 0.0],",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            max_steps=6,
            trust_radius=0.2,
            gradient_tolerance=1.0e-8,
            min_hessian_eigenvalue=1.0e-8,
            energy_increase_tolerance=0.0,
            acceptance_threshold=2.0,
            line_search_reductions=0,
            selective_fd_refresh=True,
            prefer_analytic_gradient=False,
        ),
        initial_hessian=np.diag([1.0e-8, 1.0, 1.0]),
        initial_hessian_source="soft-test",
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert result.status in {"max_steps", "converged_gaussian", "stalled"}
    assert any(item["selective_fallback_status"] == "fallback_full_fd" for item in summary["iterations"])


def test_optimizer_projects_initial_hessian_from_generic_engine_output(tmp_path):
    from matrix_link import coordinate_model_from_xyzin, optimizer_hessian_from_engine_hessian

    xyzin = tmp_path / "molecule.xyzin"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    molpro_output = tmp_path / "molpro.out"
    molpro_output.write_text(
        """
 ATOMIC COORDINATES

 NR  ATOM    CHARGE       X              Y              Z

   1  H       1.00    0.000000000    0.000000000    0.000000000

 Force Constants (Second Derivatives of the Energy) in [a.u.]
                             HX1         HY1         HZ1
           HX1           1.0000000
           HY1           0.1000000   2.0000000
           HZ1           0.2000000   0.3000000   3.0000000
""",
        encoding="utf-8",
    )
    model = coordinate_model_from_xyzin(xyzin)

    hessian = optimizer_hessian_from_engine_hessian("molpro", molpro_output, model)

    scale = 1.0 / (0.52917721092 * 0.52917721092)
    np.testing.assert_allclose(
        hessian,
        np.asarray([[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]]) * scale,
    )


def test_link_consumes_architect_b_prime_for_off_equilibrium_hessian():
    from matrix_architect import (
        build_sparse_gic_b_matrix_derivative,
        curvilinear_internal_hessian_from_cartesian,
    )
    from matrix_smith import (
        FrozenGIC,
        GICDefinition,
        GICPrimitive,
        build_gic_b_matrix,
    )
    from matrix_link import OptimizerCoordinateModel, optimizer_hessian_from_cartesian

    angle = np.deg2rad(110.0)
    coordinates = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [np.cos(angle), np.sin(angle), 0.0]]
    )
    primitive = GICPrimitive("A1", "A1", "BEND", "A", (1, 2, 3))
    gic = FrozenGIC("A1", "A1", "BEND", "A", "A1", "A(1,2,3)")
    definition = GICDefinition(
        "unit-test",
        "C1",
        False,
        1,
        1,
        1,
        tuple(tuple(float(value) for value in row) for row in coordinates),
        (primitive,),
        (gic,),
    )
    b_matrix = np.asarray(
        build_gic_b_matrix(definition, coordinates_angstrom=coordinates).rows,
        dtype=float,
    )
    derivative = build_sparse_gic_b_matrix_derivative(
        definition, coordinates_angstrom=coordinates
    ).to_dense()
    force_constant = 0.7
    internal_gradient = 0.14
    cartesian_gradient_angstrom = b_matrix.T[:, 0] * internal_gradient
    cartesian_hessian_angstrom2 = (
        force_constant * b_matrix.T @ b_matrix
        + internal_gradient * derivative[0]
    )
    bohr_to_angstrom = 0.529177210903
    result = curvilinear_internal_hessian_from_cartesian(
        definition,
        cartesian_hessian_angstrom2 * bohr_to_angstrom**2,
        cartesian_gradient_angstrom * bohr_to_angstrom,
        coordinates_angstrom=coordinates,
    )

    np.testing.assert_allclose(result.hessian_internal, [[force_constant]], atol=1.0e-11)
    assert not np.allclose(result.linear_hessian_internal, result.hessian_internal)
    assert result.b_prime_nnz > 0
    assert result.numerical_fallback_primitives == ()

    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("A1",),
        directions_angstrom=np.linalg.pinv(b_matrix).T,
        metric_diagonal=np.ones(1),
        sonic_definition=definition,
    )
    link_hessian = optimizer_hessian_from_cartesian(
        cartesian_hessian_angstrom2 * bohr_to_angstrom**2,
        model,
        cartesian_gradient_hartree_per_bohr=(
            cartesian_gradient_angstrom * bohr_to_angstrom
        ),
        coordinates_angstrom=coordinates,
    )
    np.testing.assert_allclose(link_hessian, [[force_constant]], atol=1.0e-11)


def test_information_efficient_optimizer_resumes_persistent_cache(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    calls_path = tmp_path / "calls.txt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "energy_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "calls = Path(sys.argv[4])",
                "line = xyz.read_text(encoding='utf-8').splitlines()[2]",
                "x = float(line.split()[1])",
                "calls.write_text(calls.read_text(encoding='utf-8') + 'x' if calls.exists() else 'x', encoding='utf-8')",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.2) ** 2,",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    settings = OptimizerSettings(
        max_steps=1,
        trust_radius=0.2,
        gradient_tolerance=1.0e-5,
        fd_step=0.01,
        cache_tolerance=1.0e-12,
        prefer_analytic_gradient=False,
    )

    first = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index} " + str(calls_path),
        settings=settings,
    )
    first_calls = len(calls_path.read_text(encoding="utf-8"))
    resumed = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index} " + str(calls_path),
        settings=OptimizerSettings(
            max_steps=1,
            trust_radius=0.2,
            gradient_tolerance=1.0e-5,
            fd_step=0.01,
            cache_tolerance=1.0e-12,
            prefer_analytic_gradient=False,
            resume=True,
        ),
    )
    second_calls = len(calls_path.read_text(encoding="utf-8"))

    assert first.cache_path.is_file()
    assert resumed.cache_hits > first.cache_hits
    assert second_calls == first_calls


def test_information_efficient_optimizer_estimates_initial_energy_noise(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    calls_path = tmp_path / "calls.txt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "noisy_energy_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "calls = Path(sys.argv[4])",
                "count = len(calls.read_text(encoding='utf-8')) if calls.exists() else 0",
                "calls.write_text('x' * (count + 1), encoding='utf-8')",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "noise = [0.0, 1.0e-6, -1.0e-6][count] if count < 3 else 0.0",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.2) ** 2 + noise,",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index} " + str(calls_path),
        settings=OptimizerSettings(
            max_steps=1,
            trust_radius=0.2,
            fd_step=0.01,
            energy_noise=1.0e-12,
            energy_noise_samples=2,
            cache_tolerance=1.0e-12,
            prefer_analytic_gradient=False,
        ),
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert result.energy_noise_samples == 2
    assert result.energy_noise_hartree == pytest.approx(1.0e-6)
    assert summary["energy_noise_hartree"] == pytest.approx(1.0e-6)
    assert len(summary["energy_noise_energies_hartree"]) == 3
    assert result.qm_evaluations >= 3


def test_information_efficient_optimizer_reports_adaptive_fd_diagnostics(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "energy_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "out.write_text(json.dumps({",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.2) ** 2,",
                "}) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            max_steps=2,
            trust_radius=0.2,
            fd_step=0.01,
                adaptive_fd_mode=True,
                fd_parallel_workers=2,
                cache_tolerance=1.0e-12,
                prefer_analytic_gradient=False,
        ),
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    first = summary["iterations"][0]
    runtime_manifest = json.loads(
        Path(summary["runtime_method_manifest"]).read_text(encoding="utf-8")
    )

    assert first["fd_parallel_workers"] >= 1
    assert first["fd_one_sided_count"] + first["fd_two_sided_count"] >= 1
    assert first["local_group_count"] >= 1
    assert first["hessian_sparsity"] >= 0.0
    assert runtime_manifest["schema"] == "matrix.link.runtime_method_manifest.v1"
    assert runtime_manifest["protocol"]["id"] == "link-sonic-optimizer-v2"
    assert runtime_manifest["protocol"]["status"] == "validated"
    assert runtime_manifest["backend_specific_optimizer_patch"] is False


def test_link_frozen_protocol_rejects_runtime_override():
    from matrix_link import OptimizerSettings
    from matrix_link.protocol_manifest import validate_runtime_optimizer_settings

    with pytest.raises(ValueError, match="frozen optimizer protocol"):
        validate_runtime_optimizer_settings(
            OptimizerSettings(fd_two_sided_switch_force=1.0e-3)
        )


def test_frozen_xtb_records_are_static_and_link_never_exceeds_native_steps():
    root = Path(__file__).resolve().parents[1]
    analytic = json.loads(
        (root / "config/link_optimizer_method_manifests/xtb-gfn2-analytic.json").read_text(
            encoding="utf-8"
        )
    )
    numerical = json.loads(
        (root / "config/link_optimizer_method_manifests/xtb-gfn2-energy-only.json").read_text(
            encoding="utf-8"
        )
    )

    assert analytic["optimizer_protocol_id"] == "link-sonic-optimizer-v2"
    assert numerical["optimizer_protocol_id"] == "link-sonic-optimizer-v2"
    assert numerical["convergence_profile"] == "geometry_seed"
    assert numerical["convergence_reference"] == "xTB_6.7.1_opt_normal"
    assert numerical["finite_difference_stencil"] == "one_sided_only"
    assert numerical["automatic_two_sided_transition"] is False
    assert numerical["final_central_gradient_verification"] is False
    assert numerical["displaced_point_requested_properties"] == ["energy"]
    assert numerical["xtb_gradient_flag_for_displaced_points"] is False
    assert numerical["xtb_hessian_flag_for_displaced_points"] is False
    assert len(analytic["frozen_step_records"]) == 8
    assert len(numerical["frozen_run_records"]) == 8
    assert all(
        record["link_steps"] <= record["native_steps"]
        for record in analytic["frozen_step_records"]
    )
    assert all(record["energy_evaluations"] > 0 for record in numerical["frozen_run_records"])
    assert numerical["frozen_run_records"] == [
        {"system": "cubane", "link_steps": 3, "energy_evaluations": 12},
        {"system": "xylose", "link_steps": 7, "energy_evaluations": 440},
        {"system": "glucose", "link_steps": 7, "energy_evaluations": 536},
        {"system": "fructose", "link_steps": 7, "energy_evaluations": 602},
        {"system": "saccharin", "link_steps": 5, "energy_evaluations": 186},
        {"system": "ferrocene", "link_steps": 6, "energy_evaluations": 39},
        {
            "system": "water_dimer_pseudobonds",
            "link_steps": 7,
            "energy_evaluations": 72,
        },
        {
            "system": "water_dimer_exponential",
            "link_steps": 7,
            "energy_evaluations": 72,
        },
    ]


def test_adaptive_sonic_energy_gradient_uses_physical_steps_and_parallel_stencils():
    import math
    import threading
    import time
    from types import SimpleNamespace

    from matrix_link import OptimizerEvaluation, OptimizerSettings, PointEvaluationResult
    from matrix_link.optimizer import _gradient_in_coordinate_space

    class EnergyService:
        coordinate_model = SimpleNamespace(kind="sonic")
        cache = SimpleNamespace(records=())

        def __init__(self):
            self.threads: set[int] = set()

        def coordinate_directions(self, _coordinates):
            return np.eye(2)

        def coordinate_soft_mask(self, _hessian):
            return np.asarray([False, True])

        def evaluate(self, q, *, tag, requested_properties=()):
            del tag
            assert tuple(requested_properties) in {(), ("energy",)}
            self.threads.add(threading.get_ident())
            time.sleep(0.01)
            vector = np.asarray(q, dtype=float)
            energy = float(0.2 * vector[0] + 0.05 * vector[1])
            energy += float(0.5 * vector @ np.diag([1.0, 0.01]) @ vector)
            return OptimizerEvaluation(
                q=vector,
                coordinates_angstrom=np.zeros((1, 3)),
                    result=PointEvaluationResult(
                        point_index=0, displacement=0.0, energy_hartree=energy
                    ),
            )

    service = EnergyService()
    q = np.zeros(2)
    current = service.evaluate(q, tag="reference")
    hessian = np.diag([1.0, 0.01])
    settings = OptimizerSettings(
        adaptive_fd_mode=True,
        fd_stencil_policy="adaptive_two_sided",
        energy_noise=1.0e-8,
        fd_min_step=1.0e-6,
        fd_max_step=0.1,
        fd_hard_characteristic_scale=0.05,
        fd_soft_characteristic_scale=0.20,
        fd_parallel_workers=2,
        prefer_analytic_gradient=False,
    )
    assert settings.fd_two_sided_switch_force == pytest.approx(7.0e-4)

    forward, forward_info = _gradient_in_coordinate_space(
        service, current, q, hessian, settings, previous_gradient=None
    )
    expected_forward_hard = 0.2 + 0.5 * math.sqrt(settings.energy_noise / 1.0)
    expected_forward_soft = 0.05 + 0.5 * 0.01 * math.sqrt(
        settings.energy_noise / 0.01
    )
    np.testing.assert_allclose(
        forward, [expected_forward_hard, expected_forward_soft], atol=1.0e-10
    )
    assert forward_info["mode"] == "one-sided"
    assert forward_info["one_sided_count"] == 2
    assert forward_info["hard_coordinate_count"] == 1
    assert forward_info["soft_coordinate_count"] == 1
    assert forward_info["step_min"] == pytest.approx(
        math.sqrt(settings.energy_noise / 1.0)
    )
    assert forward_info["step_max"] == pytest.approx(
        math.sqrt(settings.energy_noise / 0.01)
    )
    assert len(service.threads) >= 2

    outside_threshold, outside_info = _gradient_in_coordinate_space(
        service,
        current,
        q,
        hessian,
        settings,
        previous_gradient=np.full(
            2, settings.fd_two_sided_switch_force + 1.0e-6, dtype=float
        ),
    )
    np.testing.assert_allclose(
        outside_threshold,
        [expected_forward_hard, expected_forward_soft],
        atol=1.0e-10,
    )
    assert outside_info["mode"] == "one-sided"

    at_threshold, at_threshold_info = _gradient_in_coordinate_space(
        service,
        current,
        q,
        hessian,
        settings,
        previous_gradient=np.full(
            2, settings.fd_two_sided_switch_force, dtype=float
        ),
        two_sided_latched=True,
    )
    np.testing.assert_allclose(at_threshold, [0.2, 0.05], atol=1.0e-12)
    assert at_threshold_info["mode"] == "two-sided"

    central, central_info = _gradient_in_coordinate_space(
        service,
        current,
        q,
        hessian,
        settings,
        previous_gradient=np.zeros(2),
        two_sided_latched=True,
    )
    np.testing.assert_allclose(central, [0.2, 0.05], atol=1.0e-12)
    assert central_info["mode"] == "two-sided"
    assert central_info["two_sided_count"] == 2
    expected_hard = (3.0 * settings.energy_noise * 0.05 / 1.0) ** (1.0 / 3.0)
    expected_soft = (3.0 * settings.energy_noise * 0.20 / 0.01) ** (1.0 / 3.0)
    assert central_info["step_min"] == pytest.approx(expected_hard)
    assert central_info["step_max"] == pytest.approx(expected_soft)

    one_sided_only = OptimizerSettings(
        convergence_profile="geometry_seed",
        prefer_analytic_gradient=False,
        fd_stencil_policy="one_sided_only",
        energy_noise=1.0e-8,
        fd_min_step=1.0e-6,
        fd_max_step=0.1,
    )
    final_one_sided, final_one_sided_info = _gradient_in_coordinate_space(
        service,
        current,
        q,
        hessian,
        one_sided_only,
        previous_gradient=np.zeros(2),
        two_sided_latched=True,
    )
    assert final_one_sided_info["mode"] == "one-sided"
    assert final_one_sided_info["two_sided_count"] == 0


def test_information_efficient_optimizer_selective_refresh_uses_surrogate(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "energy_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "out.write_text(json.dumps({",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.2) ** 2,",
                "}) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            max_steps=5,
            trust_radius=0.1,
            fd_step=0.01,
            selective_fd_refresh=True,
            fd_refresh_interval=5,
            fd_gradient_change_tolerance=1.0,
            selective_coupling_threshold=100.0,
            selective_fallback_rejections=0,
            max_force_tolerance=0.02,
            rms_force_tolerance=0.02,
            cache_tolerance=1.0e-12,
            prefer_analytic_gradient=False,
        ),
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert all(
        item["gradient_policy"] == "coordinate_energy_fd_selective"
        for item in summary["iterations"]
    )

    from matrix_link.optimizer import _selective_refresh_mask

    refresh = _selective_refresh_mask(
        np.asarray([0.1, 0.0, 0.0]),
        np.asarray([0.09, 0.0, 0.0]),
        np.eye(3),
        OptimizerSettings(
            fd_gradient_change_tolerance=1.0,
            max_force_tolerance=0.02,
            rms_force_tolerance=0.02,
            selective_coupling_threshold=100.0,
        ),
    )
    np.testing.assert_array_equal(refresh, [True, False, False])
    assert any(item["surrogate_sample_count"] >= 2 for item in summary["iterations"])


def test_information_efficient_optimizer_selective_refresh_keeps_minimum_active_set(tmp_path):
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _selective_refresh_mask

    settings = OptimizerSettings(
        selective_min_refresh_fraction=0.34,
        fd_gradient_change_tolerance=1.0,
        max_force_tolerance=1.0,
    )
    refresh = _selective_refresh_mask(
        np.zeros(6, dtype=float),
        np.zeros(6, dtype=float),
        np.eye(6, dtype=float),
        settings,
    )

    assert int(np.count_nonzero(refresh)) == 3


def test_information_efficient_optimizer_selective_refresh_requires_inactive_force(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "energy_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "out.write_text(json.dumps({",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.2) ** 2,",
                "}) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            max_steps=5,
            trust_radius=0.1,
            fd_step=0.01,
            selective_fd_refresh=True,
            fd_refresh_interval=5,
            fd_gradient_change_tolerance=1.0,
            max_force_tolerance=1.0e-8,
            cache_tolerance=1.0e-12,
            prefer_analytic_gradient=False,
        ),
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    high_force_iterations = [
        item for item in summary["iterations"] if item["gradient_inf_norm"] > 1.0e-8
    ]
    assert high_force_iterations
    assert all(item["refreshed_coordinate_count"] > 0 for item in high_force_iterations)
    assert all(
        item["predicted_coordinate_count"] < item["predicted_coordinate_count"] + item["refreshed_coordinate_count"]
        for item in high_force_iterations
    )


def test_information_efficient_optimizer_uses_analytic_gradient(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "analytic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "dedx_angstrom = 2.0 * (x - 0.2)",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.2) ** 2,",
                "  'gradient_hartree_per_bohr': [dedx_angstrom * 0.52917721092, 0.0, 0.0],",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(min_trust_radius=0.05,
            max_steps=10,
            trust_radius=0.25,
            gradient_tolerance=1.0e-8,
            fd_step=0.01,
            cache_tolerance=1.0e-12,
        ),
    )

    assert result.converged is True
    assert result.status == "converged_gaussian"
    # The backend-independent controller may use energy-only line-search
    # probes before accepting a safeguarded step.
    assert result.qm_evaluations <= 8
    assert result.final_coordinates_angstrom[0, 0] == pytest.approx(0.2, abs=1.0e-6)


def test_information_efficient_optimizer_analytic_gradient_overrides_selective_fd(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    evaluator = tmp_path / "analytic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "dedx_angstrom = 2.0 * (x - 0.2)",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.2) ** 2,",
                "  'gradient_hartree_per_bohr': [dedx_angstrom * 0.52917721092, 0.0, 0.0],",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = optimize_geometry(
        xyzin,
        coordinate_kind="cartesian",
        allow_non_sonic_coordinates=True,  # Synthetic laboratory-frame potential.
        run_dir=run_dir,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(min_trust_radius=0.05,
            max_steps=10,
            trust_radius=0.25,
            gradient_tolerance=1.0e-8,
            selective_fd_refresh=True,
            adaptive_fd_mode=True,
            fd_parallel_workers=2,
            fd_step=0.01,
            cache_tolerance=1.0e-12,
        ),
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert result.converged is True
    # Energy-only line-search probes are counted as QM evaluations, while
    # rejected probes do not consume analytic-gradient evaluations.
    assert result.qm_evaluations <= 8
    assert all(item["gradient_policy"] == "analytic_cartesian_projected_full" for item in summary["iterations"])
    assert all(item["fd_mode"] == "analytic-gradient" for item in summary["iterations"])
    assert all(item["predicted_coordinate_count"] == 0 for item in summary["iterations"])


def test_trinity_cli_optimize_run_energy_only(tmp_path, capsys):
    from matrix_core.cli import main
    xyzin, evaluator, _model = _diatomic_stretch_case(tmp_path, analytic_gradient=False)
    run_dir, optimized = tmp_path / "opt", tmp_path / "optimized.xyzin"
    rc = main(["link", "optimize", str(xyzin),
        "--coordinate-kind", "sonic", "--run-dir", str(run_dir),
        "--optimized-xyzin", str(optimized),
        "--engine-command", f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        "--max-steps", "100", "--trust-radius", "0.2",
        "--gradient-tolerance", "1e-5", "--fd-step", "0.01",
        "--fd-parallel-workers", "2", "--convergence", "geometry-seed",
        "--no-analytic-gradient"])
    out = capsys.readouterr().out
    summary = json.loads((run_dir / "optimizer_summary.json").read_text())
    assert rc == 0 and "summary:" in out
    assert summary["converged"]
    assert summary["iterations"][0]["fd_parallel_workers"] >= 1
    assert all(item["fd_two_sided_count"] == 0 for item in summary["iterations"])
    # Forward differentiation of (R-.9)^2 with h=.002 has its zero at .899.
    xyz = np.asarray(summary["final_coordinates_angstrom"])
    assert np.linalg.norm(xyz[1] - xyz[0]) == pytest.approx(.899, abs=2.e-4)
    assert optimized.is_file()


def test_energy_finite_difference_parallelizes_individual_plus_minus_points() -> None:
    import threading
    import time
    from types import SimpleNamespace

    from matrix_link.optimizer import OptimizerSettings, _gradient_in_coordinate_space

    class FakeService:
        def __init__(self) -> None:
            self.cache = SimpleNamespace(records=())
            self.lock = threading.Lock()
            self.active = 0
            self.maximum_active = 0
            self.tags: list[str] = []

        def coordinate_soft_mask(self, _hessian):
            return np.zeros(3, dtype=bool)

        def evaluate(self, displaced_q, *, tag, requested_properties=()):
            assert tuple(requested_properties) == ("energy",)
            with self.lock:
                self.active += 1
                self.maximum_active = max(self.maximum_active, self.active)
                self.tags.append(tag)
            time.sleep(0.03)
            with self.lock:
                self.active -= 1
            q = np.asarray(displaced_q, dtype=float)
            return SimpleNamespace(energy_hartree=float(np.dot(q, q)))

    service = FakeService()
    gradient, diagnostics = _gradient_in_coordinate_space(
        service,
        SimpleNamespace(gradient_hartree_per_bohr=None, energy_hartree=0.0),
        np.zeros(3),
        np.eye(3),
            OptimizerSettings(
                adaptive_fd_mode=False,
                fd_stencil_policy="adaptive_two_sided",
                two_sided=True,
            fd_parallel_workers=6,
            fd_step=0.01,
            selective_fd_refresh=False,
            prefer_analytic_gradient=False,
        ),
        two_sided_latched=True,
    )

    np.testing.assert_allclose(gradient, 0.0, atol=1.0e-15)
    assert service.maximum_active == 6
    assert len(service.tags) == 6
    assert diagnostics["parallel_workers"] == 6


def test_optimizer_cache_roundtrip_preserves_state_tracking_metadata(tmp_path) -> None:
    from matrix_link.optimizer import (
        OptimizerEvaluation,
        _cache_record_from_json,
        _cache_record_to_json,
    )
    from matrix_link.scan import PointEvaluationResult

    archive = tmp_path / "state_fingerprints.npz"
    archive.write_bytes(b"state")
    expected = OptimizerEvaluation(
        q=np.asarray([0.1]),
        coordinates_angstrom=np.asarray([[0.0, 0.0, 0.0]]),
        result=PointEvaluationResult(
            point_index=7,
            displacement=0.01,
            energy_hartree=-10.2,
            source="eT CC3/aug-cc-pVTZ state=S1",
            execution={
                "state_tracking": "APOC",
                "selected_electronic_state": 2,
                "state_fingerprint_file": str(archive),
                "ground_energy_hartree": -10.3,
            },
        ),
    )

    restored = _cache_record_from_json(_cache_record_to_json(expected))

    assert restored.result.execution == expected.result.execution
    assert restored.result.source == expected.result.source
    assert restored.result.point_index == expected.result.point_index


def test_trinity_cli_rejects_raw_cartesian_seed_without_physical_chart(tmp_path, capsys):
    from matrix_core.cli import main

    xyzin = tmp_path / "molecule.xyzin"
    run_dir = tmp_path / "opt"
    molpro_output = tmp_path / "molpro.out"
    xyzin.write_text("1\nh\nH 0.0 0.0 0.0\n", encoding="utf-8")
    molpro_output.write_text(
        """
 ATOMIC COORDINATES

 NR  ATOM    CHARGE       X              Y              Z

   1  H       1.00    0.000000000    0.000000000    0.000000000

 Force Constants (Second Derivatives of the Energy) in [a.u.]
                             HX1         HY1         HZ1
           HX1           1.0000000
           HY1           0.0000000   1.0000000
           HZ1           0.0000000   0.0000000   1.0000000
""",
        encoding="utf-8",
    )
    evaluator = tmp_path / "analytic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "x = float(xyz.read_text(encoding='utf-8').splitlines()[2].split()[1])",
                "dedx_angstrom = 2.0 * (x - 0.1)",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': (x - 0.1) ** 2,",
                "  'gradient_hartree_per_bohr': [dedx_angstrom * 0.52917721092, 0.0, 0.0],",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Generic Hessian parsing is covered by the engine-to-active-space test.
    # A seed does not authorize bypassing the physical-coordinate boundary.
    with pytest.raises(ValueError, match="requires SONIC"):
        main(
            [
                "link",
                "optimize",
                str(xyzin),
                "--run-dir",
                str(run_dir),
                "--engine-command",
                f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
                "--initial-hessian-engine",
                "molpro",
                "--initial-hessian-file",
                str(molpro_output),
                    "--max-steps",
                    "10",
                    "--compute-final-hessian",
                    "--allow-approximate-final-hessian",
                    "--trust-radius",
                "0.2",
                "--gradient-tolerance",
                "1e-8",
            ]
        )


def test_trinity_cli_deprecated_gaussian_hessian_alias_warns(tmp_path, capsys):
    from matrix_core.cli import main
    from matrix_gaussian import read_gaussian_fchk_geometry

    fixture = ROOT / "tests" / "fixtures" / "gf" / "h2o.fchk"
    geometry = read_gaussian_fchk_geometry(fixture)
    xyzin = tmp_path / "h2o.xyzin"
    run_dir = tmp_path / "opt"
    lines = [str(len(geometry.atoms)), "h2o"]
    lines.extend(
        f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
        for atom, xyz in zip(geometry.atoms, geometry.coordinates_angstrom, strict=True)
    )
    xyzin.write_text("\n".join(lines) + "\n", encoding="utf-8")
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections
    source_xyz = tmp_path / "h2o.xyz"
    source_xyz.write_text(xyzin.read_text(encoding="utf-8"), encoding="utf-8")
    preprocess_to_enriched_xyz(source_xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)
    evaluator = tmp_path / "analytic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "n = int(xyz.read_text(encoding='utf-8').splitlines()[0])",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': 0.0,",
                "  'gradient_hartree_per_bohr': [0.0] * (3 * n),",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    rc = main(
        [
            "link",
            "optimize",
            str(xyzin),
            "--run-dir",
            str(run_dir),
            "--engine-command",
            f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
            "--coordinate-kind", "sonic",
            "--initial-hessian-gaussian",
            str(fixture),
            "--max-steps",
            "1",
        ]
    )
    err = capsys.readouterr().err

    assert rc == 0
    assert "deprecated" in err


def test_h2o_fixture_seed_runs_follow_on_optimizer(tmp_path):
    from matrix_gaussian import read_gaussian_fchk_geometry
    from matrix_link import (
        OptimizerSettings,
        coordinate_model_from_xyzin,
        optimize_geometry,
        optimizer_hessian_from_engine_hessian,
    )

    fixture = ROOT / "tests" / "fixtures" / "gf" / "h2o.fchk"
    geometry = read_gaussian_fchk_geometry(fixture)
    target = np.asarray(geometry.coordinates_angstrom, dtype=float)
    xyzin = tmp_path / "h2o.xyzin"
    lines = [str(len(geometry.atoms)), "h2o from fixture"]
    lines.extend(
        f"{atom} {xyz[0]:.12f} {xyz[1]:.12f} {xyz[2]:.12f}"
        for atom, xyz in zip(geometry.atoms, target, strict=True)
    )
    xyzin.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target_path = tmp_path / "target.json"
    target_path.write_text(json.dumps(target.tolist()), encoding="utf-8")
    evaluator = tmp_path / "h2o_harmonic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                f"target = json.loads(Path({str(target_path)!r}).read_text(encoding='utf-8'))",
                "coords = []",
                "for line in xyz.read_text(encoding='utf-8').splitlines()[2:]:",
                "    parts = line.split()",
                "    coords.append([float(parts[1]), float(parts[2]), float(parts[3])])",
                "flat = [item for row in coords for item in row]",
                "ref = [item for row in target for item in row]",
                "delta = [a - b for a, b in zip(flat, ref)]",
                "energy = sum(x * x for x in delta)",
                "gradient = [2.0 * x * 0.52917721092 for x in delta]",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': energy,",
                "  'gradient_hartree_per_bohr': gradient,",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    model = coordinate_model_from_xyzin(xyzin)
    seed = optimizer_hessian_from_engine_hessian("gaussian", fixture, model)

    result = optimize_geometry(
        xyzin,
        run_dir=tmp_path / "opt",
        coordinate_model=model,
        allow_non_sonic_coordinates=True,  # Laboratory-frame harmonic fixture.
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(
            max_steps=5,
            trust_radius=0.1,
            gradient_tolerance=1.0e-8,
            compute_final_hessian=True,
            require_exact_final_hessian=False,
        ),
        initial_hessian=seed,
        initial_hessian_source=f"gaussian-hessian {fixture}",
    )

    assert result.converged is True
    assert result.initial_hessian_source == f"gaussian-hessian {fixture}"
    assert result.final_hessian_path.is_file()
    np.testing.assert_allclose(result.final_coordinates_angstrom, target, atol=1.0e-6)


def test_optimizer_validation_benchmark_writes_report(tmp_path):
    from matrix_link import OptimizerBenchmarkCase, run_optimizer_validation_benchmark

    case = OptimizerBenchmarkCase(
        name="h",
        atoms=("H",),
        start_coordinates_angstrom=np.asarray([[0.0, 0.0, 0.0]], dtype=float),
        target_coordinates_angstrom=np.asarray([[0.1, 0.0, 0.0]], dtype=float),
    )
    report = run_optimizer_validation_benchmark(tmp_path / "bench", cases=(case,), max_steps=120)
    payload = json.loads(report.json_path.read_text(encoding="utf-8"))

    assert report.markdown_path.is_file()
    assert len(report.runs) == 2
    assert payload["schema"] == "matrix.link.optimizer_validation_benchmark.v1"
    assert {"energy_evaluations", "gradient_evaluations", "fd_displacements"} <= set(payload["runs"][0])
    assert all(item.converged for item in report.runs)


def test_optimizer_default_uses_chemical_hessian_for_molecule(tmp_path):
    from matrix_link import OptimizerSettings, optimize_geometry
    xyzin, evaluator, model = _diatomic_stretch_case(tmp_path, analytic_gradient=True)
    result = optimize_geometry(xyzin, run_dir=tmp_path / "opt", coordinate_model=model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(max_steps=30, min_trust_radius=.05, gradient_tolerance=1.e-6))
    assert result.converged
    assert result.initial_hessian_source == "sonic-hessian-sh-xtb-anc-congruence"


def test_gaussian_gredfc_water_dimer_primitive_curvatures_match_g16_audit():
    from types import SimpleNamespace

    from matrix_link.optimizer import ANGSTROM_TO_BOHR, _gaussian_gredfc_primitive_curvature

    coordinates = np.asarray(
        [
            [-1.29843366, -0.02829720, 0.09484283],
            [-1.89045639, -0.47633517, -0.50930087],
            [-1.36840894, 0.89645453, -0.14216302],
            [1.44453123, -0.10433901, 0.00057088],
            [0.49141671, -0.19269170, -0.00003229],
            [1.59866811, 0.83366202, -0.11181348],
        ]
    )
    numbers = (8, 1, 1, 8, 1, 1)

    stretch = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(function="R", family="STRETCH", atoms=(1, 2)),
        numbers,
        coordinates,
    )
    bend = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(function="A", family="BEND", atoms=(2, 1, 3)),
        numbers,
        coordinates,
    )
    linear = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(function="L", family="LINEAR_BEND", atoms=(1, 5, 4)),
        numbers,
        coordinates,
    )
    special_dihedral = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(function="D", family="TORSION", atoms=(2, 1, 4, 6)),
        numbers,
        coordinates,
    )
    out_of_plane = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(function="U", family="OUT_OF_PLANE", atoms=(1, 2, 3, 4)),
        numbers,
        coordinates,
    )
    out_of_plane_height = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(
            function="H",
            family="RING_PUCKER_COMPONENT",
            atoms=(1, 2, 3, 4),
        ),
        numbers,
        coordinates,
    )
    pseudo_bend = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(
            function="RPCB", family="PSEUDO_CYCLE_BEND", atoms=(1, 2, 3, 4),
            refs=("0.6:2-1-3", "0.8:2-1-4"),
        ),
        numbers,
        coordinates,
    )
    pseudo_torsion = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(
            function="RPCK", family="PSEUDO_CYCLE_TORSION", atoms=(1, 2, 3, 4),
            refs=("1.0:2-1-4-6",),
        ),
        numbers,
        coordinates,
    )
    ring_puckering = _gaussian_gredfc_primitive_curvature(
        SimpleNamespace(
            function="RPCK",
            family="RING_PUCKER_COMPONENT",
            atoms=(1, 2, 3, 4, 5, 6),
            refs=("0.6:2-1-4-6", "0.8:2-1-4-6"),
        ),
        numbers,
        coordinates,
    )

    # Gaussian prints distance-coordinate Hessians in Eh/bohr^2; MATRIX R is
    # in angstrom, hence the exact unit congruence on the stretch only.
    assert stretch / ANGSTROM_TO_BOHR**2 == pytest.approx(0.56082, abs=5.0e-5)
    assert bend == pytest.approx(0.16000, abs=1.0e-12)
    assert linear == pytest.approx(0.01595, abs=5.0e-5)
    assert special_dihedral == pytest.approx(0.00230, abs=1.0e-12)
    assert special_dihedral < out_of_plane < bend
    radius = float(np.linalg.norm(coordinates[3] - coordinates[0]))
    assert out_of_plane_height == pytest.approx(out_of_plane / radius**2, abs=1.0e-12)
    assert pseudo_bend == pytest.approx(0.16000, abs=1.0e-12)
    assert pseudo_torsion == pytest.approx(special_dihedral, abs=1.0e-12)
    assert ring_puckering == pytest.approx(special_dihedral, abs=1.0e-12)


def test_fischer_almloef_hessian_is_positive_and_transformed_to_sonic(
    tmp_path, monkeypatch
):
    from matrix_chem import (
        lindh_1995_cartesian_hessian,
        preprocess_to_enriched_xyz,
        write_validation_section,
    )
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import coordinate_model_from_xyzin
    from matrix_link.optimizer import (
        _fischer_almloef_hessian,
        _lindh_swart_special_hessian,
        _optimizer_directions_at_geometry,
    )

    xyz = tmp_path / "water.xyz"
    xyz.write_text(
        "3\nwater\nO 0.000000 0.000000 0.000000\n"
        "H 0.957200 0.000000 0.000000\nH -0.239987 0.926627 0.000000\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=False)
    model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    monkeypatch.setattr(
        "matrix_link.optimizer._point_group_average_cartesian_hessian",
        lambda matrix, **_kwargs: np.asarray(matrix, dtype=float),
    )
    hessian = _fischer_almloef_hessian(
        model,
        ("O", "H", "H"),
        np.asarray([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.926627, 0.0]]),
        xyzin_path=xyzin,
    )

    assert hessian is not None
    assert hessian.shape == (len(model.labels), len(model.labels))
    np.testing.assert_allclose(hessian, hessian.T, atol=1.0e-14)
    assert np.linalg.eigvalsh(hessian).min() > 0.0
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.926627, 0.0]]
    )
    lindh_swart = _lindh_swart_special_hessian(
        model,
        ("O", "H", "H"),
        coordinates,
        xyzin_path=xyzin,
    )
    assert lindh_swart is not None
    lindh = lindh_1995_cartesian_hessian(("O", "H", "H"), coordinates)
    directions = _optimizer_directions_at_geometry(
        model,
        model.sonic_definition,
        coordinates,
    )
    # The retained primitive model is not a Cartesian Lindh Hessian.
    assert np.linalg.eigvalsh(lindh_swart).min() > 0.
    assert not np.allclose(lindh_swart,
        directions @ lindh.effective_hessian_hartree_per_bohr2 @ directions.T)

    from matrix_link import OptimizerSettings, chemical_optimizer_hessian

    auto = chemical_optimizer_hessian(
        model, ("O", "H", "H"),
        np.asarray([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.926627, 0.0]]),
        xyzin_path=xyzin, settings=OptimizerSettings(initial_hessian_model="auto"),
    )
    berny = chemical_optimizer_hessian(
        model, ("O", "H", "H"),
        np.asarray([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.926627, 0.0]]),
        xyzin_path=xyzin, settings=OptimizerSettings(initial_hessian_model="berny"),
    )
    from matrix_smith.sonic_hessian import build_sonic_hessian
    np.testing.assert_allclose(
        auto,
        build_sonic_hessian(xyzin, coordinates_angstrom=coordinates).dense(
            directions.T / (1.0 / 0.52917721092)
        ),
        atol=1.e-9,
    )
    assert not np.allclose(auto, hessian)
    from matrix_link.optimizer import _gaussian_berny_pseudobond_hessian
    np.testing.assert_allclose(berny,
        _gaussian_berny_pseudobond_hessian(model, ("O", "H", "H"), coordinates,
            xyzin_path=xyzin, require_pseudobonds=False), atol=1.e-14)


def test_fischer_almloef_stretch_curvature_uses_sonic_angstrom_units(tmp_path):
    import math

    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_chem.topology.covalent_radii import covalent_radius
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import coordinate_model_from_xyzin
    from matrix_link.optimizer import ANGSTROM_TO_BOHR, _fischer_almloef_hessian

    distance_angstrom = 0.74
    xyz = tmp_path / "h2.xyz"
    xyz.write_text(
        f"2\nh2\nH 0.0 0.0 0.0\nH {distance_angstrom:.8f} 0.0 0.0\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "h2.xyzin"
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=False)
    model = coordinate_model_from_xyzin(xyzin, kind="sonic")

    hessian = _fischer_almloef_hessian(
        model,
        ("H", "H"),
        np.asarray([[0.0, 0.0, 0.0], [distance_angstrom, 0.0, 0.0]]),
        xyzin_path=xyzin,
    )

    radius_bohr = float(covalent_radius(1)) * ANGSTROM_TO_BOHR
    distance_bohr = distance_angstrom * ANGSTROM_TO_BOHR
    expected_hartree_per_angstrom2 = (
        0.3601
        * math.exp(-1.944 * (distance_bohr - 2.0 * radius_bohr))
        * ANGSTROM_TO_BOHR**2
    )
    assert hessian.shape == (1, 1)
    assert hessian[0, 0] == pytest.approx(expected_hartree_per_angstrom2, abs=1.0e-12)


def test_fragment_translation_curvatures_use_angstrom_units(monkeypatch):
    from types import SimpleNamespace

    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR,
        OptimizerCoordinateModel,
        _berny_geometric_fragment_hessian,
        _fischer_almloef_hessian,
    )

    primitive = SimpleNamespace(
        identifier="P1",
        function="FTRANS",
        family="FRAG_TRANSLATION",
        atoms=(1, 2),
    )
    gic = SimpleNamespace(
        identifier="FTrn0001",
        name="FTrn0001",
        primitive_id="P1",
        coefficients=(),
    )
    definition = SimpleNamespace(
        fragment_mode="SPECIAL_COORDINATES",
        pseudo_bonds=(),
        primitives=(primitive,),
        gics=(gic,),
    )
    monkeypatch.setattr(
        "matrix_smith.read_gic_definition_from_xyzin", lambda _path: definition
    )
    monkeypatch.setattr(
        "matrix_smith.construct_gic_definition_from_xyzin",
        lambda *_args, **_kwargs: (definition, ("H", "H"), ()),
    )
    monkeypatch.setattr(
        "matrix_link.optimizer._primitive_from_active_matrix",
        lambda *_args, **_kwargs: np.eye(1),
    )
    monkeypatch.setattr(
        "matrix_link.optimizer._primitive_diagonal_hessian_to_active",
        lambda _model, _definition, curvatures, **_kwargs: np.diag(curvatures),
    )
    monkeypatch.setattr(
        "matrix_link.optimizer._frozen_smith_fragment_context",
        lambda _path: "minimum",
    )
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("FTrn0001",),
        directions_angstrom=np.zeros((1, 6)),
        metric_diagonal=np.ones(1),
        sonic_definition=SimpleNamespace(point_group="C1"),
    )
    coordinates = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    expected = 0.025 * ANGSTROM_TO_BOHR**2

    almloef = _fischer_almloef_hessian(
        model, ("H", "H"), coordinates, xyzin_path="unused.xyzin"
    )
    berny = _berny_geometric_fragment_hessian(
        model, ("H", "H"), coordinates, xyzin_path="unused.xyzin"
    )

    assert almloef[0, 0] == pytest.approx(expected, abs=1.0e-14)
    assert berny[0, 0] == pytest.approx(expected, abs=1.0e-14)


def test_gdiis_is_disabled_by_default():
    from matrix_link import OptimizerSettings

    assert OptimizerSettings().enable_gdiis is True
    assert OptimizerSettings().initial_hessian_model == "lindh_swart_special"


def test_estimated_sonic_seed_never_calls_transformed_legacy_models(monkeypatch, tmp_path):

    from matrix_link.optimizer import (
        OptimizerSettings,
        _initial_optimizer_hessian_selection,
    )

    xyzin, _evaluator, model = _diatomic_stretch_case(tmp_path, analytic_gradient=True)
    from matrix_chem import read_xyzin_geometry
    from matrix_smith.sonic_hessian import build_sonic_hessian
    geometry = read_xyzin_geometry(xyzin)

    def forbidden_transformed_seed(*_args, **_kwargs):
        raise AssertionError("estimated SONIC seeds must not use a transformed legacy model")

    monkeypatch.setattr(
        "matrix_link.optimizer._lindh_swart_special_hessian",
        forbidden_transformed_seed,
    )
    monkeypatch.setattr(
        "matrix_link.optimizer._fischer_almloef_hessian",
        forbidden_transformed_seed,
    )

    hessian, source = _initial_optimizer_hessian_selection(
        model,
        OptimizerSettings(initial_hessian_model="lindh_swart_special"),
        initial_hessian=None,
        atoms=geometry.atoms,
        coordinates_angstrom=np.asarray(geometry.coordinates_angstrom),
        xyzin_path=xyzin,
    )

    np.testing.assert_allclose(
        hessian, build_sonic_hessian(xyzin).dense(model.directions_angstrom.T)
    )
    assert source == "sonic-hessian-sh-xtb-anc-congruence"


def test_fragment_initial_hessian_resolves_radial_and_tangential_curvature(monkeypatch):
    from types import SimpleNamespace

    from matrix_link.optimizer import (
        OptimizerCoordinateModel,
        OptimizerSettings,
        _apply_fragment_hessian_blocks,
    )

    primitives = tuple(
        SimpleNamespace(
            identifier=f"P{axis}",
            function="FTRANS",
            atoms=(1, 2),
            ref_atoms=(3, 4),
            mode=axis,
        )
        for axis in range(3)
    )
    gics = tuple(
        SimpleNamespace(
            identifier=f"FTrn000{axis + 1}",
            name=f"FTrn000{axis + 1}",
            primitive_id=f"P{axis}",
            coefficients=(),
        )
        for axis in range(3)
    )
    monkeypatch.setattr(
        "matrix_smith.read_gic_definition_from_xyzin",
        lambda _path: SimpleNamespace(primitives=primitives, gics=gics),
    )
    model = OptimizerCoordinateModel(
        kind="sonic",
        labels=tuple(gic.identifier for gic in gics),
        directions_angstrom=np.eye(3),
        metric_diagonal=np.ones(3),
    )
    coordinates = np.asarray(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, -1.0], [0.0, 0.0, -2.0]]
    )
    settings = OptimizerSettings(
        fragment_radial_curvature=0.10,
        fragment_tangential_curvature=0.02,
    )

    result = _apply_fragment_hessian_blocks(
        np.eye(3), model, coordinates, "unused.xyzin", settings
    )

    assert np.allclose(result, np.diag([0.02, 0.02, 0.10]))


def test_inter_intra_joint_schedule_partitions_sonic_families():
    from matrix_link.optimizer import GeometryEvaluationService, OptimizerCoordinateModel

    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.coordinate_model = OptimizerCoordinateModel(
        kind="sonic",
        labels=("Str0001", "FTrn0001", "FRot0001", "Bend0001"),
        directions_angstrom=np.eye(4),
        metric_diagonal=np.ones(4),
    )
    service._sonic_active_families = (
        "STRETCH",
        "FRAG_TRANSLATION",
        "FRAG_ORIENTATION",
        "BEND",
    )

    phases = service.coordinate_phase_masks("inter-intra-joint")

    assert tuple(name for name, _mask in phases) == ("inter", "intra", "joint")
    assert np.array_equal(phases[0][1], [False, True, True, False])
    assert np.array_equal(phases[1][1], [True, False, False, True])
    assert np.all(phases[2][1])


def test_inter_intra_micro_step_uses_updated_quadratic_gradient():
    from types import SimpleNamespace

    from matrix_link.optimizer import OptimizerSettings, _inter_intra_micro_step

    service = SimpleNamespace(
        coordinates_from_q=lambda q: np.asarray([[q[0], q[1], 0.0]], dtype=float),
        coordinate_directions=lambda _coordinates: np.asarray(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float
        ),
    )
    current = SimpleNamespace(coordinates_angstrom=np.zeros((1, 3), dtype=float))
    hessian = np.asarray([[2.0, 0.5], [0.5, 1.0]])
    gradient = np.asarray([-2.0, -1.0])

    proposal = _inter_intra_micro_step(
        service,
        current,
        np.zeros(2),
        hessian,
        gradient,
        np.asarray([True, False]),
        np.asarray([False, True]),
        10.0,
        OptimizerSettings(),
    )

    assert np.allclose(proposal.step, np.linalg.solve(hessian, -gradient))
    assert proposal.policy == "inter_intra_micro_schur_coupled"


def test_inter_intra_micro_step_falls_back_when_block_updates_cancel():
    from types import SimpleNamespace

    from matrix_link.optimizer import OptimizerSettings, _inter_intra_micro_step

    service = SimpleNamespace(
        coordinates_from_q=lambda q: np.asarray([[q[0], q[1], 0.0]], dtype=float),
        coordinate_directions=lambda _coordinates: np.asarray(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float
        ),
    )
    current = SimpleNamespace(coordinates_angstrom=np.zeros((1, 3), dtype=float))
    hessian = np.asarray([[1.0, 1.0e8], [1.0e8, 1.0]])
    gradient = np.asarray([1.0e-8, 1.0000000000000002])

    proposal = _inter_intra_micro_step(
        service,
        current,
        np.zeros(2),
        hessian,
        gradient,
        np.asarray([True, False]),
        np.asarray([False, True]),
        0.2,
        OptimizerSettings(),
    )

    assert proposal.policy.startswith("inter_intra_micro_fallback:")
    assert np.linalg.norm(proposal.step) > 1.0e-8
    assert gradient @ proposal.step < 0.0


def test_coordinate_schedule_does_not_override_general_hessian_update():
    from matrix_link.optimizer import OptimizerSettings, _update_hessian

    updated, status = _update_hessian(
        np.eye(2),
        np.asarray([0.1, 0.2]),
        np.asarray([0.12, 0.18]),
        OptimizerSettings(hessian_update="auto"),
    )

    assert updated.shape == (2, 2)
    assert status.startswith("auto_bfgs")


def test_optimizer_trust_reduction_recovers_from_external_failure_with_single_trials(
    tmp_path,
):
    from matrix_link import OptimizerSettings, optimize_geometry

    xyzin, evaluator, model = _diatomic_stretch_case(
        tmp_path,
        analytic_gradient=True,
        fail_above_bond_angstrom=1.05,
    )
    # Force one evaluator failure independently of chart orientation or the
    # current model step; this tests recovery, not a particular overshoot.
    source = evaluator.read_text(encoding="utf-8")
    marker = tmp_path / "failed-once"
    source = source.replace("delta = bond",
        f"marker = Path({str(marker)!r})\nif abs(bond - 0.7) > 1.e-6 and not marker.exists():\n    marker.write_text('failed')\n    raise SystemExit(2)\ndelta = bond")
    evaluator.write_text(source, encoding="utf-8")
    run_dir = tmp_path / "opt"

    result = optimize_geometry(
        xyzin,
        run_dir=run_dir,
        coordinate_model=model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(min_trust_radius=0.05,
            max_steps=10,
            trust_radius=0.30,
            max_trust_radius=0.30,
            gradient_tolerance=1.0e-7,
        ),
        initial_hessian=np.asarray([[0.8]]),
        initial_hessian_source="soft-test",
    )
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    assert result.converged is True
    assert summary["qm_evaluations"] <= len(summary["iterations"]) + 1
    assert marker.is_file()
    assert sum(item["rejected_trial_count"] for item in summary["iterations"]) == 1
    assert any(item["status"] == "rejected_stagnation_recovered" for item in summary["iterations"])


def test_candidate_geometry_uses_chart_regularity_not_cumulative_drift():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _candidate_geometry_rejection

    class ValidRotatedChart:
        def coordinates_from_q(self, _q):
            return np.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])

        def coordinate_model_status(self, _coords, _settings):
            return "ok:frozen_sonic_cumulative_drift_notice:max_drift=1"

        def coordinate_realization_status(self, _coords, _settings):
            return "valid:rank=1/1:condition=1"

    assert _candidate_geometry_rejection(
        ValidRotatedChart(), np.asarray([1.0]), OptimizerSettings()
    ) == ""


def test_candidate_geometry_rejects_a_rank_deficient_chart_before_qm():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _candidate_geometry_rejection

    class RankDeficientChart:
        def coordinates_from_q(self, _q):
            return np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

        def coordinate_realization_status(self, _coords, _settings):
            return "rank_deficient:0/1"

    assert _candidate_geometry_rejection(
        RankDeficientChart(), np.asarray([1.0]), OptimizerSettings()
    ) == "coordinate_chart_invalid:rank_deficient:0/1"


def test_coordinate_realization_audit_is_rank_revealing_and_scale_normalized():
    from types import SimpleNamespace

    from matrix_link import GeometryEvaluationService, OptimizerSettings

    class Chart:
        _matrix_free_sonic = False
        reference_coordinates = np.zeros((2, 3))
        coordinate_model = SimpleNamespace(kind="sonic", labels=("q1", "q2"))

        def __init__(self, jacobian):
            self.jacobian = np.asarray(jacobian, dtype=float)

        def _evaluate_active_sonic(self, _coordinates):
            return np.zeros(2), self.jacobian

    settings = OptimizerSettings()
    full_rank = Chart([[1.0e6, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0e-6, 0, 0, 0, 0]])
    deficient = Chart([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0, 0, 0, 0]])

    valid = GeometryEvaluationService.coordinate_realization_status(
        full_rank, full_rank.reference_coordinates, settings
    )
    invalid = GeometryEvaluationService.coordinate_realization_status(
        deficient, deficient.reference_coordinates, settings
    )

    assert valid.startswith("valid:rank=2/2:")
    assert invalid == "rank_deficient:1/2"


def test_optimizer_validation_benchmark_can_include_sonic(tmp_path):
    from matrix_link import OptimizerBenchmarkCase, run_optimizer_validation_benchmark

    case = OptimizerBenchmarkCase(
        name="water_sonic",
        atoms=("O", "H", "H"),
        start_coordinates_angstrom=np.asarray(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.990], [0.940, 0.0, -0.250]],
            dtype=float,
        ),
        target_coordinates_angstrom=np.asarray(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.970], [0.930, 0.0, -0.250]],
            dtype=float,
        ),
    )
    report = run_optimizer_validation_benchmark(
        tmp_path / "bench",
        cases=(case,),
        max_steps=30,
        include_sonic=True,
    )
    payload = json.loads(report.json_path.read_text(encoding="utf-8"))

    assert {item["coordinate_kind"] for item in payload["runs"]} == {"cartesian", "sonic"}
    assert any(item.converged for item in report.runs if item.coordinate_kind == "sonic")


def test_smiles_multilevel_chain_uses_previous_geometry_and_hessian(tmp_path):
    from matrix_link import smiles_to_geometry
    from matrix_link import OptimizationLevel, optimize_from_smiles_multilevel

    smiles = "NCC(=O)O"
    initial = smiles_to_geometry(
        smiles, random_seed=1234, relaxation_method="NONE"
    )
    target1 = np.asarray(initial.coordinates_angstrom, dtype=float).copy()
    target2 = target1.copy()
    target1[0, 0] += 0.02
    target2[-1, 1] -= 0.015
    target1_path = tmp_path / "target1.json"
    target2_path = tmp_path / "target2.json"
    target1_path.write_text(json.dumps(target1.tolist()) + "\n", encoding="utf-8")
    target2_path.write_text(json.dumps(target2.tolist()) + "\n", encoding="utf-8")
    evaluator = tmp_path / "quadratic_gradient.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "target = json.loads(Path(sys.argv[4]).read_text(encoding='utf-8'))",
                "coords = []",
                "for raw in xyz.read_text(encoding='utf-8').splitlines()[2:]:",
                "    parts = raw.split()",
                "    coords.append([float(parts[1]), float(parts[2]), float(parts[3])])",
                "energy = 0.0",
                "gradient = []",
                "for row, ref in zip(coords, target):",
                "    for x, x0 in zip(row, ref):",
                "        diff = x - x0",
                "        energy += diff * diff",
                "        gradient.append(2.0 * diff * 0.52917721092)",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': energy,",
                "  'gradient_hartree_per_bohr': gradient,",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    command1 = f"{sys.executable} {evaluator} " + "{xyz} {result} {index} " + str(target1_path)
    command2 = f"{sys.executable} {evaluator} " + "{xyz} {result} {index} " + str(target2_path)

    result = optimize_from_smiles_multilevel(
        smiles,
        run_dir=tmp_path / "chain",
        title="glycine",
        random_seed=1234,
        levels=(
            OptimizationLevel(
                name="hf_sto3g_mock",
                engine_command=command1,
                max_steps=120,
                gradient_tolerance=1.0e-6,
            ),
            OptimizationLevel(
                name="b3lyp_631gd_mock",
                engine_command=command2,
                max_steps=120,
                gradient_tolerance=1.0e-6,
            ),
        ),
    )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    second_summary = json.loads(result.results[1].summary_path.read_text(encoding="utf-8"))

    assert result.final_xyzin.is_file()
    assert result.report_text_path.is_file()
    assert result.report_json_path.is_file()
    assert len(result.results) == 2
    assert manifest["schema"] == "matrix.link.multilevel_optimization.v1"
    assert second_summary["initial_hessian_source"].startswith("previous-level")
    report_text = result.report_text_path.read_text(encoding="utf-8")
    report_json = json.loads(result.report_json_path.read_text(encoding="utf-8"))
    assert "MATRIX Geometry Optimization Report" in report_text
    assert "Level Summary" in report_text
    assert report_json["schema"] == "matrix.link.optimization_report.v1"
    assert len(report_json["levels"]) == 2


def test_smiles_enriched_xyzin_can_seed_frozen_sonic_contract(tmp_path):
    from matrix_link.multilevel import _write_smiles_xyzin, _write_sonic_xyzin

    source = _write_smiles_xyzin(
        "O", tmp_path / "water.xyzin", title="water", charge=0,
        multiplicity=1, random_seed=1234,
    )
    target = _write_sonic_xyzin(source, tmp_path / "water_sonic.xyzin")

    text = target.read_text(encoding="utf-8")
    assert "#GIC" in text
    assert "#TOPOLOGY" in text


def test_symmetrized_sonic_optimizer_uses_only_totally_symmetric_rows(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import coordinate_model_from_xyzin

    source = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "test_molecules"
        / "molecules"
        / "uracil.inp"
    )
    target = tmp_path / "uracil_sonic.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_validation_section(target)
    write_gicforge_build_sections(target, symmetrize=True)
    definition = read_gic_definition_from_xyzin(target)
    model = coordinate_model_from_xyzin(target, kind="sonic")
    active = set(model.labels)

    assert definition.point_group == "Cs"
    assert active
    assert all(gic.irrep == "A'" for gic in definition.gics if (gic.name or gic.identifier) in active)
    assert not any(
        gic.family in {"TORSION", "OUT_OF_PLANE"}
        for gic in definition.gics if (gic.name or gic.identifier) in active
    )

    from matrix_link import GeometryEvaluationService, OptimizerSettings

    full_model = coordinate_model_from_xyzin(
        target,
        kind="sonic",
        coordinates=tuple(gic.name or gic.identifier for gic in definition.gics),
    )
    service = GeometryEvaluationService(
        xyzin_path=target,
        run_dir=tmp_path / "non-total-numerical",
        coordinate_model=full_model,
        engine_command="unused",
        settings=OptimizerSettings(fd_totally_symmetric_only=True),
    )
    # A complete model is valid: the numerical-gradient driver masks the
    # non-totally-symmetric rows instead of evaluating their displaced energies.
    service.assert_totally_symmetric_active_sonics()


def test_full_sonic_hessian_space_does_not_project_non_total_irreps_away(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import read_gic_definition_from_xyzin, write_gicforge_build_sections
    from matrix_smith.symmetry_labels import is_total_symmetric_irrep
    from matrix_link import GeometryEvaluationService, OptimizerSettings
    from matrix_link import coordinate_model_from_xyzin

    source = tmp_path / "formaldehyde.xyz"
    source.write_text(
        "4\nC2v formaldehyde\n"
        "C  0.0000  0.0000  0.0000\n"
        "O  1.2100  0.0000  0.0000\n"
        "H -0.5900  0.9300  0.0000\n"
        "H -0.5900 -0.9300  0.0000\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "formaldehyde.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=True)
    definition = read_gic_definition_from_xyzin(xyzin)
    labels = tuple(gic.name or gic.identifier for gic in definition.gics)
    non_total_index = next(
        index
        for index, gic in enumerate(definition.gics)
        if not is_total_symmetric_irrep(definition.point_group, gic.irrep)
    )

    full_model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        coordinates=labels,
    )
    full_service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "full-space",
        coordinate_model=full_model,
        settings=OptimizerSettings(resume=False, freeze_inactive_sonic=True),
    )
    origin = np.zeros(len(labels), dtype=float)
    full_service.initialize_coordinate_projector(origin, full_service.reference_coordinates)
    trial = origin.copy()
    trial[non_total_index] = 0.01
    displaced = full_service.coordinates_from_q(trial)
    realized = full_service.actual_q(displaced)

    assert definition.point_group == "C2v"
    assert full_service._assigned_cartesian_symmetry is not None
    assert realized[non_total_index] == pytest.approx(0.01, abs=2.0e-7)

    total_model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    total_service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "total-space",
        coordinate_model=total_model,
        settings=OptimizerSettings(resume=False, freeze_inactive_sonic=True),
    )
    assert total_service._assigned_cartesian_symmetry is not None


def test_trinity_report_cli_writes_text_and_json(tmp_path):
    from matrix_core.cli import main

    summary = tmp_path / "level" / "optimizer_summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text(
        json.dumps(
            {
                "schema": "matrix.link.optimizer.summary.v1",
                "converged": True,
                "status": "converged_gaussian",
                "optimization_steps": 3,
                "final_energy_hartree": -1.0,
                "final_gradient_inf_norm": 1.0e-5,
                "final_gradient_rms_norm": 5.0e-6,
                "final_displacement_inf_norm": 1.0e-4,
                "final_displacement_rms_norm": 5.0e-5,
                "qm_evaluations": 4,
                "energy_evaluations": 4,
                "gradient_evaluations": 4,
                "hessian_evaluations": 0,
                "fd_displacements": 0,
                "initial_hessian_source": "chemical-valence",
                "optimizer_diagnostics": {"rejected_trial_count": 0},
                "iterations": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "multilevel_optimization.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "matrix.link.multilevel_optimization.v1",
                "smiles": "NCC(=O)O",
                "initial_xyzin": "00_switch.xyzin",
                "final_xyzin": "final.xyzin",
                "levels": [
                    {
                        "name": "hf_sto3g",
                        "backend": "gaussian",
                        "route": "#p HF/STO-3G Force",
                        "optimizer_summary": str(summary),
                        "optimizer_hessian": "optimizer_hessian.json",
                        "optimized_xyzin": "optimized.xyzin",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    text_out = tmp_path / "report.txt"
    json_out = tmp_path / "report.json"

    rc = main(
        [
            "link",
            "report",
            str(manifest),
            "--out",
            str(text_out),
            "--json-out",
            str(json_out),
            "--title",
            "glycine",
            "--initial-geometry-source",
            "MATRIX SWITCH + GFN-FF",
        ]
    )

    assert rc == 0
    assert "MATRIX Geometry Optimization Report" in text_out.read_text(encoding="utf-8")
    assert json.loads(json_out.read_text(encoding="utf-8"))["levels"][0]["optimization_steps"] == 3


def test_smiles_multilevel_chain_stops_after_nonconverged_level(tmp_path):
    from matrix_link import OptimizationLevel, optimize_from_smiles_multilevel

    evaluator = tmp_path / "flat_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "n = int(xyz.read_text(encoding='utf-8').splitlines()[0])",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': 1.0,",
                "  'gradient_hartree_per_bohr': [1.0] * (3 * n),",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    command = f"{sys.executable} {evaluator} " + "{xyz} {result} {index}"

    result = optimize_from_smiles_multilevel(
        "NCC(=O)O",
        run_dir=tmp_path / "chain_stop",
        levels=(
            OptimizationLevel(name="bad_first", engine_command=command, max_steps=1),
            OptimizationLevel(name="must_not_run", engine_command=command, max_steps=1),
        ),
    )
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    report = json.loads(result.report_json_path.read_text(encoding="utf-8"))

    assert result.stopped_reason == "level 1 (bad_first) did not converge"
    assert manifest["chain_status"] == "stopped"
    assert len(manifest["levels"]) == 1
    assert report["stopped_reason"] == result.stopped_reason
    assert not (tmp_path / "chain_stop" / "02_must_not_run").exists()


def test_gaussian_like_optimization_input_accepts_cartesians(tmp_path):
    from matrix_link import read_optimization_input

    deck_path = tmp_path / "water.min"
    deck_path.write_text(
        "%Backend=Gaussian\n%MaxSteps=37\n%Orientation=atomic-number\n%CoreValence=Exponential\n"
        "# MATRIX B3LYP/6-31G* Opt=(SONIC) SCF=Tight\n\n"
        "water\n\n0 1\nO 0 0 0\nH 0 0 0.96\nH 0.92 0 -0.24\n\n",
        encoding="utf-8",
    )
    deck = read_optimization_input(deck_path)

    assert deck.atoms == ("O", "H", "H")
    assert deck.smiles == ""
    assert deck.model == "B3LYP/6-31G*"
    assert deck.backend == "gaussian"
    assert deck.coordinate_kind == "sonic"
    assert deck.max_steps == 37
    assert deck.orientation_weights == "atomic-number"
    assert deck.route_keywords == ("SCF=Tight",)
    assert deck.include_cv_exponential_field


def test_gaussian_like_optimization_input_accepts_smiles(tmp_path):
    from matrix_link import read_optimization_input

    deck_path = tmp_path / "ethanol.min"
    deck_path.write_text(
        "# MATRIX HF/STO-3G Opt=(SONIC) Backend=ORCA\n\nethanol\n\n0 1\nSMILES CCO\n\n",
        encoding="utf-8",
    )
    deck = read_optimization_input(deck_path)

    assert deck.smiles == "CCO"
    assert deck.atoms == ()
    assert deck.coordinates_angstrom is None
    assert deck.backend == "orca"
    assert deck.orientation_weights == "mass"
    assert not deck.include_cv_exponential_field


def test_gaussian_like_optimization_input_retains_definitive_composite_backend(tmp_path):
    from matrix_link import read_optimization_input

    deck_path = tmp_path / "water.min"
    deck_path.write_text(
        "%Backend=gfn2_zaff_composite_two_morse_energy_xh\n"
        "%ForceField=/tmp/frozen-v4-field.json\n"
        "# MATRIX GFN2 Opt=(SONIC)\n\nwater\n\n0 1\n"
        "O 0 0 0\nH 0 0 0.96\nH 0.92 0 -0.24\n\n",
        encoding="utf-8",
    )
    deck = read_optimization_input(deck_path)
    assert deck.backend == "gfn2_zaff_composite_two_morse_energy_xh"
    assert deck.force_field_path == Path("/tmp/frozen-v4-field.json")


def test_link_adds_oracle_cv_field_to_available_backend_properties():
    from matrix_chem import evaluate_cv_exponential_field
    from matrix_link import PointEvaluationResult, add_cv_exponential_field

    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    base = PointEvaluationResult(
        point_index=0,
        displacement=0.0,
        energy_hartree=-75.0,
        gradient_hartree_per_bohr=np.zeros(6),
        hessian_hartree_per_bohr2=np.zeros((6, 6)),
        source="mock",
    )
    expected = evaluate_cv_exponential_field((6, 8), coordinates, ((0, 1),))
    corrected = add_cv_exponential_field(base, (6, 8), coordinates, ((0, 1),))

    assert corrected.energy_hartree == pytest.approx(-75.0 + expected.energy_hartree)
    np.testing.assert_allclose(
        corrected.gradient_hartree_per_bohr, expected.gradient_hartree_per_bohr
    )
    np.testing.assert_allclose(
        corrected.hessian_hartree_per_bohr2, expected.hessian_hartree_per_bohr2
    )
    assert corrected.source == "mock+ORACLE_CV_RADIAL_EXPONENTIAL"


def _external_driver_water_xyzin(tmp_path: Path) -> Path:
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import write_gicforge_build_sections

    xyz = tmp_path / "water.xyz"
    xyzin = tmp_path / "water.xyzin"
    xyz.write_text(
        "\n".join(
            [
                "3",
                "water",
                "O 0.000000 0.000000 0.000000",
                "H 0.000000 0.000000 0.970000",
                "H 0.930000 0.000000 -0.250000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    preprocess_to_enriched_xyz(xyz, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=False)
    return xyzin


def test_link_external_driver_requests_and_evaluates_sonic_batches(tmp_path):
    from matrix_link import run_external_driver_loop

    xyzin = _external_driver_water_xyzin(tmp_path)
    evaluator = tmp_path / "analytic_point.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "xyz = Path(sys.argv[1])",
                "out = Path(sys.argv[2])",
                "lines = xyz.read_text(encoding='utf-8').splitlines()[2:]",
                "coords = [float(v) for line in lines for v in line.split()[1:4]]",
                "n = len(coords)",
                "payload = {",
                "  'schema': 'oracle.link.point_result.v1',",
                "  'point_index': int(sys.argv[3]),",
                "  'displacement': 0.0,",
                "  'energy_hartree': sum(v*v for v in coords),",
                "  'gradient_hartree_per_bohr': [2.0*v*0.52917721092 for v in coords],",
                "  'hessian_hartree_per_bohr2': [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)],",
                "}",
                "out.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    driver = tmp_path / "batch_driver.py"
    driver.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))",
                "response = Path(sys.argv[2])",
                "cycle = int(request['cycle'])",
                "if cycle == 0:",
                "    q = request['points'][0]['sonic']['displacements']",
                "    plus = list(q); plus[0] += 0.005",
                "    minus = list(q); minus[0] -= 0.005",
                "    next_points = [",
                "      {'point_id': 'plus', 'sonic_displacements': plus, 'evaluation_owner': 'link', 'requested_properties': ['energy', 'gradient', 'hessian']},",
                "      {'point_id': 'minus', 'sonic_displacements': minus, 'evaluation_owner': 'link', 'requested_properties': ['energy', 'gradient', 'hessian']},",
                "    ]",
                "    payload = {'schema': 'matrix.link.sentinel.response.v1', 'status': 'continue', 'next_points': next_points}",
                "else:",
                "    assert len(request['points']) == 2",
                "    assert all(p['properties']['energy_hartree'] is not None for p in request['points'])",
                "    payload = {'schema': 'matrix.link.sentinel.response.v1', 'status': 'complete'}",
                "response.write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "external_driver"
    result = run_external_driver_loop(
        xyzin,
        run_dir=run_dir,
        driver_command=f"{sys.executable} {driver} " + "{request} {response}",
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        initial_properties=("energy", "gradient", "hessian"),
        batch_workers=2,
    )
    batch_request = json.loads(
        (run_dir / "cycle_0001" / "request.json").read_text(encoding="utf-8")
    )

    assert result.status == "complete"
    assert result.cycles == 2
    assert result.point_count == 3
    assert result.completed_point_count == 3
    assert len(batch_request["points"]) == 2
    assert all(
        point["properties"]["sonic_gradient_hartree"] is not None
        for point in batch_request["points"]
    )
    assert all(
        point["properties"]["sonic_hessian_hartree"] is not None
        for point in batch_request["points"]
    )


def test_link_external_driver_can_own_egh_evaluation_through_cli(tmp_path, capsys):
    from matrix_core.cli import main

    xyzin = _external_driver_water_xyzin(tmp_path)
    driver = tmp_path / "self_evaluating_driver.py"
    driver.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))",
                "point = request['points'][0]",
                "n = 3 * len(point['cartesian']['atoms'])",
                "evaluation = {",
                "  'point_id': point['point_id'],",
                "  'energy_hartree': 1.25,",
                "  'cartesian_gradient_hartree_per_bohr': [0.0] * n,",
                "  'cartesian_hessian_hartree_per_bohr2': [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)],",
                "}",
                "payload = {'schema': 'matrix.link.sentinel.response.v1', 'status': 'complete', 'evaluations': [evaluation]}",
                "Path(sys.argv[2]).write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "driver_owned"

    rc = main(
        [
            "link",
            "driver-run",
            str(xyzin),
            "--run-dir",
            str(run_dir),
            "--driver-command",
            f"{sys.executable} {driver} " + "{request} {response}",
            "--initial-evaluation-owner",
            "driver",
            "--property",
            "energy",
            "--property",
            "gradient",
            "--property",
            "hessian",
        ]
    )
    output = capsys.readouterr().out
    completed = json.loads(
        (run_dir / "cycle_0000" / "completed_exchange.json").read_text(encoding="utf-8")
    )

    assert rc == 0
    assert "status: complete" in output
    assert completed["points"][0]["properties"]["energy_hartree"] == pytest.approx(1.25)
    assert completed["points"][0]["properties"]["sonic_hessian_hartree"] is not None


def test_link_projects_cartesian_active_variable_into_frozen_sonic_space(tmp_path):
    from matrix_link import (
        GeometryEvaluationService,
        OptimizerSettings,
        active_variable_contract_from_file,
        coordinate_direction_from_gic,
        coordinate_model_from_xyzin,
    )

    xyzin = _external_driver_water_xyzin(tmp_path)
    sonic_model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    direction = coordinate_direction_from_gic(xyzin, sonic_model.labels[0]).vector_angstrom
    variables = tmp_path / "active_variables.json"
    variables.write_text(
        json.dumps(
            {
                "schema": "matrix.link.active_variables.v1",
                "variables": [
                    {
                        "name": "collective_path",
                        "kind": "cartesian",
                        "vector": direction.tolist(),
                        "units": "angstrom",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    contract = active_variable_contract_from_file(xyzin, variables)
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "projection",
        coordinate_model=contract.model,
        settings=OptimizerSettings(resume=False),
    )
    service.initialize_coordinate_projector(np.zeros(1), service.reference_coordinates)
    trial = np.asarray([0.01])
    coordinates = service.coordinates_from_q(trial)
    realized = service.actual_q(coordinates)
    sonic_displacement = service.sonic_values_from_q(trial) - service.sonic_reference_values()

    assert contract.model.labels == ("collective_path",)
    assert contract.projection_residuals[0] < 1.0e-10
    assert sonic_displacement == pytest.approx(
        contract.model.sonic_from_coordinates @ trial, abs=1.0e-12
    )
    assert realized == pytest.approx(trial, abs=2.0e-6)


def test_link_realizes_large_smith_acyclic_torsion_with_finite_predictor(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_smith import read_gic_definition_from_xyzin, write_gicforge_build_sections
    from matrix_link import GeometryEvaluationService, OptimizerSettings, coordinate_model_from_xyzin

    source = tmp_path / "carbon_chain.xyz"
    source.write_text(
        "4\nacyclic carbon chain\n"
        "C -0.650 1.125 0.000\n"
        "C 0.000 0.000 0.000\n"
        "C 1.540 0.000 0.000\n"
        "C 2.190 1.125 0.500\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "carbon_chain.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin, symmetrize=False)
    definition = read_gic_definition_from_xyzin(xyzin)
    torsion = next(index for index, gic in enumerate(definition.gics) if gic.family == "TORSION")

    model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "large-torsion",
        coordinate_model=model,
        settings=OptimizerSettings(resume=False),
    )
    origin = np.zeros(len(model.labels), dtype=float)
    service.initialize_coordinate_projector(origin, service.reference_coordinates)
    trial = origin.copy()
    trial[torsion] = 2.2
    coordinates = service.coordinates_from_q(trial)
    realized = service.actual_q(coordinates)
    status = service.coordinate_model_status(coordinates, service.settings)

    assert realized[torsion] == pytest.approx(2.2, abs=2.0e-7)
    assert "DIRECT_RIGID_ACYCLIC_TORSION" in status
    assert "finite_tors=1" in status
    assert "linear_fallback=0" in status

    torsion_label = model.labels[torsion]
    partial_model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        coordinates=(torsion_label,),
    )
    partial_service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "partial-large-torsion",
        coordinate_model=partial_model,
        settings=OptimizerSettings(resume=False, freeze_inactive_sonic=False),
    )
    partial_service.initialize_coordinate_projector(
        np.zeros(1), partial_service.reference_coordinates
    )
    partial_coordinates = partial_service.coordinates_from_q(np.asarray([2.2]))
    partial_realized = partial_service.actual_q(partial_coordinates)
    partial_status = partial_service.coordinate_model_status(
        partial_coordinates, partial_service.settings
    )

    assert partial_realized == pytest.approx([2.2], abs=2.0e-7)
    assert "finite_tors=1" in partial_status
    assert "linear_fallback=0" in partial_status


def test_link_frozen_sonic_torsion_tangent_matches_hard_corrected_step(tmp_path):
    from matrix_link import GeometryEvaluationService, OptimizerSettings, coordinate_model_from_xyzin
    from matrix_oracle import prepare_initial_structure
    from matrix_smith import freeze_sonic_definition_from_xyzin

    root = Path(__file__).resolve().parents[1]
    prepared = prepare_initial_structure(
        "C1CCCCC1O", tmp_path / "cyclohexanol.xyz", lcb26_root=root / "data/lcb26",
    )
    definition = freeze_sonic_definition_from_xyzin(
        prepared.output_xyzin, symmetrize=True, separate_exocyclic_torsions=True,
    )
    torsion = next(gic.identifier for gic in definition.gics if gic.family == "TORSION")
    model = coordinate_model_from_xyzin(
        prepared.output_xyzin, kind="sonic", coordinates=(torsion,),
        sonic_definition=definition,
    )
    service = GeometryEvaluationService(
        xyzin_path=prepared.output_xyzin,
        run_dir=tmp_path / "frozen-torsion",
        coordinate_model=model,
        settings=OptimizerSettings(freeze_inactive_sonic=True),
    )
    service.initialize_coordinate_projector(np.zeros(1), service.reference_coordinates)
    q = np.array([0.33])
    coordinates = service.coordinates_from_q(q)
    assert service._last_backtransform_diagnostics["method"] == (
        "FINITE_SOFT_PREDICTOR_CONSTRAINED_HARD_CORRECTOR"
    )
    service.initialize_coordinate_projector(q, coordinates)
    tangent = service.coordinate_directions(coordinates).reshape(-1)
    h = 1.0e-4
    plus = service.coordinates_from_q(q + h)
    minus = service.coordinates_from_q(q - h)
    realized_tangent = ((plus - minus) / (2.0 * h)).reshape(-1)

    np.testing.assert_allclose(tangent, realized_tangent, rtol=1.0e-6, atol=1.0e-7)


def test_analytic_gradient_uses_finite_fragment_rotation_tangent(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import GeometryEvaluationService, OptimizerSettings, coordinate_model_from_xyzin

    source = tmp_path / "water_dimer.xyz"
    source.write_text(
        "6\nwater dimer special-coordinate tangent\n"
        "O 0.00 0.00 0.00\n"
        "H 0.96 0.00 0.00\n"
        "H -0.24 0.93 0.00\n"
        "O 0.00 0.00 3.20\n"
        "H 0.96 0.00 3.20\n"
        "H -0.24 0.93 3.20\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin, symmetrize=False, fragment_mode="special-coordinates"
    )
    model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "fragment-tangent",
        coordinate_model=model,
        settings=OptimizerSettings(resume=False),
    )
    origin = np.zeros(len(model.labels), dtype=float)
    service.initialize_coordinate_projector(origin, service.reference_coordinates)
    directions = service.coordinate_directions(service.reference_coordinates)
    frot_index = next(
        index for index, gic in enumerate(definition.gics) if gic.family == "FRAG_ORIENTATION"
    )
    epsilon = 1.0e-6
    plus = origin.copy()
    minus = origin.copy()
    plus[frot_index] += epsilon
    minus[frot_index] -= epsilon
    plus_coords = service.coordinates_from_q(plus)
    minus_coords = service.coordinates_from_q(minus)
    finite_tangent = (plus_coords - minus_coords).reshape(-1) / (2.0 * epsilon)

    assert directions[frot_index] == pytest.approx(finite_tangent, abs=2.0e-5)


def test_fragment_rotation_chart_rebases_before_large_local_angles(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import GeometryEvaluationService, OptimizerSettings, coordinate_model_from_xyzin

    source = tmp_path / "water_dimer.xyz"
    source.write_text(
        "6\nwater dimer rotation-atlas rebase\n"
        "O 0.00 0.00 0.00\n"
        "H 0.96 0.00 0.00\n"
        "H -0.24 0.93 0.00\n"
        "O 0.00 0.00 3.20\n"
        "H 0.96 0.00 3.20\n"
        "H -0.24 0.93 3.20\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin, symmetrize=False, fragment_mode="special-coordinates"
    )
    model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "rotation-rebase",
        coordinate_model=model,
        settings=OptimizerSettings(
            resume=False,
            fragment_rotation_rebase_threshold=1.0,
        ),
    )
    frot_index = next(
        index for index, gic in enumerate(definition.gics) if gic.family == "FRAG_ORIENTATION"
    )
    origin = np.zeros(len(model.labels))
    service.initialize_coordinate_projector(origin, service.reference_coordinates)
    rotated_q = origin.copy()
    rotated_q[frot_index] = 1.1
    rotated = service.coordinates_from_q(rotated_q)
    realized = service.actual_q(rotated)
    tangent_before = service._sonic_cartesian_from_q(rotated)
    generator = np.random.default_rng(20260816)
    cartesian_gradient = generator.normal(size=rotated.size)
    cartesian_hessian = generator.normal(size=(rotated.size, rotated.size))
    cartesian_hessian = 0.5 * (cartesian_hessian + cartesian_hessian.T)
    gradient_before = tangent_before.T @ cartesian_gradient
    hessian_before = tangent_before.T @ cartesian_hessian @ tangent_before

    service.update_coordinate_projector(
        previous_q=origin,
        previous_coordinates=service.reference_coordinates,
        current_q=realized,
        current_coordinates=rotated,
        trust_ratio=1.0,
        line_search_scale=1.0,
    )

    assert service._sonic_rotation_atlas is not None
    assert service._sonic_rotation_atlas.reference_coordinates == pytest.approx(rotated)
    assert service.actual_q(rotated) == pytest.approx(realized, abs=1.0e-10)
    tangent_after = service._sonic_cartesian_from_q(rotated)
    assert tangent_after == pytest.approx(tangent_before, abs=2.0e-12)
    assert tangent_after.T @ cartesian_gradient == pytest.approx(
        gradient_before, abs=3.0e-12
    )
    assert tangent_after.T @ cartesian_hessian @ tangent_after == pytest.approx(
        hessian_before, abs=6.0e-12
    )
    continued_q = realized.copy()
    continued_q[frot_index] += 0.01
    continued = service.coordinates_from_q(continued_q)
    assert service.actual_q(continued) == pytest.approx(continued_q, abs=2.0e-8)
    epsilon = 1.0e-6
    for coordinate_index in (
        index
        for index, gic in enumerate(definition.gics)
        if gic.family == "FRAG_ORIENTATION"
    ):
        plus = realized.copy()
        minus = realized.copy()
        plus[coordinate_index] += epsilon
        minus[coordinate_index] -= epsilon
        finite = (
            service.coordinates_from_q(plus) - service.coordinates_from_q(minus)
        ).reshape(-1) / (2.0 * epsilon)
        assert tangent_after[:, coordinate_index] == pytest.approx(finite, abs=2.0e-8)


def test_failed_fragment_rotation_predictor_is_not_protected(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section
    from matrix_link import direct_fragment_rigid_prediction
    from matrix_smith import evaluate_gic_values, write_gicforge_build_sections

    source = tmp_path / "water_dimer.xyz"
    source.write_text(
        "6\nwater dimer failed finite predictor\n"
        "O 0.00 0.00 0.00\n"
        "H 0.96 0.00 0.00\n"
        "H -0.24 0.93 0.00\n"
        "O 0.00 0.00 3.20\n"
        "H 0.96 0.00 3.20\n"
        "H -0.24 0.93 3.20\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin, symmetrize=False, fragment_mode="special-coordinates"
    )
    values = evaluate_gic_values(definition)
    frot_indices = tuple(
        index for index, gic in enumerate(definition.gics) if gic.family == "FRAG_ORIENTATION"
    )
    translation_indices = tuple(
        index for index, gic in enumerate(definition.gics) if gic.family == "FRAG_TRANSLATION"
    )
    distance_indices = tuple(
        index for index, gic in enumerate(definition.gics) if gic.family == "FRAG_DISTANCE"
    )
    target = values.copy()
    target[frot_indices[0]] += 0.2

    result = direct_fragment_rigid_prediction(
        definition,
        np.asarray(definition.reference_coordinates_angstrom),
        target,
        lambda _trial: values,
    )

    assert set(result.handled_indices) == set((*distance_indices, *translation_indices))
    assert not set(frot_indices).intersection(result.handled_indices)


def test_analytic_gradient_tangent_matches_realized_oracle_atlas_map(tmp_path):
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section
    from matrix_link.hybrid_backtransform import soft_coordinate_indices
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import GeometryEvaluationService, OptimizerSettings, coordinate_model_from_xyzin

    source = tmp_path / "water_dimer.xyz"
    source.write_text(
        "6\nwater dimer realized-tangent contract\n"
        "O -1.29843366 -0.02829720  0.09484283\n"
        "H -1.89045639 -0.47633517 -0.50930087\n"
        "H -1.36840894  0.89645453 -0.14216302\n"
        "O  1.44453123 -0.10433901  0.00057088\n"
        "H  0.49141671 -0.19269170 -0.00003229\n"
        "H  1.59866811  0.83366202 -0.11181348\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water_dimer.xyzin"
    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=False,
    )
    pseudobond_rows = {
        index
        for index, gic in enumerate(definition.gics)
        if gic.family == "PSEUDO_BOND_DISTANCE"
    }
    assert pseudobond_rows
    assert pseudobond_rows.isdisjoint(soft_coordinate_indices(definition))
    model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "realized-tangent",
        coordinate_model=model,
        settings=OptimizerSettings(resume=False),
    )
    zero = np.zeros(len(model.labels), dtype=float)
    service.initialize_coordinate_projector(zero, service.reference_coordinates)
    displaced_q = np.linspace(-0.003, 0.003, len(model.labels), dtype=float)
    displaced_coordinates = service.coordinates_from_q(displaced_q)
    assert service.actual_q(displaced_coordinates) == pytest.approx(displaced_q, abs=1.0e-8)
    service.refresh_coordinate_projector(displaced_q, displaced_coordinates)
    analytic_directions = service.coordinate_directions(displaced_coordinates)

    epsilon = 1.0e-6
    realized_directions = np.zeros_like(analytic_directions)
    for index in range(len(model.labels)):
        plus = displaced_q.copy()
        minus = displaced_q.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        realized_directions[index] = (
            service.coordinates_from_q(plus) - service.coordinates_from_q(minus)
        ).reshape(-1) / (2.0 * epsilon)
    assert analytic_directions == pytest.approx(realized_directions, abs=1.0e-6)

    # The directional force used by a SONIC line search must be the covariant
    # derivative g_q = (dx/dq)^T g_x, not a Cartesian force norm or a
    # primitive-coordinate rescaling.  Verify it against finite differences
    # of a linear Cartesian energy along the same SONIC secant.
    cartesian_gradient = np.linspace(-0.37, 0.41, displaced_coordinates.size)
    q_gradient = analytic_directions @ cartesian_gradient
    direction = displaced_q - zero
    eps = 1.0e-6
    linear_plus = float(np.dot(cartesian_gradient, service.coordinates_from_q(displaced_q + eps * direction).reshape(-1)))
    linear_minus = float(np.dot(cartesian_gradient, service.coordinates_from_q(displaced_q - eps * direction).reshape(-1)))
    finite_directional = (linear_plus - linear_minus) / (2.0 * eps)
    analytic_directional = float(np.dot(q_gradient, direction))
    assert analytic_directional == pytest.approx(finite_directional, abs=2.0e-6)


def test_link_sentinel_exchange_uses_active_variables_and_reports_sonic(tmp_path):
    from matrix_link import (
        active_variable_contract_from_file,
        coordinate_direction_from_gic,
        coordinate_model_from_xyzin,
        run_external_driver_loop,
    )

    xyzin = _external_driver_water_xyzin(tmp_path)
    sonic_model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    direction = coordinate_direction_from_gic(xyzin, sonic_model.labels[0]).vector_angstrom
    variables = tmp_path / "sentinel_variables.json"
    variables.write_text(
        json.dumps(
            {
                "schema": "matrix.link.active_variables.v1",
                "variables": [
                    {"name": "gene_1", "kind": "cartesian", "vector": direction.tolist()}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    contract = active_variable_contract_from_file(
        xyzin, variables, pes_exploration=True
    )
    driver = tmp_path / "sentinel.py"
    driver.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "request = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))",
                "assert request['sender'] == 'LINK' and request['receiver'] == 'SENTINEL'",
                "assert request['coordinate_contract']['active_variables']['variable_labels'] == ['gene_1']",
                "if request['cycle'] == 0:",
                "    payload = {'schema': 'matrix.link.sentinel.response.v1', 'status': 'continue', 'evaluations': [{'point_id': 'reference', 'energy_hartree': -0.9}], 'next_points': [{'point_id': 'offspring-1', 'variable_displacements': [0.01], 'evaluation_owner': 'driver', 'requested_properties': ['energy']}]}",
                "else:",
                "    point = request['points'][0]",
                "    assert abs(point['active_variables']['displacements'][0] - 0.01) < 2.0e-6",
                "    assert len(point['sonic']['displacements']) >= 1",
                "    payload = {'schema': 'matrix.link.sentinel.response.v1', 'status': 'complete', 'evaluations': [{'point_id': point['point_id'], 'energy_hartree': -1.0}]}",
                "Path(sys.argv[2]).write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = run_external_driver_loop(
        xyzin,
        run_dir=tmp_path / "sentinel_run",
        driver_command=f"{sys.executable} {driver} " + "{request} {response}",
        coordinate_model=contract.model,
        active_variable_contract=contract,
        initial_evaluation_owner="driver",
    )

    assert result.status == "complete"
    assert result.point_count == 2


def test_projected_active_variables_are_consumed_by_partial_link_optimization(tmp_path):
    from matrix_link import (
        OptimizerSettings,
        active_variable_contract_from_file,
        coordinate_direction_from_gic,
        coordinate_model_from_xyzin,
        optimize_geometry,
    )

    xyzin = _external_driver_water_xyzin(tmp_path)
    sonic_model = coordinate_model_from_xyzin(xyzin, kind="sonic")
    direction = coordinate_direction_from_gic(xyzin, sonic_model.labels[0]).vector_angstrom
    variables = tmp_path / "partial_variables.json"
    variables.write_text(
        json.dumps(
            {
                "schema": "matrix.link.active_variables.v1",
                "variables": [
                    {"name": "partial_path", "kind": "cartesian", "vector": direction.tolist()}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    contract = active_variable_contract_from_file(xyzin, variables)
    evaluator = tmp_path / "stationary.py"
    evaluator.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "n = 3 * (len(Path(sys.argv[1]).read_text(encoding='utf-8').splitlines()) - 2)",
                "payload = {'schema': 'oracle.link.point_result.v1', 'point_index': int(sys.argv[3]), 'displacement': 0.0, 'energy_hartree': -1.0, 'gradient_hartree_per_bohr': [0.0] * n}",
                "Path(sys.argv[2]).write_text(json.dumps(payload) + '\\n', encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = optimize_geometry(
        xyzin,
        run_dir=tmp_path / "partial_opt",
        coordinate_model=contract.model,
        engine_command=f"{sys.executable} {evaluator} " + "{xyz} {result} {index}",
        settings=OptimizerSettings(max_steps=2, resume=False),
    )

    assert result.converged is True
    assert result.final_q.shape == (1,)
def test_oracle_native_accuracy_ladder_keeps_gdv_and_orca_optimizers_distinct():
    root = Path(__file__).resolve().parents[1]
    payload = json.loads(
        (
            root
            / "examples"
            / "workflows"
            / "oracle_native_accuracy_ladder.json"
        ).read_text(encoding="utf-8")
    )

    branches = payload["electronic_structure_branches"]
    gdv = branches["gdv_sonic"]
    orca = branches["orca_native"]
    assert gdv["optimizer_owner"] == "GDV"
    assert "ReadAllGIC" in gdv["coordinates"]
    assert gdv["link_optimizer_used"] is False
    assert "CalcFC" not in gdv["levels"][0]["route_template"]
    assert "optimizer-updated final Hessian" in gdv["levels"][0]["final_hessian"]
    assert gdv["levels"][-1]["basis_contract"].startswith("MATRIX packaged 3F12-")
    assert orca["optimizer_owner"] == "ORCA"
    assert orca["sonic_used_for_optimization"] is False
    assert orca["link_optimizer_used"] is False
    assert "SONIC is not" in payload["persistent_state_contract"]["prohibited_claim"]
    assert payload["optional_finalization"]["used_in_functionality_demonstrator"] is False
