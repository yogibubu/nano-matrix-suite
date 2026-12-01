from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from matrix_core import (
    CALCULATION_AUTHORIZATION_BUNDLE_ENV,
    CalculationResources,
    authorize_calculation_launch,
    build_calculation_launch_plan,
    write_calculation_authorization_bundle,
)
from matrix_core.cli import main
from matrix_core.entrypoints import matrix_command
from matrix_chem.geometry_io import GeometryParseError
from matrix_oracle.qm_jobs import OracleQMJobsController
from matrix_pyscf import (
    hessian_input_from_pyscf_output,
    pyscf_job_status,
    read_pyscf_output_geometry,
    read_pyscf_point_result,
    run_pyscf_job,
    summarize_pyscf_output,
    write_pyscf_point_input,
    write_pyscf_hessian_input,
)
from matrix_qm import (
    HessianInput,
    cartesian_hessian_section_from_hessian_input,
    hessian_input_from_engine,
    read_cartesian_hessian_section,
    write_cartesian_hessian_section,
)
from matrix_qm.hessians import _normalized_engine
from matrix_xtb import (
    hessian_input_from_xtb_files,
    read_xtb_output_geometry,
    read_xtb_point_result,
    run_xtb_job,
    summarize_xtb_output,
    write_xtb_point_input,
    xtb_job_status,
)


def test_xtb_writer_summary_and_point_gradient(tmp_path):
    geometry = write_xtb_point_input(
        tmp_path / "xtb.xyz",
        ("H", "H"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
    )
    output = tmp_path / "xtb.out"
    output.write_text(
        "net charge 0\n"
        "unpaired electrons 0\n"
        "| TOTAL ENERGY -1.000000000000 Eh |\n"
        "| GRADIENT NORM 0.010000000000 Eh/a0 |\n"
        "| HOMO-LUMO GAP 12.500000000000 eV |\n"
        "*** GEOMETRY OPTIMIZATION CONVERGED AFTER 7 ITERATIONS ***\n"
        "normal termination of xtb\n",
        encoding="utf-8",
    )
    (tmp_path / "gradient").write_text(
        "$grad\n"
        " cycle = 1 SCF energy = -1.0\n"
        " 0.0 0.0 0.0 h\n"
        " 0.0 0.0 1.0 h\n"
        " 0.0 0.0 0.1\n"
        " 0.0 0.0 -0.1\n"
        "$end\n",
        encoding="utf-8",
    )

    summary = summarize_xtb_output(output, geometry=geometry)
    point = read_xtb_point_result(output, geometry=geometry)

    assert summary.geometry.atoms == ("H", "H")
    assert summary.final_energy_hartree == pytest.approx(-1.0)
    assert summary.gradient_norm_hartree_per_bohr == pytest.approx(0.01)
    assert summary.homo_lumo_gap_ev == pytest.approx(12.5)
    assert summary.optimization_steps == 7
    assert summary.normal_termination is True
    assert read_xtb_output_geometry(output, geometry=geometry).natoms == 2
    assert point.gradient_hartree_per_bohr == pytest.approx([0.0, 0.0, 0.1, 0.0, 0.0, -0.1])


def test_xtb_point_result_allows_explicit_energy_only_read(tmp_path):
    geometry = write_xtb_point_input(
        tmp_path / "xtb.xyz",
        ("H",),
        np.zeros((1, 3)),
    )
    output = tmp_path / "xtb.out"
    output.write_text(
        "| TOTAL ENERGY -0.500000000000 Eh |\nnormal termination of xtb\n",
        encoding="utf-8",
    )

    point = read_xtb_point_result(
        output,
        geometry=geometry,
        require_gradient=False,
    )

    assert point.energy_hartree == pytest.approx(-0.5)
    assert point.gradient_hartree_per_bohr is None


def test_xtb_native_hessian_bundle_parser(tmp_path):
    (tmp_path / "xtbopt.xyz").write_text(
        "1\noptimized\nH 0.0 0.0 0.25\n",
        encoding="utf-8",
    )
    expected = np.asarray(
        [[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]],
        dtype=float,
    )
    (tmp_path / "hessian").write_text(
        "$hessian\n"
        " 1.0 0.1 0.2\n"
        " 0.1 2.0 0.3\n"
        " 0.2 0.3 3.0\n",
        encoding="utf-8",
    )
    (tmp_path / "vibspectrum").write_text(
        "$vibrational spectrum\n"
        "# mode symmetry wave number IR intensity selection rules\n"
        " 1 -0.00 0.0 -\n"
        "$end\n",
        encoding="utf-8",
    )

    data = hessian_input_from_xtb_files(tmp_path, method="GFN2-xTB", version="test")

    assert data.source == "xtb-native-hessian"
    assert data.atomic_numbers.tolist() == [1]
    assert data.masses_amu.tolist() == pytest.approx([1.0079])
    assert data.cartesian_coordinates_bohr[0, 2] == pytest.approx(0.472431532)
    np.testing.assert_allclose(data.cartesian_hessian, expected)
    assert data.harmonic_frequencies_cm.tolist() == []
    assert data.provenance["EXPECTED_MODE_COUNT"] == "0"


def test_xtb_hessian_parser_recovers_method_from_gfnff_command_line(tmp_path):
    (tmp_path / "molecule.xyz").write_text(
        "1\nxtb: 6.7.1\nH 0.0 0.0 0.25\n",
        encoding="utf-8",
    )
    (tmp_path / "hessian").write_text(
        "$hessian\n 1.0 0.0 0.0\n 0.0 2.0 0.0\n 0.0 0.0 3.0\n",
        encoding="utf-8",
    )
    (tmp_path / "vibspectrum").write_text(
        "$vibrational spectrum\n 1 -0.00 0.0 -\n$end\n",
        encoding="utf-8",
    )
    (tmp_path / "xtb.out").write_text(
        "xtb version 6.7.1\n"
        "  program call               : xtb molecule.xyz --gfnff --hess\n",
        encoding="utf-8",
    )

    data = hessian_input_from_xtb_files(tmp_path)

    assert data.provenance["PROGRAM_VERSION"] == "6.7.1"
    assert data.provenance["METHOD"] == "GFN-FF"


def test_real_versioned_xtb_fixture_and_cartesian_hessian_provenance(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "xtb" / "h2o_gfn2_xtb_6.7.1"

    data = hessian_input_from_xtb_files(
        fixture, output=fixture / "xtb_provenance.txt"
    )

    assert data.cartesian_hessian.shape == (9, 9)
    assert data.harmonic_frequencies_cm.tolist() == pytest.approx([1539.27, 3643.59, 3651.89])
    assert data.provenance["PROGRAM_VERSION"] == "6.7.1"
    assert data.provenance["METHOD"] == "GFN2-xTB"
    assert data.provenance["EXPECTED_MODE_COUNT"] == "3"
    assert data.provenance["LINEAR"] == "false"
    assert data.provenance["HESSIAN_SHA256"] == (
        "2d465b9814f7ba737fa8249aadd604687d6cd48b89e904d3a53656708664a7d4"
    )
    assert data.provenance["GEOMETRY_SHA256"] == (
        "ae290ffb7df98b77289cc7b386669d8e6dfd5cf2402149db8a43e7474b99cd5a"
    )
    assert data.provenance["FREQUENCIES_SHA256"] == (
        "482331c54809f291dd90d9721e35ba6aeb48d141497b290fbd2b970c47ba7b53"
    )

    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text("#MATRIX\n", encoding="utf-8")
    write_cartesian_hessian_section(
        xyzin,
        cartesian_hessian_section_from_hessian_input(data),
    )
    restored = read_cartesian_hessian_section(xyzin)
    assert restored.provenance == {
        "PROVENANCE_SCHEMA": "matrix.qm.hessian_provenance.v1",
        **data.provenance,
    }


def test_qm_dispatch_is_the_single_gf_hessian_contract():
    from matrix_gf import HessianInput as GFHessianInput

    fixture = Path(__file__).parent / "fixtures" / "xtb" / "h2o_gfn2_xtb_6.7.1"
    data = hessian_input_from_engine(
        "xtb", fixture, output=fixture / "xtb_provenance.txt"
    )

    assert GFHessianInput is HessianInput
    assert isinstance(data, HessianInput)
    assert data.source == "xtb-native-hessian"
    assert data.cartesian_hessian.shape == (9, 9)
    np.testing.assert_allclose(data.cartesian_hessian, data.cartesian_hessian.T)


@pytest.mark.parametrize("engine", ("g16", "gdv"))
def test_gaussian_family_hessian_aliases_use_canonical_dispatch(engine):
    assert _normalized_engine(engine) == "gaussian"


def test_xtb_mode_count_rejects_linear_3n_minus_5_mismatch(tmp_path):
    (tmp_path / "xtbopt.xyz").write_text(
        "2\nxtb: 6.7.1\nH 0 0 -0.37\nH 0 0 0.37\n",
        encoding="utf-8",
    )
    (tmp_path / "hessian").write_text(
        "$hessian\n" + " ".join(str(value) for value in np.eye(6).reshape(-1)) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "vibspectrum").write_text(
        "$vibrational spectrum\n1 1000.0 1.0 YES\n2 1200.0 1.0 YES\n$end\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"expected 1 \(3N-5\)"):
        hessian_input_from_xtb_files(tmp_path, method="GFN2-xTB")


def test_xtb_hessian_parser_rejects_geometry_dimension_mismatch(tmp_path):
    (tmp_path / "geometry.xyz").write_text(
        "1\ngeometry\nH 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    (tmp_path / "hessian").write_text("$hessian\n1.0 0.0\n0.0 1.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected 9"):
        hessian_input_from_xtb_files(
            tmp_path / "hessian",
            geometry=tmp_path / "geometry.xyz",
        )


def test_pyscf_writer_and_structured_output_parser(tmp_path):
    script = write_pyscf_point_input(
        tmp_path / "pyscf_job.py",
        ("H", "H"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
        method="HF",
        basis="sto-3g",
    )
    assert "matrix.pyscf.result.v1" in script.read_text(encoding="utf-8")
    payload = {
        "schema": "matrix.pyscf.result.v1",
        "atoms": ["H", "H"],
        "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        "charge": 0,
        "multiplicity": 1,
        "method": "HF",
        "basis": "sto-3g",
        "energy_hartree": -1.116759307396,
        "gradient_hartree_per_bohr": [[0.0, 0.0, -0.02768], [0.0, 0.0, 0.02768]],
        "converged": True,
    }
    output = tmp_path / "pyscf.out"
    output.write_text(
        "MATRIX_PYSCF_RESULT " + json.dumps(payload) + "\nMATRIX PYSCF TERMINATED NORMALLY\n",
        encoding="utf-8",
    )

    summary = summarize_pyscf_output(output)
    point = read_pyscf_point_result(output)

    assert summary.final_energy_hartree == pytest.approx(-1.116759307396)
    assert summary.method == "HF"
    assert summary.basis == "sto-3g"
    assert summary.normal_termination is True
    assert read_pyscf_output_geometry(output).atoms == ("H", "H")
    assert point.gradient_hartree_per_bohr.shape == (6,)
    assert point.normal_termination is True


def test_pyscf_writer_uses_shared_explicit_d3bj_atm_contract(tmp_path):
    script = write_pyscf_point_input(
        tmp_path / "pbe0_d3bj.py",
        ("O", "H", "H"),
        np.asarray(
            [[0.0, 0.0, 0.11779], [0.0, 0.755453, -0.471161], [0.0, -0.755453, -0.471161]]
        ),
        method="PBE0",
        basis="def2-SVP",
        dispersion_contract="pbe0-d3bj-atm-v1",
    )

    source = script.read_text(encoding="utf-8")
    assert "import dftd3.pyscf as d3disp" in source
    assert "dispersion = json.loads" in source
    assert '\\"contract_id\\": \\"pbe0-d3bj-atm-v1\\"' in source
    assert '\\"version\\": \\"d3bj\\"' in source
    assert '\\"atm\\": true' in source
    assert '\\"s8\\": 1.2177' in source
    assert "d3disp.d3_energy" in source
    assert "pyscf.dispersion" not in source


def test_pyscf_writer_uses_explicit_roks_reference_for_open_shell_dft(tmp_path):
    script = write_pyscf_point_input(
        tmp_path / "roks_pbe0_d3bj.py",
        ("O", "H"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]),
        method="PBE0",
        reference="ROKS",
        basis="def2-SVP",
        charge=0,
        multiplicity=2,
        dispersion_contract="pbe0-d3bj-atm-v1",
    )

    source = script.read_text(encoding="utf-8")
    assert 'reference = "ROKS"' in source
    assert "mf = dft.ROKS(mol)" in source
    assert '"reference": reference' in source
    assert "d3disp.d3_energy" in source


def test_pyscf_writer_rejects_restricted_closed_reference_for_doublet(tmp_path):
    with pytest.raises(GeometryParseError, match="RKS requires multiplicity 1"):
        write_pyscf_point_input(
            tmp_path / "invalid_rks.py",
            ("O", "H"),
            np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]),
            method="PBE0",
            reference="RKS",
            basis="def2-SVP",
            multiplicity=2,
        )


def test_pyscf_hessian_writer_parser_and_mode_validation(tmp_path):
    script = write_pyscf_hessian_input(
        tmp_path / "h2_job.py",
        ("H", "H"),
        np.asarray([[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]]),
        method="HF",
        basis="sto-3g",
    )
    source = script.read_text(encoding="utf-8")
    assert "matrix.pyscf.hessian_result.v1" in source
    assert "hessian_antisymmetry_max" in source
    assert "0.5 * (hessian_matrix_raw + hessian_matrix_raw.T)" in source
    assert "thermo.harmonic_analysis" in source
    assert "matrix_pyscf.population" not in source
    payload = {
        "schema": "matrix.pyscf.hessian_result.v1",
        "pyscf_version": "2.13.1",
        "atoms": ["H", "H"],
        "coordinates_angstrom": [[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]],
        "charge": 0,
        "multiplicity": 1,
        "method": "HF",
        "basis": "sto-3g",
        "energy_hartree": -1.1,
        "gradient_hartree_per_bohr": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "hessian_hartree_per_bohr2": np.eye(6).tolist(),
        "harmonic_frequencies_cm": [4400.0],
        "converged": True,
    }
    output = tmp_path / "h2.out"
    output.write_text(
        "MATRIX_PYSCF_RESULT " + json.dumps(payload) + "\nMATRIX PYSCF TERMINATED NORMALLY\n",
        encoding="utf-8",
    )

    data = hessian_input_from_pyscf_output(output, input_path=script)

    assert data.harmonic_frequencies_cm.tolist() == [4400.0]
    assert data.provenance["PROGRAM"] == "PySCF"
    assert data.provenance["EXPECTED_MODE_COUNT"] == "1"
    assert data.provenance["LINEAR"] == "true"
    assert len(data.provenance["OUTPUT_SHA256"]) == 64
    assert len(data.provenance["INPUT_SHA256"]) == 64

    payload["harmonic_frequencies_cm"] = [4400.0, 4500.0]
    output.write_text("MATRIX_PYSCF_RESULT " + json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"expected 1 \(3N-5\)"):
        hessian_input_from_pyscf_output(output)


def test_pyscf_hessian_population_enrichment_is_explicit(tmp_path):
    script = write_pyscf_hessian_input(
        tmp_path / "h2_population.py",
        ("H", "H"),
        np.asarray([[0.0, 0.0, -0.37], [0.0, 0.0, 0.37]]),
        include_population=True,
    )

    assert "from matrix_pyscf.population import" in script.read_text(encoding="utf-8")


def test_xtb_and_pyscf_launchers_and_cli(tmp_path, capsys, monkeypatch):
    workflow_input = tmp_path / "authorized-workflow.in"
    workflow_input.write_text("xTB and PySCF launcher integration test\n", encoding="utf-8")
    resources = CalculationResources(
        process_count=1,
        threads_per_process=1,
        memory_per_job_gb=1.0,
    )
    parent_plan = build_calculation_launch_plan(
        backend="launcher-integration-test",
        input_path=workflow_input,
        command=("matrix-launcher-integration-test", str(workflow_input)),
        resources=resources,
    )
    parent_authorization = authorize_calculation_launch(
        parent_plan,
        approved_plan_sha256=parent_plan.sha256,
        authorized_by="pytest",
    )
    authorization_bundle = write_calculation_authorization_bundle(
        tmp_path / "calculation-authorization.json",
        parent_plan,
        parent_authorization,
    )
    monkeypatch.setenv(
        CALCULATION_AUTHORIZATION_BUNDLE_ENV,
        str(authorization_bundle),
    )

    xtb_dir = tmp_path / "xtb"
    xtb_dir.mkdir()
    write_xtb_point_input(xtb_dir / "xtb.xyz", ("H",), np.zeros((1, 3)))
    xtb_executable = _fake_executable(
        tmp_path / "fake_xtb.sh",
        "printf '| TOTAL ENERGY -0.5 Eh |\\nnormal termination of xtb\\n'\n",
    )
    xtb_run = run_xtb_job(xtb_dir, executable=str(xtb_executable))
    assert xtb_run.success is True
    assert xtb_job_status(xtb_dir).status == "completed"
    assert main(["xtb", "summary", str(xtb_run.output_path)]) == 0
    assert "final_energy_hartree: -0.5" in capsys.readouterr().out

    pyscf_dir = tmp_path / "pyscf"
    pyscf_dir.mkdir()
    (pyscf_dir / "pyscf_job.py").write_text("print('test')\n", encoding="utf-8")
    pyscf_executable = _fake_executable(
        tmp_path / "fake_pyscf.sh",
        "printf 'converged SCF energy = -1.0\\nMATRIX PYSCF TERMINATED NORMALLY\\n'\n",
    )
    pyscf_run = run_pyscf_job(pyscf_dir, executable=str(pyscf_executable))
    assert pyscf_run.success is True
    assert pyscf_job_status(pyscf_dir).status == "completed"
    assert main(["pyscf", "summary", str(pyscf_run.output_path)]) == 0
    assert "final_energy_hartree: -1" in capsys.readouterr().out


def test_qm_jobs_controller_exposes_xtb_and_pyscf_launchers(tmp_path):
    controller = OracleQMJobsController(tmp_path / "molecule.xyzin")

    xtb = controller.xtb_run_command(
        tmp_path / "xtb",
        executable="xtb",
        input_path="xtb.xyz",
        extra_args=("--grad",),
    )
    pyscf = controller.pyscf_status_command(
        tmp_path / "pyscf",
        output_path="pyscf_job.out",
    )

    prefix = matrix_command()
    assert xtb.argv[: len(prefix) + 1] == (*prefix, "xtb")
    assert "--extra-arg" in xtb.argv
    assert pyscf.argv[: len(prefix) + 1] == (*prefix, "pyscf")
    assert "--output" in pyscf.argv


def _fake_executable(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path
