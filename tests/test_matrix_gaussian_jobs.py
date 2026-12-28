from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from matrix_gaussian import (
    GaussianInputError,
    GaussianRoutePolicyError,
    GaussianWriteError,
    anharmonic_input_from_gaussian_fchk,
    create_gaussian_route_override,
    ensure_gjf_input,
    gaussian_state_fingerprint_data,
    gaussian_state_reference_energy_hartree,
    gaussian_completion_message,
    gaussian_job_status,
    gaussian_input_routes,
    read_gaussian_point_result,
    read_gaussian_fchk_qff,
    read_gaussian_fchk_point_result,
    read_gaussian_fchk_geometry,
    read_gaussian_reduced_normal_qff,
    read_indexed_qff_text,
    prepare_gaussian_launch_plan,
    run_gaussian_job,
    select_latest_log,
    write_gaussian_point_input,
    write_gaussian_oniom_point_input,
    write_gaussian_qred_anharmonic_data,
    write_semidiagonal_cubic_vibrot_gaussian_input,
)
from matrix_core import CalculationLaunchError, CalculationResources, authorize_calculation_launch


ROOT = Path(__file__).resolve().parents[1]
FCHK = ROOT / "tests" / "fixtures" / "gf" / "h2o.fchk"


def test_read_gaussian_force_only_fchk_point_result(tmp_path):
    fchk = tmp_path / "force.fchk"
    fchk.write_text(
        """Force-only checkpoint
SP        RHF
Atomic numbers                             I   N=           2
           1           1
Current cartesian coordinates              R   N=           6
 0.00000000E+00 0.00000000E+00 0.00000000E+00 0.00000000E+00 0.00000000E+00
 1.40000000E+00
Total Energy                               R    -1.100000000000000E+00
Cartesian Gradient                         R   N=           6
 1.23456789E-04 0.00000000E+00 0.00000000E+00 -1.23456789E-04 0.00000000E+00
 0.00000000E+00
""",
        encoding="utf-8",
    )

    result = read_gaussian_fchk_point_result(fchk)

    np.testing.assert_array_equal(result.atomic_numbers, (1, 1))
    np.testing.assert_array_equal(
        result.cartesian_gradient_hartree_per_bohr,
        (1.23456789e-4, 0.0, 0.0, -1.23456789e-4, 0.0, 0.0),
    )
    assert result.total_energy_hartree == -1.1
    assert result.dipole_moment_au.size == 0
    with fchk.open("a") as stream:
        stream.write("Dipole Moment                              R   N=           3\n 1.20000000E-01 -2.00000000E-01 3.00000000E-02\n")
    with_dipole = read_gaussian_fchk_point_result(fchk)
    np.testing.assert_array_equal(with_dipole.dipole_moment_au, (.12, -.2, .03))


def _gaussian_launch_authorization(
    workdir,
    *,
    executable,
    input_path=None,
    route_overrides=(),
):
    resources = CalculationResources(
        process_count=1,
        threads_per_process=1,
        memory_per_job_gb=1.0,
    )
    plan = prepare_gaussian_launch_plan(
        workdir,
        executable=executable,
        input_path=input_path,
        resources=resources,
        route_overrides=route_overrides,
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
    )
    return resources, authorization


def test_gaussian_eom_state_manifold_uses_precise_eigenvalues_and_ccsd_reference(
    tmp_path,
):
    log = tmp_path / "eom-manifold.log"
    log.write_text(
        """ NBasis=    30
 SCF Done:  E(RHF) =  -190.7351057000 A.U.
 Final Eigenvalues for Irrep    1:
 Root       Hartree              eV                 nm
   1     0.101634233770     2.765608267585   448.307138698010
   2     0.214652682655     5.840996795957   212.265469835310

 Excitation energies and oscillator strengths:
 Excited State   1:      Singlet-?Sym    2.7656 eV  448.31 nm  f=0.0001
 Right Eigenvector
 Alpha Singles Amplitudes
     I    SymI    A    SymA    Value
    14      1    16      1   -0.634330
 Beta  Singles Amplitudes
     I    SymI    A    SymA    Value
    14      1    16      1   -0.634330
 Left  Eigenvector
 Alpha Singles Amplitudes
    14      1    16      1   -0.624625
 Total Energy, E(EOM-CCSD) =  -191.255551616
 Excited State   2:      Singlet-?Sym    5.8410 eV  212.27 nm  f=0.2871
 Right Eigenvector
 Alpha Singles Amplitudes
     I    SymI    A    SymA    Value
    15      1    16      1    0.645807
 Beta  Singles Amplitudes
     I    SymI    A    SymA    Value
    15      1    16      1    0.645807
 Left  Eigenvector
""",
        encoding="utf-8",
    )

    data = gaussian_state_fingerprint_data(log)

    assert data is not None
    state_ids, excitations, vectors, representation = data
    assert state_ids.tolist() == [1, 2]
    assert excitations.tolist() == pytest.approx([0.101634233770, 0.214652682655])
    assert representation == "gaussian-eom-ccsd-right-alpha-singles-v1"
    assert vectors[0, 14 * 30 + 16] == pytest.approx(-0.634330)
    assert vectors[1, 15 * 30 + 16] == pytest.approx(0.645807)
    assert np.count_nonzero(vectors) == 2
    assert gaussian_state_reference_energy_hartree(log) == pytest.approx(
        -191.357185849770
    )


def test_gaussian_td_state_manifold_keeps_scf_reference(tmp_path):
    log = tmp_path / "td-manifold.log"
    log.write_text(
        """ NBasis=    20
 SCF Done:  E(RB3LYP) =  -114.1250000000 A.U.
 Excited State   1:      Singlet-A1    3.0000 eV  413.28 nm  f=0.1000
      7 ->  9         0.650000
 Excited State   2:      Singlet-B2    4.0000 eV  309.96 nm  f=0.2000
      8 -> 10         0.620000
""",
        encoding="utf-8",
    )

    data = gaussian_state_fingerprint_data(log)

    assert data is not None
    state_ids, _excitations, vectors, representation = data
    assert state_ids.tolist() == [1, 2]
    assert representation == "gaussian-td-configurations-v1"
    assert np.count_nonzero(vectors) == 2
    assert gaussian_state_reference_energy_hartree(log) == pytest.approx(-114.125)


def test_gaussian_eom_state_manifold_fails_without_root_total_energy(tmp_path):
    log = tmp_path / "incomplete-eom-manifold.log"
    log.write_text(
        """ NBasis=    20
 EOM-CCSD transition properties
 Final Eigenvalues for Irrep    1:
 Root       Hartree              eV                 nm
   1     0.100000000000     2.721138624599   455.633525000000

 Excited State   1:      Singlet-?Sym    2.7211 eV  455.63 nm  f=0.0000
 Right Eigenvector
 Alpha Singles Amplitudes
     I    SymI    A    SymA    Value
     7      1     9      1    0.650000
 Beta  Singles Amplitudes
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no root-resolved total energy"):
        gaussian_state_fingerprint_data(log)


def test_matrix_gdv_launcher_uses_only_the_activated_release(tmp_path):
    import json
    qualified = tmp_path / "bin" / "gdv-enhanced"
    qualified.parent.mkdir()
    metadata = {"status": "INSTALLED", "source_commit": "4c93f36e47dd3fc6318767acb5dd08bfcb351723"}
    qualified.write_text("#!/usr/bin/env bash\nif [ \"$1\" = --installation ]; then\n"
                         + "printf '%s' '"+json.dumps(metadata)+"'\nelse\nprintf 'qualified' > \"$1\"\nfi\n")
    qualified.chmod(0o755)
    environment = {**os.environ, "HOME": str(tmp_path), "MATRIX_GDV_DIR": str(tmp_path / "stock")}
    output = tmp_path / "launcher.txt"
    subprocess.run([str(ROOT / "scripts" / "matrix-gdv"), str(output)],env=environment,check=True)
    assert output.read_text() == "qualified"
    qualified.write_text(qualified.read_text().replace(metadata["source_commit"], "stale-release"))
    output.unlink()
    result = subprocess.run([str(ROOT / "scripts" / "matrix-gdv"), str(output)],env=environment,capture_output=True,text=True)
    assert result.returncode != 0
    assert "differs from the activated" in result.stderr
    assert not output.exists()

def test_gaussian_reduced_qff_reverses_high_to_low_mode_numbering(tmp_path):
    log = tmp_path / "anharm.log"
    log.write_text(
        "QUADRATIC FORCE CONSTANTS IN NORMAL MODES\n"
        " 1 1 200.0 0 0\n 2 2 100.0 0 0\n"
        "CUBIC FORCE CONSTANTS IN NORMAL MODES\n"
        " 1 1 2 12.0 0 0\nNum. of 3rd derivatives\n"
        "QUARTIC FORCE CONSTANTS IN NORMAL MODES\n"
        " 2 2 2 1 24.0 0 0\nNum. of 4th derivatives\n",
        encoding="utf-8",
    )

    qff = read_gaussian_reduced_normal_qff(log)

    assert qff.harmonic_frequencies_cm == (100.0, 200.0)
    assert qff.cubic_cm == {(0, 1, 1): 12.0}
    assert qff.quartic_cm == {(0, 0, 0, 1): 24.0}


def test_gaussian_qred_writer_applies_gauge_and_reverses_symmetric_indices(tmp_path):
    target = write_gaussian_qred_anharmonic_data(
        tmp_path / "zaff.dat",
        {(0, 0, 1): 219474.6313705},
        {(0, 0, 1, 1): 2.0 * 219474.6313705},
        mode_signs=(1.0, -1.0),
    )
    text = target.read_text(encoding="utf-8")
    assert "       2       1       1  -1.0000000000D+00" in text
    assert "       2       2       1       1   2.0000000000D+00" in text


def _gaussian_executable() -> str | None:
    if os.environ.get("ORACLE_GAUSSIAN_EXE"):
        return os.environ["ORACLE_GAUSSIAN_EXE"]
    for name in ("g16", "gdv", "gaussian", "g09"):
        candidate = shutil.which(name)
        if candidate:
            return candidate
    return None


def test_ensure_gjf_input_prefers_existing_gjf(tmp_path):
    (tmp_path / "gauin").write_text("raw\n", encoding="utf-8")
    gjf = tmp_path / "gauin.gjf"
    gjf.write_text("gjf\n", encoding="utf-8")

    assert ensure_gjf_input(tmp_path) == gjf
    assert gjf.read_text(encoding="utf-8") == "gjf\n"


def test_ensure_gjf_input_copies_raw_gauin(tmp_path):
    (tmp_path / "gauin").write_text("raw\n", encoding="utf-8")

    assert ensure_gjf_input(tmp_path) == tmp_path / "gauin.gjf"
    assert (tmp_path / "gauin.gjf").read_text(encoding="utf-8") == "raw\n"


def test_ensure_gjf_input_requires_input(tmp_path):
    with pytest.raises(GaussianInputError):
        ensure_gjf_input(tmp_path)


def test_select_latest_log_uses_mtime_then_size(tmp_path):
    old_log = tmp_path / "gauin.log"
    new_log = tmp_path / "gauout.log"
    old_log.write_text("old\n", encoding="utf-8")
    new_log.write_text("newer\n", encoding="utf-8")
    os.utime(old_log, (1, 1))
    os.utime(new_log, (2, 2))

    assert select_latest_log(tmp_path) == new_log


def test_gaussian_status_and_completion_detect_normal_termination(tmp_path):
    (tmp_path / "gauin.log").write_text(
        "Normal termination of Gaussian 16\n",
        encoding="utf-8",
    )

    success, message = gaussian_completion_message(tmp_path, exit_code=0)
    status = gaussian_job_status(tmp_path)

    assert success
    assert message == "Gaussian completed successfully"
    assert status.status == "completed"
    assert status.normal_termination is True

    failed, failure_message = gaussian_completion_message(tmp_path, exit_code=1)
    assert failed is False
    assert "exit_code=1" in failure_message


def test_run_gaussian_job_uses_non_gui_backend(tmp_path):
    (tmp_path / "gauin").write_text("#p hf/sto-3g\n\njob\n\n0 1\nH 0 0 0\n\n", encoding="utf-8")
    executable = tmp_path / "fake_gaussian.sh"
    executable.write_text(
        "#!/bin/sh\n"
        'test -f "$1" || exit 9\n'
        "printf 'Normal termination of Gaussian 16\\n' > gauin.log\n"
        "exit 0\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    resources, authorization = _gaussian_launch_authorization(
        tmp_path,
        executable=str(executable),
    )

    result = run_gaussian_job(
        tmp_path,
        executable=str(executable),
        resources=resources,
        launch_authorization=authorization,
    )

    assert result.success is True
    assert result.exit_code == 0
    assert result.input_path == tmp_path / "gauin.gjf"
    assert (tmp_path / "gauin.log").exists()


def test_gaussian_launcher_fails_before_execution_without_authorization(tmp_path):
    (tmp_path / "gauin.gjf").write_text(
        "#p hf/sto-3g\n\njob\n\n0 1\nH 0 0 0\n\n",
        encoding="utf-8",
    )
    marker = tmp_path / "executed"
    executable = tmp_path / "must-not-run.sh"
    executable.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
    executable.chmod(0o755)

    with pytest.raises(CalculationLaunchError, match="authorization"):
        run_gaussian_job(
            tmp_path,
            executable=str(executable),
            resources=CalculationResources(1, 1, 1.0),
        )

    assert not marker.exists()


def test_gaussian_launcher_rejects_forbidden_route_before_execution(tmp_path):
    (tmp_path / "gauin.gjf").write_text(
        "#p hf/sto-3g NoSymm\n\njob\n\n0 1\nH 0 0 0\n\n",
        encoding="utf-8",
    )
    marker = tmp_path / "executed"
    executable = tmp_path / "must-not-run.sh"
    executable.write_text(
        f"#!/bin/sh\ntouch {marker}\nexit 0\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)

    with pytest.raises(GaussianRoutePolicyError, match="nosymm"):
        run_gaussian_job(tmp_path, executable=str(executable))

    assert not marker.exists()


def test_gaussian_launcher_accepts_only_exact_route_bound_override(tmp_path):
    route = "#p hf/sto-3g SCF=Tight"
    (tmp_path / "gauin.gjf").write_text(
        f"{route}\n\njob\n\n0 1\nH 0 0 0\n\n",
        encoding="utf-8",
    )
    executable = tmp_path / "fake-gaussian.sh"
    executable.write_text(
        "#!/bin/sh\nprintf 'Normal termination of Gaussian 16\\n' > gauin.log\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    override = create_gaussian_route_override(
        route,
        allow_tight=True,
        reason="explicit user-requested compatibility calculation",
    )
    resources, authorization = _gaussian_launch_authorization(
        tmp_path,
        executable=str(executable),
        route_overrides=(override,),
    )

    result = run_gaussian_job(
        tmp_path,
        executable=str(executable),
        route_overrides=(override,),
        resources=resources,
        launch_authorization=authorization,
    )

    assert result.success is True


def test_gaussian_launcher_rejects_stale_route_override(tmp_path):
    route = "#p hf/sto-3g SCF=Tight"
    (tmp_path / "gauin.gjf").write_text(
        f"{route} Force\n\njob\n\n0 1\nH 0 0 0\n\n",
        encoding="utf-8",
    )
    override = create_gaussian_route_override(
        route,
        allow_tight=True,
        reason="authorization for a different exact route",
    )

    with pytest.raises(GaussianRoutePolicyError, match="tight"):
        run_gaussian_job(
            tmp_path,
            executable=str(tmp_path / "missing-executable"),
            route_overrides=(override,),
        )


def test_gaussian_input_routes_include_every_link1_route(tmp_path):
    input_path = tmp_path / "multi.gjf"
    input_path.write_text(
        "%chk=a.chk\n#p hf/sto-3g\n  force\n\njob\n\n0 1\nH 0 0 0\n\n"
        "--Link1--\n%oldchk=a.chk\n#p hf/sto-3g geom=allcheck freq\n\n",
        encoding="utf-8",
    )

    assert gaussian_input_routes(input_path) == (
        "#p hf/sto-3g force",
        "#p hf/sto-3g geom=allcheck freq",
    )


def test_gaussian_point_result_parses_scf_and_force_field_logs(tmp_path):
    hf_log = tmp_path / "hf.log"
    hf_log.write_text(
        "\n".join(
            [
                " SCF Done:  E(RHF) =  -74.9625648250     A.U. after    8 cycles",
                " Center     Atomic                   Forces (Hartrees/Bohr)",
                " Number     Number              X              Y              Z",
                " -------------------------------------------------------------------",
                "      1        8           0.000000000   -0.058919480   -0.031276551",
                "      2        1           0.000000000    0.009956655    0.033659909",
                " -------------------------------------------------------------------",
                " Normal termination of Gaussian 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    uff_log = tmp_path / "uff.log"
    uff_log.write_text(
        "\n".join(
            [
                " UFF calculation of energy and first derivatives.",
                " Energy=    2.207140270E-03 NIter=   0.",
                " Center     Atomic                   Forces (Hartrees/Bohr)",
                " Number     Number              X              Y              Z",
                " -------------------------------------------------------------------",
                "      1        8           0.000000000   -0.036324376   -0.019366020",
                " -------------------------------------------------------------------",
                " Normal termination of Gaussian 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    hf = read_gaussian_point_result(hf_log)
    uff = read_gaussian_point_result(uff_log)

    assert hf.energy_hartree == pytest.approx(-74.9625648250)
    assert hf.gradient_hartree_per_bohr.tolist() == pytest.approx(
        [-0.0, 0.058919480, 0.031276551, -0.0, -0.009956655, -0.033659909]
    )
    assert uff.energy_hartree == pytest.approx(2.207140270e-03)
    assert uff.normal_termination is True


def test_gaussian_point_result_prefers_eom_ccsd_total_energy(tmp_path):
    log = tmp_path / "eom.log"
    log.write_text(
        "\n".join(
            [
                " SCF Done:  E(RHF) = -114.0000000000 A.U. after 8 cycles",
                " Total Energy, E(EOM-CCSD) = -113.750000000000",
                " Center     Atomic                   Forces (Hartrees/Bohr)",
                " Number     Number              X              Y              Z",
                " -------------------------------------------------------------------",
                "      1        6           0.100000000   0.200000000   0.300000000",
                " -------------------------------------------------------------------",
                " Normal termination of Gaussian 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    result = read_gaussian_point_result(log)
    assert result.energy_hartree == pytest.approx(-113.75)


def test_read_gaussian_energy_only_point_without_force_block(tmp_path):
    log = tmp_path / "energy.log"
    log.write_text(
        " SCF Done:  E(RHF) =  -75.123456789 A.U.\n Normal termination of Gaussian 16\n",
        encoding="utf-8",
    )

    result = read_gaussian_point_result(log, require_gradient=False)

    assert result.energy_hartree == pytest.approx(-75.123456789)
    assert result.gradient_hartree_per_bohr is None


def test_gaussian_energy_only_point_prefers_double_hybrid_excited_energy(tmp_path):
    log = tmp_path / "double_hybrid.log"
    log.write_text(
        "\n".join(
            [
                " SCF Done:  E(RrevDSD) =  -76.100000000 A.U.",
                " Total Energy, E(TD-HF/TD-DFT) =  -75.800000000",
                " Total Energy, E(CIS(D)) =  -75.920000000",
                " Normal termination of Gaussian 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = read_gaussian_point_result(log, require_gradient=False)

    assert result.energy_hartree == pytest.approx(-75.92)


def test_gaussian_energy_only_point_reads_ground_state_double_hybrid_energy(tmp_path):
    log = tmp_path / "double_hybrid_ground.log"
    log.write_text(
        "\n".join(
            [
                " SCF Done:  E(RrevDSDPBEP86D4) =  -113.950000000 A.U.",
                " E2(revDSDPBEP86D4) = -0.2151016358D+00 "
                "E(revDSDPBEP86D4) = -0.11433818696113D+03",
                " Normal termination of Gaussian 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = read_gaussian_point_result(log, require_gradient=False)

    assert result.energy_hartree == pytest.approx(-114.33818696113)


def test_write_gaussian_point_input_from_cartesian_arrays(tmp_path):
    from matrix_gaussian import create_gaussian_route_override

    route = "#p UFF Force SCF=Tight"
    path = write_gaussian_point_input(
        tmp_path / "point.gjf",
        ("O", "H"),
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]],
        route=route,
        title="point",
        route_override=create_gaussian_route_override(
            route,
            allow_tight=True,
            reason="exercise the explicitly authorized legacy route",
        ),
    )

    text = path.read_text(encoding="utf-8")
    assert "#p UFF Force SCF=Tight" in text
    assert (
        "O    0.0000000000000000  0.0000000000000000  0.0000000000000000"
        in text
    )


def test_gaussian_point_writer_rejects_forbidden_route_without_override(tmp_path):
    from matrix_gaussian import GaussianRoutePolicyError

    with pytest.raises(GaussianRoutePolicyError, match="nosymm"):
        write_gaussian_point_input(
            tmp_path / "forbidden-route.gjf",
            ("H",),
            [[0.0, 0.0, 0.0]],
            route="#p HF/STO-3G NoSymm",
        )


def test_gaussian_writer_forbids_calcfc_but_allows_calchffc(tmp_path):
    with pytest.raises(GaussianWriteError, match="CalcFC is forbidden"):
        write_gaussian_point_input(
            tmp_path / "forbidden.gjf",
            ("H",),
            [[0.0, 0.0, 0.0]],
            route="#p HF/STO-3G Opt=CalcFC",
            ensure_force=False,
        )

    path = write_gaussian_point_input(
        tmp_path / "allowed.gjf",
        ("H",),
        [[0.0, 0.0, 0.0]],
        route="#p HF/STO-3G Opt=CalcHFFC",
        ensure_force=False,
    )
    assert "CalcHFFC" in path.read_text(encoding="utf-8")


def test_gaussian_point_writer_strips_basis_exchange_header_and_blank_terminators(tmp_path):
    basis = tmp_path / "6-31+G.gbs"
    basis.write_text(
        "! Basis Set Exchange\n"
        "! Gaussian94\n"
        "\n"
        "\n"
        "H 0\n"
        "S 1 1.0\n"
        "  1.0 1.0\n"
        "****\n",
        encoding="utf-8",
    )
    path = write_gaussian_point_input(
        tmp_path / "point-gen.gjf",
        ("H",),
        [[0.0, 0.0, 0.0]],
        route="#p HF/Gen Force",
        basis_set_file=basis,
    )

    text = path.read_text(encoding="utf-8")
    assert "! Basis Set Exchange" not in text
    assert "\n\nH 0\nS 1 1.0\n" in text
    assert "\n\n\nH 0\n" not in text


def test_gaussian_point_writer_preserves_genecp_section_separator(tmp_path):
    basis = tmp_path / "3f12.gbs"
    basis.write_text(
        "! transport header\n"
        "\n"
        "-H 0\n"
        "S 1 1.0\n"
        "  1.0 1.0\n"
        "****\n"
        "\n"
        "-BR 0\n"
        "BR-ECP 4 10\n"
        "g potential\n"
        "  1\n"
        "2 1.0 0.0\n",
        encoding="utf-8",
    )
    path = write_gaussian_point_input(
        tmp_path / "point-genecp.gjf",
        ("H",),
        [[0.0, 0.0, 0.0]],
        route="#p HF Gen Pseudo=Read Force",
        basis_set_file=basis,
    )

    text = path.read_text(encoding="utf-8")
    assert "****\n\n-BR 0\nBR-ECP 4 10\n" in text


def test_write_gaussian_energy_only_point_does_not_add_force(tmp_path):
    path = write_gaussian_point_input(
        tmp_path / "energy.gjf",
        ("H", "H"),
        [[0.0, 0.0, 0.0], [0.75, 0.0, 0.0]],
        route="#p EOMCCSD=(NStates=2,Root=1)/cc-pVDZ",
        ensure_force=False,
    )

    route = path.read_text(encoding="utf-8").splitlines()[0]
    assert "EOMCCSD" in route
    assert "Force" not in route


def test_gaussian_oniom_point_writer_and_extrapolated_energy(tmp_path):
    path = write_gaussian_oniom_point_input(
        tmp_path / "oniom.gjf",
        ("O", "H", "O", "H"),
        [[0, 0, 0], [0, 0, 1], [0, 0, 3], [0, 0, 4]],
        high_atoms=(0, 1),
        route="#p ONIOM(B3LYP/6-31+G*:UFF) EmpiricalDispersion=GD3BJ Force",
    )
    text = path.read_text(encoding="utf-8")
    assert "O-O_3-0.0" in text
    assert text.count(" H\n") == 2
    assert text.count(" L\n") == 2

    log = tmp_path / "oniom.log"
    log.write_text(
        "\n".join(
            [
                " SCF Done:  E(RB3LYP) = -75.0 A.U. after 8 cycles",
                " ONIOM: extrapolated energy = -151.234567890123",
                " Center Atomic Forces (Hartrees/Bohr)",
                " 1 8 0.0 0.0 0.0",
                " Normal termination of Gaussian 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert read_gaussian_point_result(log).energy_hartree == pytest.approx(-151.234567890123)


def test_gaussian_point_reader_prefers_correlated_mp2_energy(tmp_path):
    log = tmp_path / "mp2-force.log"
    log.write_text(
        "\n".join(
            [
                " SCF Done:  E(RHF) = -270.111671721 A.U. after 8 cycles",
                " E2 = -0.1096800496D+01 EUMP2 = -0.27120847221726D+03",
                " Center Atomic Forces (Hartrees/Bohr)",
                " 1 8 0.0 0.0 0.0",
                " Normal termination of Gaussian 16",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = read_gaussian_point_result(log)

    assert result.energy_hartree == pytest.approx(-271.20847221726)


def test_gaussian_point_reader_prefers_ccsd_t_over_mp2_intermediate(tmp_path):
    log = tmp_path / "ccsd-t.log"
    log.write_text(
        "\n".join(
            [
                " SCF Done:  E(RHF) = -76.059370367 A.U. after 8 cycles",
                " E2 = -0.2661675127D+00 EUMP2 = -0.76325538636905D+02",
                " CCSD(T)= -0.76338831900D+02",
                " Normal termination of Gaussian DV",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = read_gaussian_point_result(log, require_gradient=False)

    assert result.energy_hartree == pytest.approx(-76.3388319)


def qualify_gaussian_uff_l0_hfsto3g_l1_scan_saves_cubic_derivatives(tmp_path):
    """Explicit licensed-backend qualification, kept outside deterministic pytest."""
    from matrix_gf import (
        force_constants_from_external_derivatives,
        semidiagonal_cubic_from_gradient_second_derivatives,
        write_semidiagonal_cubic_derivatives,
    )
    from matrix_link import (
        coordinate_direction_from_cartesian_vector,
        finite_difference_derivatives,
        prepare_coordinate_scan,
        read_finite_difference_derivatives,
        symmetric_displacements,
        write_finite_difference_derivatives,
    )

    executable = _gaussian_executable()
    if executable is None:
        raise RuntimeError("Gaussian executable not found")
    atoms = ("O", "H", "H")
    coords = np.asarray(
        [
            [0.000000, 0.000000, 0.000000],
            [0.000000, 0.000000, 0.960000],
            [0.000000, 0.920000, -0.240000],
        ],
        dtype=float,
    )
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.000000 0.000000 0.960000\n"
        "H 0.000000 0.920000 -0.240000\n",
        encoding="utf-8",
    )
    oh1 = np.zeros(9)
    oh1[5] = 1.0
    oh2 = np.zeros(9)
    oh2[7:9] = coords[2, 1:3] / np.linalg.norm(coords[2, 1:3])
    directions = (
        coordinate_direction_from_cartesian_vector(oh1, label="OH1"),
        coordinate_direction_from_cartesian_vector(oh2, label="OH2"),
    )
    displacements = symmetric_displacements(0.01, 1)

    uff_derivatives = []
    for index, direction in enumerate(directions):
        points = prepare_coordinate_scan(
            xyzin,
            direction,
            displacements,
            run_dir=tmp_path / "uff" / direction.label,
        )
        results = _run_gaussian_points(
            tmp_path / "uff" / direction.label,
            atoms,
            points,
            route="#p UFF Force",
            executable=executable,
        )
        derivatives = finite_difference_derivatives(
            results,
            coordinate_label=direction.label,
            max_order=2,
        )
        assert len(derivatives.gradient_derivatives_hartree_per_bohr) >= 1
        uff_derivatives.append(derivatives.gradient_derivatives_hartree_per_bohr[0])
        write_finite_difference_derivatives(tmp_path / f"uff_{index}.derivatives.json", derivatives)

    direction_matrix = np.vstack([item.vector_angstrom for item in directions])
    directions_bohr = direction_matrix / 0.52917721092
    low_columns = np.column_stack([directions_bohr @ grad for grad in uff_derivatives])
    low_force_constants = 0.5 * (low_columns + low_columns.T)
    assert np.all(np.diag(low_force_constants) > 0.0)

    hf_derivatives = []
    for index, direction in enumerate(directions):
        points = prepare_coordinate_scan(
            xyzin,
            direction,
            displacements,
            run_dir=tmp_path / "hf" / direction.label,
        )
        results = _run_gaussian_points(
            tmp_path / "hf" / direction.label,
            atoms,
            points,
            route="#p HF/STO-3G Force",
            executable=executable,
        )
        derivatives = finite_difference_derivatives(
            results,
            coordinate_label=direction.label,
            max_order=2,
        )
        path = write_finite_difference_derivatives(
            tmp_path / f"hf_{index}.derivatives.json",
            derivatives,
        )
        assert read_finite_difference_derivatives(path).coordinate_label == direction.label
        hf_derivatives.append(derivatives)

    acquired = force_constants_from_external_derivatives(
        low_force_constants,
        direction_matrix,
        energy_second_derivatives=np.asarray(
            [np.nan, hf_derivatives[1].energy_derivatives_hartree[1]]
        ),
        gradient_first_derivatives={
            0: hf_derivatives[0].gradient_derivatives_hartree_per_bohr[0],
        },
        basis="sonic",
    )
    cubic = semidiagonal_cubic_from_gradient_second_derivatives(
        direction_matrix,
        {0: hf_derivatives[0].gradient_derivatives_hartree_per_bohr[1]},
        basis="sonic",
    )
    cubic_path = write_semidiagonal_cubic_derivatives(tmp_path / "hf_cubic_fjii.json", cubic)

    assert np.all(np.isfinite(acquired.force_constants))
    assert acquired.acquired_off_diagonal_pairs == ((0, 1),)
    assert np.all(np.isfinite(cubic.cubic_fjii[:, 0]))
    assert "cubic_fjii" in cubic_path.read_text(encoding="utf-8")


def _run_gaussian_points(workdir, atoms, points, *, route: str, executable: str):
    from matrix_link import PointEvaluationResult, write_point_result

    results = []
    for point in points:
        point_dir = Path(workdir) / f"point_{point.index:04d}"
        input_path = write_gaussian_point_input(
            point_dir / "gauin.gjf",
            atoms,
            point.coordinates_angstrom,
            route=route,
            title=f"MATRIX point {point.index} {point.displacement:.8f}",
        )
        resources, authorization = _gaussian_launch_authorization(
            point_dir,
            executable=executable,
            input_path=input_path,
        )
        run = run_gaussian_job(
            point_dir,
            executable=executable,
            input_path=input_path,
            timeout=60,
            resources=resources,
            launch_authorization=authorization,
        )
        assert run.success, run.message
        parsed = read_gaussian_point_result(run.log_path)
        result = PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=parsed.energy_hartree,
            gradient_hartree_per_bohr=parsed.gradient_hartree_per_bohr,
            source=f"Gaussian {route}",
        )
        write_point_result(point_dir / "point.json", result)
        results.append(result)
    return tuple(results)


def test_matrix_gaussian_owns_fchk_qff_adapter():
    data = read_gaussian_fchk_qff(FCHK)
    anh = anharmonic_input_from_gaussian_fchk(FCHK)

    assert data.atomic_numbers.tolist() == [1, 8, 1]
    assert data.cartesian_hessian_lower.shape == (45,)
    assert np.allclose(anh.anharmonic_frequencies_cm[:3], [2123.50470, 4016.61987, 4266.73074])


def test_gaussian_fchk_geometry_reader_does_not_require_hessian_consumers():
    geometry = read_gaussian_fchk_geometry(FCHK)

    assert geometry.source_format == "gaussian_fchk"
    assert geometry.atoms == ("H", "O", "H")
    assert geometry.coordinates_angstrom.shape == (3, 3)


def test_indexed_qff_text_reader_lives_in_matrix_gaussian(tmp_path):
    qff_file = tmp_path / "field.qff"
    qff_file.write_text(
        "FREQ 1 100.0\nCUBIC 1 1 1 -2.0\nQUARTIC 1 1 1 1 4.0\n",
        encoding="utf-8",
    )

    qff = read_indexed_qff_text(qff_file)

    assert np.allclose(qff.harmonic_frequencies_cm, [100.0])
    assert qff.cubic_cm == {(0, 0, 0): -2.0}
    assert qff.quartic_cm == {(0, 0, 0, 0): 4.0}


def test_write_semidiagonal_cubic_vibrot_gaussian_input(tmp_path):
    target = tmp_path / "h2co.cubic.gjf"

    write_semidiagonal_cubic_vibrot_gaussian_input(
        target,
        oldchk="h2co.opt.chk",
        route="#p mp2/chkbasis",
    )

    text = target.read_text(encoding="utf-8")
    assert "%oldchk=h2co.opt.chk" in text
    assert "%chk=h2co.opt.harm.chk" in text
    assert "#p mp2/chkbasis sym=com geom=allcheck freq=vibrot" in text
    assert "--Link1--" in text
    assert "%oldchk=h2co.opt.harm.chk" in text
    assert "%chk=h2co.opt.cubic.chk" in text
    assert "#p mp2/chkbasis sym=com geom=allcheck freq=(numer,readharm,vibrot)" in text
    manifest = target.with_suffix(target.suffix + ".manifest.json")
    assert manifest.exists()
    assert "gaussian-semidiagonal-cubic-vibrot-input" in manifest.read_text(encoding="utf-8")
