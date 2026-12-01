from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
ORACLE_SMOKE = ROOT / "tests" / "fixtures" / "qm_real" / "oracle_smoke"


def test_gaussian_cartesian_hessian_parser_stops_after_complete_matrix():
    from matrix_gaussian.parsers import _parse_cartesian_hessian_block

    hessian = _parse_cartesian_hessian_block(
        [
            "                 1             2             3",
            "      1  1.000000D+00",
            "      2  1.000000D-01  2.000000D+00",
            "      3  2.000000D-01  3.000000D-01  3.000000D+00",
            # A later numerical table must not be mistaken for another block.
            "                 1             2             3",
            "      1  9.900000D+01  9.900000D+01  9.900000D+01",
            "      2  9.900000D+01  9.900000D+01  9.900000D+01",
            "      3  9.900000D+01  9.900000D+01  9.900000D+01",
        ],
        size=3,
    )

    np.testing.assert_allclose(
        hessian,
        [[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]],
    )


def test_oracle_smoke_outputs_parse_for_all_remote_engines():
    from matrix_cfour import read_cfour_point_result
    from matrix_gaussian import summarize_gaussian_log
    from matrix_molpro import summarize_molpro_output
    from matrix_mrcc import summarize_mrcc_output
    from matrix_orca import summarize_orca_output

    gdv = summarize_gaussian_log(ORACLE_SMOKE / "gdv32_h2.log")
    g16 = summarize_gaussian_log(ORACLE_SMOKE / "g16_h2.log")
    orca = summarize_orca_output(ORACLE_SMOKE / "orca_h2.out")
    molpro = summarize_molpro_output(ORACLE_SMOKE / "molpro_h2.out")
    mrcc = summarize_mrcc_output(ORACLE_SMOKE / "mrcc_h2.out")
    cfour = read_cfour_point_result(
        ORACLE_SMOKE / "cfour_h2.GRD",
        output=ORACLE_SMOKE / "cfour_h2.out",
    )

    assert gdv.normal_termination is True
    assert g16.normal_termination is True
    assert gdv.scf_energies_hartree[-1] == g16.scf_energies_hartree[-1]
    assert orca.normal_termination is True
    assert orca.final_energy_hartree == pytest.approx(g16.scf_energies_hartree[-1], abs=1.0e-8)
    assert molpro.geometry.natoms == 2
    assert mrcc.geometry.natoms == 2
    assert cfour.normal_termination is True
    assert cfour.energy_hartree == pytest.approx(g16.scf_energies_hartree[-1], abs=1.0e-6)
    assert cfour.gradient_hartree_per_bohr.shape == (6,)


def test_molpro_output_hessian_parser_reads_labelled_force_constants(tmp_path):
    from matrix_molpro import hessian_input_from_molpro_output

    output = tmp_path / "molpro.out"
    output.write_text(
        """
 ATOMIC COORDINATES

 NR  ATOM    CHARGE       X              Y              Z

   1  H       1.00    0.000000000    0.000000000    0.000000000

 Force Constants (Second Derivatives of the Energy) in [a.u.]
                             HX1         HY1         HZ1
           HX1           1.0000000
           HY1           0.1000000   2.0000000
           HZ1           0.2000000   0.3000000   3.0000000

     Vibration        Wavenumber
         1              100.00
         2              200.00
         3              300.00
""",
        encoding="utf-8",
    )
    data = hessian_input_from_molpro_output(output)
    assert data.source == "molpro-output"
    assert data.atomic_numbers.tolist() == [1]
    np.testing.assert_allclose(
        data.cartesian_hessian,
        [[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]],
    )
    assert data.harmonic_frequencies_cm.tolist() == [100.0, 200.0, 300.0]


def test_cfour_fcmfinal_and_grd_parser_reads_cartesian_hessian(tmp_path):
    from matrix_cfour import hessian_input_from_cfour_files

    (tmp_path / "FCMFINAL").write_text(
        "1 3\n"
        "1.0 0.1 0.2\n"
        "0.1 2.0 0.3\n"
        "0.2 0.3 3.0\n",
        encoding="utf-8",
    )
    (tmp_path / "GRD").write_text(
        "1 0.0\n"
        "1.0 0.0 0.0 0.0\n"
        "1.0 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    (tmp_path / "cfour.out").write_text(
        """
   Vibrational frequencies after rotational projection  of
   Cartesian force constants:
            1             100.0000
            2             200.0000
            3             300.0000
""",
        encoding="utf-8",
    )
    data = hessian_input_from_cfour_files(
        tmp_path / "FCMFINAL",
        grd=tmp_path / "GRD",
        output=tmp_path / "cfour.out",
    )
    assert data.source == "cfour-fcmfinal"
    assert data.atomic_numbers.tolist() == [1]
    np.testing.assert_allclose(
        data.cartesian_hessian,
        [[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]],
    )
    assert data.harmonic_frequencies_cm.tolist() == [100.0, 200.0, 300.0]


def test_cfour_point_parser_reads_real_grd_gradient_rows(tmp_path):
    from matrix_cfour import read_cfour_point_result

    (tmp_path / "GRD").write_text(
        "3        0.0000000000\n"
        "8.0000000000 0.0 0.0 0.0\n"
        "1.0000000000 0.0 0.0 1.0\n"
        "1.0000000000 0.0 1.0 0.0\n"
        "8.0000000000 0.008 -0.011 0.000\n"
        "1.0000000000 -0.009 0.008 0.000\n"
        "1.0000000000 0.001 0.002 0.000\n",
        encoding="utf-8",
    )
    (tmp_path / "cfour.out").write_text(
        "The final electronic energy is       -76.009154868194258 a.u.\n",
        encoding="utf-8",
    )

    result = read_cfour_point_result(tmp_path / "GRD", output=tmp_path / "cfour.out")

    assert result.energy_hartree == -76.009154868194258
    assert result.gradient_hartree_per_bohr.tolist() == [
        0.008,
        -0.011,
        0.0,
        -0.009,
        0.008,
        0.0,
        0.001,
        0.002,
        0.0,
    ]


def test_molpro_point_parser_ignores_orbital_count_lines_before_gradient(tmp_path):
    from matrix_molpro import read_molpro_point_result

    output = tmp_path / "molpro.out"
    output.write_text(
        """
 SETTING HFENERGY =       -74.945880760859
 PROGRAM * ALASKA (Gradient of the energy)     Author: R. Lindh

 Number of closed-shell orbitals:  5 (  3  1  1 )
 Number of occupied orbitals:      5 (  3  1  1 )

 SCF GRADIENT FOR STATE 1.1

 Atom          dE/dx               dE/dy               dE/dz

   1         0.000000000         0.000000000         0.161599051
   2        -0.072231862         0.000000000        -0.080799525
   3         0.072231862         0.000000000        -0.080799525

 Molpro calculation terminated
""",
        encoding="utf-8",
    )

    result = read_molpro_point_result(output)

    assert result.energy_hartree == -74.945880760859
    assert result.gradient_hartree_per_bohr.tolist() == [
        0.0,
        0.0,
        0.161599051,
        -0.072231862,
        0.0,
        -0.080799525,
        0.072231862,
        0.0,
        -0.080799525,
    ]


def test_molpro_delta_ccsdt_hf_parser_returns_energy_and_gradient_difference(tmp_path):
    from matrix_molpro import read_molpro_point_result

    output = tmp_path / "molpro.out"
    output.write_text(
        """
 MATRIX LINK DELTA-CCSD(T)-HF point
 SETTING EHF_DZ = -76.000000000000
 PROGRAM * ALASKA (Gradient of the energy)
 SCF GRADIENT FOR STATE 1.1
 Atom          dE/dx               dE/dy               dE/dz
   1         0.000000000         0.010000000         0.000000000
   2         0.020000000        -0.005000000         0.000000000
   3        -0.020000000        -0.005000000         0.000000000
 SETTING ECC_DZ = -76.200000000000
 PROGRAM * ALASKA (Gradient of the energy)
 CCSD(T) GRADIENT FOR STATE 1.1
 Atom          dE/dx               dE/dy               dE/dz
   1         0.000000000         0.016000000         0.000000000
   2         0.023000000        -0.008000000         0.000000000
   3        -0.023000000        -0.008000000         0.000000000
 EDELTA_DZ = -0.200000000000 AU
 Molpro calculation terminated
""",
        encoding="utf-8",
    )

    result = read_molpro_point_result(output)

    assert result.energy_hartree == -0.2
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, [
        0.0,
        0.006,
        0.0,
        0.003,
        -0.003,
        0.0,
        -0.003,
        -0.003,
        0.0,
    ], atol=1.0e-15)


def test_molpro_delta_pno_ccsdt_hf_parser_returns_correlation_energy(tmp_path):
    from matrix_molpro import read_molpro_point_result

    output = tmp_path / "molpro.out"
    output.write_text(
        """
 MATRIX LINK DELTA-PNO-LCCSD(T)-HF point
 SETTING EHF_DZ = -76.000000000000
 SETTING EPNO_DZ = -76.201234567890
 SETTING EDELTA_PNO_DZ = -0.201234567890
 Molpro calculation terminated
""",
        encoding="utf-8",
    )

    result = read_molpro_point_result(output, require_gradient=False)

    assert result.energy_hartree == pytest.approx(-0.201234567890)


def test_molpro_delta_pno_ccsdt_hf_parser_prefers_full_precision_components(tmp_path):
    from matrix_molpro import read_molpro_point_result

    output = tmp_path / "molpro.out"
    output.write_text(
        """
 MATRIX LINK DELTA-PNO-LCCSD(T)-HF point
 !RHF STATE 1.1 Energy               -183.749727387745
 !PNO-LCCSD(T) total energy          -184.406454108501
 EDELTA_PNO_DZ = -0.65672672 AU
 Molpro calculation terminated
""",
        encoding="utf-8",
    )

    result = read_molpro_point_result(output, require_gradient=False)

    assert result.energy_hartree == pytest.approx(-0.656726720756, abs=1.0e-13)


def test_molpro_point_input_suppresses_machine_precision_geometry_jitter(tmp_path):
    from matrix_molpro import write_molpro_point_input

    first = write_molpro_point_input(
        tmp_path / "first.com",
        ("N", "N", "O"),
        (
            (1.1977111134640799, 0.0, 0.0),
            (0.07233733746938469, 0.0, 0.0),
            (-1.1119631709334645, 0.0, 0.0),
        ),
        gradient=False,
    )
    second = write_molpro_point_input(
        tmp_path / "second.com",
        ("N", "N", "O"),
        (
            (1.1977111134640801, 0.0, 0.0),
            (0.07233733746938460, 0.0, 0.0),
            (-1.1119631709334643, 0.0, 0.0),
        ),
        gradient=False,
    )

    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


def test_molpro_delta_pno_ccsdt_mp2_parser_uses_the_pno_mp2_byproduct(tmp_path):
    from matrix_molpro import read_molpro_point_result

    output = tmp_path / "molpro.out"
    output.write_text(
        """
 MATRIX LINK DELTA-PNO-LCCSD(T)-MP2 point
 !PNO-LMP2 total energy               -76.318549857643
 !PNO-LCCSD(T) total energy           -76.332334259131
 Molpro calculation terminated
""",
        encoding="utf-8",
    )

    result = read_molpro_point_result(output, require_gradient=False)

    assert result.energy_hartree == pytest.approx(-0.013784401488)


def test_mrcc_output_with_molden_reconstructs_projected_hessian(tmp_path):
    from matrix_gf import mass_weighted_cartesian_hessian
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
    from matrix_mrcc import hessian_input_from_mrcc_output, summarize_mrcc_output

    output = tmp_path / "mrcc.out"
    output.write_text(
        """
 MRCC program system
 Charge of the system: 0
 Spin multiplicity: 1
 Cartesian coordinates in standard orientation [bohr]
   1  H     0.0000000000    1.4323367285   -0.8851281431
   2  O     0.0000000000    0.0000000000    0.2212819826
   3  H     0.0000000000   -1.4323367285   -0.8851281431
""",
        encoding="utf-8",
    )
    (tmp_path / "MOLDEN").write_text(
        """
[Molden Format]
[FREQ]
     2170.0439048199
     4140.0014020652
     4391.0664824509
[FR-NORM-COORD]
vibration       1
        0.0000000000        0.4480188553        0.5449050031
        0.0000000000        0.0000000000       -0.6290944785
        0.0000000000       -0.4480188553        0.5449050031
vibration       2
        0.0000000000       -0.5702926550        0.4187352675
        0.0000000000        0.0000000000        0.8059798786
        0.0000000000        0.5702926550        0.4187352675
vibration       3
       -0.5405205978        0.0000000000        0.0000000000
        0.6443461900        0.0000000000        0.0000000000
       -0.5405205978        0.0000000000        0.0000000000
""",
        encoding="utf-8",
    )

    summary = summarize_mrcc_output(output)
    data = hessian_input_from_mrcc_output(output)

    assert summary.frequencies_cm == (2170.0439048199, 4140.0014020652, 4391.0664824509)
    assert data.source == "mrcc-output"
    assert data.atomic_numbers.tolist() == [1, 8, 1]
    assert data.cartesian_hessian.shape == (9, 9)
    mass_weighted = mass_weighted_cartesian_hessian(data.cartesian_hessian, data.masses_amu)
    eigenvalues = np.linalg.eigvalsh((mass_weighted + mass_weighted.T) * 0.5)
    frequencies = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * HESSIAN_EIGENVALUE_TO_CM
    np.testing.assert_allclose(
        frequencies[frequencies > 100.0],
        [2170.0439048199, 4140.0014020652, 4391.0664824509],
        atol=1.0e-5,
    )


def test_external_point_adapters_write_inputs_and_read_gradients(tmp_path):
    from matrix_cfour import read_cfour_point_result, write_cfour_point_input
    from matrix_molpro import read_molpro_point_result, write_molpro_point_input
    from matrix_mrcc import read_mrcc_point_result, write_mrcc_point_input
    from matrix_orca import read_orca_point_result, write_orca_point_input

    atoms = ("O", "H")
    coords = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.95]], dtype=float)

    orca_input = write_orca_point_input(
        tmp_path / "orca.inp",
        atoms,
        coords,
        processors=8,
        memory_gb=32,
        restart_orbitals="central_reference.gbw",
        restart_projection="CMatrix",
        scf_convergence={
            "energy_tolerance": 1.0e-10,
            "orbital_gradient_tolerance": 1.0e-7,
            "diis_error_tolerance": 1.0e-8,
        },
    )
    orca_text = orca_input.read_text(encoding="utf-8")
    assert "%pal nprocs 8 end" in orca_text
    assert "%maxcore 4096" in orca_text
    assert 'MOInp "central_reference.gbw"' in orca_text
    assert "GuessMode CMatrix" in orca_text
    assert orca_text.count("%scf") == 1
    assert "TolE 1e-10" in orca_text
    assert "TolG 1e-07" in orca_text
    assert "TolErr 1e-08" in orca_text
    (tmp_path / "orca.out").write_text("ORCA TERMINATED NORMALLY\n", encoding="utf-8")
    (tmp_path / "orca.engrad").write_text(
        """
# The number of atoms
2
# The current total energy in Eh
-74.9
# The current gradient in Eh/bohr
0.1
0.2
0.3
0.4
0.5
0.6
# The atomic numbers and current coordinates
""",
        encoding="utf-8",
    )
    orca = read_orca_point_result(tmp_path / "orca.out")

    molpro_input = write_molpro_point_input(tmp_path / "molpro.com", atoms, coords)
    (tmp_path / "molpro.out").write_text(
        """
 SETTING HFENERGY =       -74.8
 Cartesian gradient
  1 O   0.01  0.02  0.03
  2 H   0.04  0.05  0.06
 Molpro calculation terminated
""",
        encoding="utf-8",
    )
    molpro = read_molpro_point_result(tmp_path / "molpro.out")

    mrcc_input = write_mrcc_point_input(tmp_path / "MINP", atoms, coords)
    (tmp_path / "mrcc.out").write_text(
        """
 FINAL ENERGY: -74.7
 Cartesian gradient
  1 O   0.001  0.002  0.003
  2 H   0.004  0.005  0.006
 Normal termination
""",
        encoding="utf-8",
    )
    mrcc = read_mrcc_point_result(tmp_path / "mrcc.out")

    cfour_input = write_cfour_point_input(
        tmp_path / "ZMAT",
        atoms,
        coords,
        basis="jun-cc-pVTZ",
        route="FROZEN_CORE=ON",
        special_basis=True,
    )
    (tmp_path / "GRD").write_text(
        "2 -74.6\n"
        "8 0.0 0.0 0.0\n"
        "1 0.0 0.0 1.7952069\n"
        "0.0001 0.0002 0.0003\n"
        "0.0004 0.0005 0.0006\n",
        encoding="utf-8",
    )
    cfour = read_cfour_point_result(tmp_path / "GRD")

    assert "EnGrad" in orca_input.read_text(encoding="utf-8")
    assert "forces" in molpro_input.read_text(encoding="utf-8")
    assert "dens=2" in mrcc_input.read_text(encoding="utf-8")
    cfour_text = cfour_input.read_text(encoding="utf-8")
    assert "DERIV_LEVEL=FIRST" in cfour_text
    assert "FROZEN_CORE=ON" in cfour_text
    assert "BASIS=SPECIAL" in cfour_text
    assert "O:jun-cc-pVTZ" in cfour_text
    assert "MULTIPLICITY" not in cfour_text
    assert cfour_text.endswith("\n\n")
    assert orca.energy_hartree == -74.9
    assert molpro.gradient_hartree_per_bohr.tolist() == [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    assert mrcc.gradient_hartree_per_bohr.tolist() == [
        0.001,
        0.002,
        0.003,
        0.004,
        0.005,
        0.006,
    ]
    assert cfour.energy_hartree == -74.6
    assert cfour.gradient_hartree_per_bohr.tolist() == [
        0.0001,
        0.0002,
        0.0003,
        0.0004,
        0.0005,
        0.0006,
    ]
