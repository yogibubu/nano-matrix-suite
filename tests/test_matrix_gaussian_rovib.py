from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_gaussian import (
    GaussianSemiDiagonalCubicRovibData,
    compute_deltabvib_from_semidiagonal_cubic_data,
    compute_deltavib_from_alpha,
    parse_gaussian_rovib_log,
    promote_gaussian_rovib_to_xyzin,
    read_gaussian_semidiagonal_cubic_rovib,
    semidiagonal_cubic_cm,
    probe_gaussian_one_mode,
    write_gaussian_one_mode_json,
)
from matrix_qm import read_semidiagonal_cubic_section
from matrix_gaussian.semidiagonal import _unique_mode_labels
from matrix_rovib import (
    DeltaBVibAlphaRow,
    read_deltabvib_section,
    read_rotational_section,
    read_vibrational_section,
)

ROOT = Path(__file__).resolve().parents[1]
SEMIDIAGONAL_FIXTURES = ROOT / "tests" / "fixtures" / "gaussian_rovib" / "semidiagonal_cubic"


def test_rovib_compatibility_facade_is_explicit() -> None:
    import matrix_gaussian.rovib as rovib

    assert len(rovib.__all__) == len(set(rovib.__all__))
    assert all(hasattr(rovib, name) for name in rovib.__all__)
    assert {
        "SemiDiagonalDeltaBVibResult",
        "read_gaussian_semidiagonal_cubic_rovib",
        "read_gaussian_vibrot_diagnostics",
        "semidiagonal_cubic_cm",
        "semidiagonal_data_from_cartesian_cubic",
        "semidiagonal_data_from_parent_normal_cubic",
    } <= set(rovib.__all__)


def _write_xyzin(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "2",
                "h2",
                "H 0 0 0",
                "H 0 0 0.74",
                "",
                "#BASIC",
                "T_K = 298.15",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _gaussian_rovib_log() -> str:
    return (
        "Full point group                 C2V     NOp   4\n"
        " T =  298.15 K; Pressure =  1.00000 Atm.\n"
        "Harmonic frequencies (cm**-1)\n"
        " -------------------\n"
        " Frequencies --  -50.0000  1000.0000\n"
        " IR Inten    --    1.5000     2.5000\n"
        "Total Anharmonic X Matrix (in cm^-1)\n"
        "      1       2\n"
        "  1  -10.0000   0.5000\n"
        "  2    0.5000 -20.0000\n"
        "\n"
        "Vibro-Rot alpha Matrix (in MHz)\n"
        "       Q(  1)      2.0000      4.0000      6.0000\n"
        "       Q(  2)     10.0000     20.0000     30.0000\n"
        "\n"
        "Rotational Constants (in MHz)\n"
        "Ae=  100.000     A00=  111.000     A0=  110.000\n"
        "Be=  200.000     B00=  222.000     B0=  220.000\n"
        "Ce=  300.000     C00=  333.000     C0=  330.000\n"
        "Dipole moment (Debye):\n"
        "      1.1000000      2.2000000      3.3000000  Tot=      4.1158231\n"
        "Normal termination of Gaussian 16\n"
    )


def test_public_one_mode_probe_aligns_didq_and_writes_json(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import matrix_gaussian.one_mode as module

    masses = np.array([16.0, 1.0, 1.0])
    coords = np.array([[0.0, 0.0, 0.0], [0.8, 0.6, 0.0], [-0.8, 0.6, 0.0]])
    modes = np.array(
        [
            [[0.0, 0.2, 0.0], [0.1, -0.4, 0.0], [-0.1, -0.4, 0.0]],
            [[0.0, 0.0, 0.2], [0.0, 0.0, -0.4], [0.0, 0.0, -0.4]],
            [[0.0, 0.1, 0.0], [-0.3, -0.1, 0.0], [0.3, -0.1, 0.0]],
        ]
    )
    center = np.average(coords, axis=0, weights=masses)
    shifted = coords - center
    _moments, axes = np.linalg.eigh(module._inertia_tensor(masses, shifted))
    aligned_coords = shifted @ axes
    aligned_modes = modes @ axes
    didq = module._didq_modes(masses, aligned_coords, aligned_modes)
    tensors = np.zeros((3, 3, 3))
    for mode_index in range(3):
        for value, (i, j) in zip(didq[:, mode_index], module._COMPONENTS):
            tensors[i, j, mode_index] = tensors[j, i, mode_index] = value
    diagnostic = GaussianSemiDiagonalCubicRovibData(
        natoms=3, nvib=3, linear=False, frequencies_cm1=(100.0, 200.0, 300.0),
        frequency_order=(1, 2, 3), inertia_tensor_au=((1, 0, 0), (0, 2, 0), (0, 0, 3)),
        beq_MHz=(1, 1, 1),
        inertia_derivatives_amu_sqrt_ang=tuple(
            tuple(tuple(float(x) for x in tensors[i, j]) for j in range(3)) for i in range(3)
        ),
        coriolis={axis: ((0.0, 0.0, 0.0),) * 3 for axis in ("x", "y", "z")},
        cubic_f3ijj_mw=((0.0, 0.0, 0.0),) * 3,
    )
    fdata = SimpleNamespace(
        masses_amu=masses, cartesian_coordinates_bohr=coords / 0.529177210903,
        cartesian_hessian_lower=np.zeros(45),
    )
    monkeypatch.setattr(module, "read_gaussian_vibrot_diagnostics", lambda _path: diagnostic)
    monkeypatch.setattr(module, "read_gaussian_fchk", lambda _path: fdata)
    monkeypatch.setattr(module, "modes_from_hessian", lambda *_a, **_k: (np.array([100.0, 200.0, 300.0]), modes))
    monkeypatch.setattr(module, "semidiagonal_cubic_cm", lambda _data: {(0, 0, 0): 12.0})

    result = probe_gaussian_one_mode(tmp_path / "x.log", tmp_path / "x.fchk", mode=1, nq=11, axis="A")
    output = write_gaussian_one_mode_json(tmp_path / "probe.json", result)

    assert result.alignment.didq_rms < 1.0e-8
    assert np.linalg.norm(np.asarray(result.didq_gaussian) - result.didq_finite_difference) < 1.0e-8
    assert result.cubic_cm1 == 12.0
    assert result.variational_average_MHz is not None
    assert '"gaussian_mode": 1' in output.read_text(encoding="utf-8")


def test_parse_gaussian_rovib_log_builds_oracle_sections(tmp_path):
    log = tmp_path / "job.log"
    log.write_text(_gaussian_rovib_log(), encoding="utf-8")

    data = parse_gaussian_rovib_log(log)

    assert data.vibrational is not None
    assert data.vibrational.frequencies_cm1 == (-50.0, 1000.0)
    assert data.vibrational.ir_intensities_km_mol == (1.5, 2.5)
    assert data.vibrational.chi_cm1 == ((1, 1, -10.0), (2, 1, 0.5), (2, 2, -20.0))
    assert data.deltabvib is not None
    assert data.deltabvib.source == "gaussian-rotational-constants"
    assert data.deltabvib.delta_A_MHz == 11.0
    assert data.deltabvib.delta_B_MHz == 22.0
    assert data.deltabvib.delta_C_MHz == 33.0
    assert len(data.deltabvib.alpha_rows_MHz) == 2
    assert data.rotational is not None
    assert data.rotational.point_group == "C2V"
    assert data.rotational.temperature_K == 298.15
    assert data.rotational.A_MHz == 110.0
    assert data.rotational.dipole_debye == (1.1, 2.2, 3.3)
    assert data.rotational.delta_vib_MHz == (11.0, 22.0, 33.0)


def test_promote_gaussian_rovib_to_xyzin_writes_shared_sections(tmp_path):
    log = tmp_path / "job.log"
    xyzin = tmp_path / "molecule.xyzin"
    log.write_text(_gaussian_rovib_log(), encoding="utf-8")
    _write_xyzin(xyzin)

    result = promote_gaussian_rovib_to_xyzin(log, xyzin)
    vib = read_vibrational_section(xyzin)
    delta = read_deltabvib_section(xyzin)
    rot = read_rotational_section(xyzin)

    assert result.wrote_vibrational is True
    assert result.wrote_deltabvib is True
    assert result.wrote_rotational is True
    assert result.wrote_semidiagonal_cubic is False
    assert vib.nvib == 2
    assert delta.alpha_rows_MHz[0].mode == 1
    assert rot.A_MHz == 110.0
    assert rot.dipole_debye == (1.1, 2.2, 3.3)
    assert rot.delta_vib_MHz == (11.0, 22.0, 33.0)


def test_alpha_delta_fallback_respects_imaginary_and_excluded_modes():
    rows = (
        DeltaBVibAlphaRow(1, 2.0, 4.0, 6.0),
        DeltaBVibAlphaRow(2, 10.0, 20.0, 30.0),
        DeltaBVibAlphaRow(3, 100.0, 200.0, 300.0),
    )

    delta = compute_deltavib_from_alpha(
        rows,
        (-50.0, 1000.0, 1500.0),
        exclude_modes=(3,),
    )

    assert delta is not None
    assert np.allclose(delta, ((-2.0 + 10.0) / 2.0, (-4.0 + 20.0) / 2.0, (-6.0 + 30.0) / 2.0))

    assert compute_deltavib_from_alpha(rows, exclude_modes=(1, 2, 3)) == (0.0, 0.0, 0.0)


def test_anharmonic_x_matrix_handles_gaussian_column_blocks(tmp_path):
    log = tmp_path / "job.log"
    log.write_text(
        "\n".join(
            [
                "Harmonic frequencies (cm**-1)",
                " Frequencies --  100.0000  200.0000  300.0000",
                "Total Anharmonic X Matrix (in cm^-1)",
                "      1       2",
                "  1   -1.0000",
                "  2    0.2000  -2.0000",
                "  3    0.3000   0.4000",
                "      3",
                "  3   -3.0000",
                "Fundamental Bands",
            ]
        ),
        encoding="utf-8",
    )

    data = parse_gaussian_rovib_log(log)

    assert data.vibrational is not None
    assert data.vibrational.chi_cm1 == (
        (1, 1, -1.0),
        (2, 1, 0.2),
        (2, 2, -2.0),
        (3, 1, 0.3),
        (3, 2, 0.4),
        (3, 3, -3.0),
    )


def test_rovib_log_falls_back_to_rotational_constants_without_semidiagonal_data(tmp_path):
    log = tmp_path / "job.log"
    log.write_text(_gaussian_rovib_log(), encoding="utf-8")

    data = parse_gaussian_rovib_log(log)

    assert data.deltabvib is not None
    assert data.deltabvib.source == "gaussian-rotational-constants"
    assert np.allclose(
        (data.deltabvib.delta_A_MHz, data.deltabvib.delta_B_MHz, data.deltabvib.delta_C_MHz),
        (11.0, 22.0, 33.0),
    )


def test_strict_semidiagonal_reader_reports_missing_sections(tmp_path):
    log = tmp_path / "incomplete.log"
    log.write_text(
        "\n".join(
            [
                " NAtoms=    3 NActive=    3 NUniq=    3 SFac= 1.00D+00 NAtFMM=   60 NAOKFM=F Big=F",
                " Frequencies --  1000.0000  1500.0000  2000.0000",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="principal-axis inertia tensor"):
        read_gaussian_semidiagonal_cubic_rovib(log)


def test_gaussian_degenerate_mode_labels_expand_to_complete_permutation():
    assert _unique_mode_labels("(A) | 5a| 5b| 3| 2| 1| 4|", 6) == [5, 6, 3, 2, 1, 4]


def test_semidiagonal_cubic_vibrot_log_reproduces_legacy_h2co_dbvib():
    log = SEMIDIAGONAL_FIXTURES / "h2co.cubic.mp2.3f12m.log"

    data = read_gaussian_semidiagonal_cubic_rovib(log)
    result = compute_deltabvib_from_semidiagonal_cubic_data(data)
    parsed = parse_gaussian_rovib_log(log)

    assert data.nvib == 6
    assert np.allclose(
        result.beq_MHz,
        (34057.79984, 38656.12646, 286309.02433),
        atol=1.0e-4,
    )
    assert np.allclose(
        result.total_MHz,
        (-295.85159, -155.62523, -3110.09567),
        atol=1.0e-4,
    )
    assert parsed.deltabvib is not None
    assert parsed.deltabvib.source == "gaussian-semidiagonal-cubic-vibrot"
    assert np.allclose(
        (
            parsed.deltabvib.delta_A_MHz,
            parsed.deltabvib.delta_B_MHz,
            parsed.deltabvib.delta_C_MHz,
        ),
        result.total_MHz,
    )


def test_promote_semidiagonal_cubic_vibrot_log_writes_xyzin_section(tmp_path):
    log = SEMIDIAGONAL_FIXTURES / "h2co.cubic.mp2.3f12m.log"
    xyzin = tmp_path / "h2co.xyzin"
    xyzin.write_text("1\nh\nH 0 0 0\n", encoding="utf-8")

    result = promote_gaussian_rovib_to_xyzin(log, xyzin)
    section = read_semidiagonal_cubic_section(xyzin)

    assert result.wrote_semidiagonal_cubic is True
    assert len(section.harmonic_frequencies_cm) == 6
    assert section.frequency_order == (4, 6, 3, 2, 1, 5)
    assert section.cubic_f3ijj_mw.shape == (6, 6)
    assert section.cubic_cm
    assert section.deltabvib_total_MHz is not None


def test_semidiagonal_cubic_vibrot_log_exports_existing_anharmonic_input():
    log = SEMIDIAGONAL_FIXTURES / "h2co.cubic.mp2.3f12m.log"

    data = read_gaussian_semidiagonal_cubic_rovib(log)
    result = compute_deltabvib_from_semidiagonal_cubic_data(data)
    cubic = semidiagonal_cubic_cm(data)
    anharmonic = data.to_anharmonic_input()

    assert data.nvib == 6
    assert np.all(np.isfinite(result.total_MHz))
    assert cubic
    assert anharmonic.source == "gaussian-semidiagonal-cubic-vibrot"
    assert anharmonic.harmonic_frequencies_cm.shape == (6,)
    assert anharmonic.cubic_cm == cubic
    assert anharmonic.quartic_cm == {}


def test_linear_semidiagonal_delta_skips_zero_inertia_axis():
    data = GaussianSemiDiagonalCubicRovibData(
        natoms=2,
        nvib=1,
        linear=True,
        frequencies_cm1=(2000.0,),
        frequency_order=(1,),
        inertia_tensor_au=((0.0, 0.0, 0.0), (0.0, 12.0, 0.0), (0.0, 0.0, 12.0)),
        beq_MHz=(0.0, 10000.0, 10000.0),
        inertia_derivatives_amu_sqrt_ang=(
            ((0.0,), (0.0,), (0.0,)),
            ((0.0,), (0.1,), (0.0,)),
            ((0.0,), (0.0,), (0.1,)),
        ),
        coriolis={
            "x": ((0.0,),),
            "y": ((0.0,),),
            "z": ((0.0,),),
        },
        cubic_f3ijj_mw=((0.0,),),
    )

    result = compute_deltabvib_from_semidiagonal_cubic_data(data)

    assert result.total_MHz[0] == 0.0
    assert np.isfinite(result.total_MHz[1])
    assert np.isfinite(result.total_MHz[2])


def test_linear_hcn_semidiagonal_fixture_reproduces_delta_bvib():
    log = SEMIDIAGONAL_FIXTURES / "hcn.linear.b3lyp.631gd.log"

    data = read_gaussian_semidiagonal_cubic_rovib(log)
    result = compute_deltabvib_from_semidiagonal_cubic_data(data)

    assert data.linear is True
    assert data.nvib == 4
    assert data.frequency_order == (3, 4, 2, 1)
    assert np.allclose(
        result.total_MHz,
        (-2302.52984895, -2302.52984895, 0.0),
        atol=1.0e-6,
    )


@pytest.mark.parametrize("excluded,expected", [((1,), (5., 10., 15.)), ((2,), (-1., -2., -3.)), ((1, 2), (0., 0., 0.))])
def test_explicit_modes_override_printed_full_rotational_corrections(tmp_path, excluded, expected):
    log=tmp_path / "explicit_modes.log"
    log.write_text(_gaussian_rovib_log())
    data=parse_gaussian_rovib_log(log, exclude_modes=excluded)
    assert data.deltabvib.source == "gaussian-alpha"
    assert data.deltabvib.excluded_modes == excluded
    np.testing.assert_allclose((data.deltabvib.delta_A_MHz, data.deltabvib.delta_B_MHz, data.deltabvib.delta_C_MHz), expected)


def test_explicit_modes_require_resolved_contributions_when_totals_are_present(tmp_path):
    text=_gaussian_rovib_log()
    start=text.index("Vibro-Rot alpha Matrix")
    end=text.index("Rotational Constants", start)
    log=tmp_path / "totals_only.log"
    log.write_text(text[:start]+text[end:])
    data=parse_gaussian_rovib_log(log, exclude_modes=(1,))
    assert data.deltabvib is None or not data.deltabvib.available
