from __future__ import annotations

import math

import pytest

from matrix_chem import Structure
from matrix_chem.rotational import rotational_info
from matrix_core import has_section, section_content
from matrix_rovib import (
    RotationalSection,
    VibrationalSection,
    analyze_rotational_state,
    direct_vibrational_dos_from_xyzin,
    resolved_rotational_constants_MHz,
    write_rotational_section,
    write_vibrational_section,
)
from matrix_rovib.wmsrot import WMSRotSimulationOptions, write_wmsrot_spectrum_outputs


@pytest.mark.parametrize(
    ("symbols", "coordinates", "expected", "rotor_type"),
    (
        (
            ("O", "H", "H"),
            ((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.2399872, 0.927297, 0.0)),
            (821740.3314497581, 437352.7122272910, 285435.9052421916),
            "asymmetric_prolate",
        ),
        (
            ("O", "C", "O"),
            ((0.0, 0.0, -1.16), (0.0, 0.0, 0.0), (0.0, 0.0, 1.16)),
            (11740.5731509982, 11740.5731509982, 0.0),
            "linear",
        ),
        (
            ("N", "H", "H", "H"),
            (
                (0.0, 0.0, 0.116489),
                (0.9377, 0.0, -0.27181),
                (-0.46885, 0.81207, -0.27181),
                (-0.46885, -0.81207, -0.27181),
            ),
            (296557.2263084434, 296556.0748951469, 190100.8464616463),
            "symmetric_oblate",
        ),
        (
            ("C", "H", "H", "H", "H"),
            (
                (0.0, 0.0, 0.0),
                (0.629118, 0.629118, 0.629118),
                (-0.629118, -0.629118, 0.629118),
                (-0.629118, 0.629118, -0.629118),
                (0.629118, -0.629118, -0.629118),
            ),
            (158371.7979442993, 158371.7979442993, 158371.7979442993),
            "spherical",
        ),
    ),
)
def test_rotational_constants_golden_geometries(symbols, coordinates, expected, rotor_type):
    result = rotational_info(Structure(list(symbols), list(coordinates)), isotopic=True)

    assert result["rotor_type"] == rotor_type
    assert (result["A"], result["B"], result["C"]) == pytest.approx(expected, rel=2.0e-12)


def test_equilibrium_ground_state_contract_prevents_double_vibrational_correction():
    explicit_ground = RotationalSection(
        A_MHz=1000.0,
        B_MHz=800.0,
        C_MHz=600.0,
        equilibrium_MHz=(1000.0, 800.0, 600.0),
        ground_state_MHz=(990.0, 792.0, 594.0),
        delta_vib_MHz=(-10.0, -8.0, -6.0),
        constant_kind="ground_state",
    )
    equilibrium = RotationalSection(
        A_MHz=1000.0,
        B_MHz=800.0,
        C_MHz=600.0,
        equilibrium_MHz=(1000.0, 800.0, 600.0),
        delta_vib_MHz=(-10.0, -8.0, -6.0),
        constant_kind="equilibrium",
    )

    assert resolved_rotational_constants_MHz(explicit_ground, state="ground_state") == (
        990.0,
        792.0,
        594.0,
    )
    assert resolved_rotational_constants_MHz(equilibrium, state="ground_state") == (
        990.0,
        792.0,
        594.0,
    )


def test_rotational_pipeline_writes_equilibrium_provenance_and_symmetry_number(tmp_path):
    xyzin = tmp_path / "water.xyzin"
    xyzin.write_text(
        "3\nwater\n"
        "O 0.0000000 0.0000000 0.0000000\n"
        "H 0.9572000 0.0000000 0.0000000\n"
        "H -0.2399872 0.9272970 0.0000000\n\n"
        "#BASIC\nPOINT_GROUP=C2v\nT_K=298.15\nP_ATM=1.0\nWATSON_REDUCTION=A\n",
        encoding="utf-8",
    )

    result = analyze_rotational_state(xyzin, report_path=tmp_path / "rotational.report")

    assert result.rotational.constant_kind == "equilibrium"
    assert result.rotational.constant_source == "equilibrium-geometry"
    assert result.rotational.symmetry_number == 2
    assert result.equilibrium_MHz == pytest.approx(
        (821740.3314497581, 437352.7122272910, 285435.9052421916), rel=2.0e-12
    )
    assert result.q_rot is not None and result.q_rot > 0.0
    assert result.report is not None and result.report.is_file()


def test_rotational_spectrum_service_writes_plot_csv_and_persistent_section(tmp_path):
    class FakeEngine:
        REDUCTION = "A"
        REPRESENTATION = "Ir"
        FREQ_UNIT = "MHz"

        @staticmethod
        def simulate_rigid_spectrum(*_args):
            return [
                {
                    "Frequency (MHz)": 10000.0,
                    "Intensity": 2.0,
                    "Relative intensity": 1.0,
                    "Jl": 0,
                    "Ju": 1,
                    "Branch": "R",
                }
            ]

    xyzin = tmp_path / "rot.xyzin"
    xyzin.write_text("1\nrot\nH 0 0 0\n", encoding="utf-8")
    write_rotational_section(
        xyzin,
        RotationalSection(
            rotor_type="asymmetric",
            point_group="C1",
            A_MHz=1000.0,
            B_MHz=800.0,
            C_MHz=600.0,
            dipole_debye=(1.0, 0.0, 0.0),
            temperature_K=100.0,
            constant_kind="equilibrium",
            constant_source="golden-test",
        ),
    )

    result = write_wmsrot_spectrum_outputs(
        xyzin,
        tmp_path / "spectrum.csv",
        plot_path=tmp_path / "spectrum.svg",
        table_path=tmp_path / "spectrum.tex",
        options=WMSRotSimulationOptions(j_min=0, j_max=3),
        engine=FakeEngine(),
    )

    assert len(result.transitions) == 1
    assert result.transitions[0].lower == "J=0"
    assert result.transitions[0].upper == "J=1"
    assert result.csv_path.is_file()
    assert result.plot_path is not None and result.plot_path.is_file()
    assert result.table_path is not None and result.table_path.is_file()
    assert has_section(xyzin, "ROTATIONAL_SPECTRUM")
    content = section_content(xyzin.read_text(encoding="utf-8").splitlines(), "ROTATIONAL_SPECTRUM")
    assert "N_TRANSITIONS = 1" in content
    assert "CONSTANT_SOURCE = golden-test" in content


def test_vibrational_dos_handles_transition_state_q_number_of_states_and_cache(tmp_path):
    xyzin = tmp_path / "ts.xyzin"
    xyzin.write_text(
        "1\ntransition state\nH 0 0 0\n\n#BASIC\nT_K=300.0\n",
        encoding="utf-8",
    )
    write_vibrational_section(
        xyzin,
        VibrationalSection(
            n_imag_like=1,
            frequencies_cm1=(-500.0, 100.0, 200.0),
            chi_cm1=((1, 1, -2.0), (2, 2, -1.0), (3, 3, -0.5), (3, 2, 0.25)),
        ),
    )
    kwargs = dict(
        vmax=2,
        emax_cm1=700.0,
        bin_cm1=25.0,
        out=tmp_path / "dos_vib.dat",
        q_out=tmp_path / "vib_qt.dat",
        number_out=tmp_path / "n_vib_ts.dat",
        cache_path=tmp_path / "dos_cache.json",
    )

    first = direct_vibrational_dos_from_xyzin(xyzin, **kwargs)
    second = direct_vibrational_dos_from_xyzin(xyzin, **kwargs)

    assert first.is_transition_state
    assert first.excluded_imaginary_modes == (1,)
    assert first.Q_vib is not None and math.isfinite(first.Q_vib) and first.Q_vib > 0.0
    assert first.path is not None and first.path.is_file()
    assert first.q_path is not None and first.q_path.is_file()
    assert first.number_path is not None and first.number_path.is_file()
    assert not first.cache_hit
    assert second.cache_hit
