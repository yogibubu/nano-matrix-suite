from pathlib import Path

import numpy as np

from matrix_turbomole import (
    read_turbomole_gradient,
    read_turbomole_result,
    write_turbomole_control,
)


def test_turbomole_control_rewrites_coordinates_and_parses_grad(tmp_path: Path):
    template = tmp_path / "template.control"
    template.write_text("$title\nsmoke\n$coord\n0 0 0 h\n$basis\n*\n$end\n")
    control = write_turbomole_control(
        tmp_path / "control", ("H",), ((0.52917721092, 0.0, 0.0),), template=template
    )
    assert "1.00000000000000  0.00000000000000  0.00000000000000 h" in control.read_text()

    grad = tmp_path / "grad"
    grad.write_text(
        "$grad\n cycle = 1 SCF energy = -1.234D+00\n"
        " 0 0 0 h\n 1.0D-1 2.0D-1 3.0D-1\n$end\n"
    )
    result = read_turbomole_gradient(grad)
    assert result.energy_hartree == -1.234
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, [0.1, 0.2, 0.3])


def test_turbomole_ricc2_output_parser_accepts_correlated_energy(tmp_path: Path):
    output = tmp_path / "ricc2.out"
    output.write_text("CC2 total energy = -75.123456D+00\n")
    result = read_turbomole_result(output)
    assert result.energy_hartree == -75.123456
    assert result.gradient_hartree_per_bohr is None
