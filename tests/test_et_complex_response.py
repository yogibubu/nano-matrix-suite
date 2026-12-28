import json

import numpy as np
import pytest

from matrix_et.optical_response import read_et_complex_response
from matrix_link.sers_response import read_link_raman_response
from matrix_trinity.et_response import et_raman_displacements


def output(tensor):
    lines = [
        "MATRIX_ET_FREQUENCY 0.08855850826044704",
        "MATRIX_ET_DAMPING 0.0037",
        "MATRIX_ET_ALPHA_UNITS BOHR3",
    ]
    for i in range(3):
        for j in range(3):
            value = tensor[i, j]
            lines.append(f"MATRIX_ET_ALPHA {i + 1} {j + 1} {value.real:.16e} {value.imag:.16e}")
    return "\n".join(lines) + "\neT terminated successfully!\n"


def test_complete_complex_tensor_and_source_binding(tmp_path):
    tensor = np.array([[3 + 0.1j, 0.2 + 0.01j, 0], [0.2 + 0.01j, 4 + 0.3j, 0], [0, 0, 5 + 0.4j]])
    path = tmp_path / "response.out"
    path.write_text(output(tensor))
    (record,) = read_et_complex_response(path)
    np.testing.assert_array_equal(record.tensor_au, tensor)
    assert len(record.source_sha256) == 64
    assert not record.tensor_au.flags.writeable


@pytest.mark.parametrize(
    "remove", ["MATRIX_ET_ALPHA 3 3", "MATRIX_ET_ALPHA_UNITS", "eT terminated"]
)
def test_incomplete_or_failed_electronic_output_is_rejected(tmp_path, remove):
    text = output(np.eye(3, dtype=complex))
    path = tmp_path / "response.out"
    path.write_text("\n".join(line for line in text.splitlines() if not line.startswith(remove)))
    with pytest.raises(ValueError):
        read_et_complex_response(path)


def test_signed_export_retains_phase_and_converts_units_once(tmp_path):
    from matrix_chem import BOHR_TO_ANGSTROM

    step = 0.02
    derivative = np.array([[1 + 0.2j, 0.1 - 0.3j, 0], [0.1 - 0.3j, 2 + 0.4j, 0], [0, 0, 3 + 0.1j]])
    paths = {}
    for side, sign in (("minus", -1), ("plus", 1)):
        paths[side] = tmp_path / f"{side}.out"
        paths[side].write_text(output(5 * np.eye(3) + sign * step * derivative))
    model = dict(
        backend="et",
        method="B3LYP",
        basis="explicit test",
        ecp={},
        atoms=["H", "H"],
        frame="fixed Cartesian",
        normal_coordinate_reference="test normalized mode",
    )
    payload = et_raman_displacements(
        [dict(mode=1, shift_cm=1000.0, step_angstrom_sqrt_amu=step, **paths)],
        laser_nm=514.5,
        damping_hartree=0.0037,
        electronic_model=model,
    )
    path = tmp_path / "raman.json"
    path.write_text(json.dumps(payload))
    _, _, tensors, _, _ = read_link_raman_response(path)
    np.testing.assert_allclose(tensors[0], derivative * BOHR_TO_ANGSTROM**3, atol=1e-14)
