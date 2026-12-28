import json

import numpy as np
import pytest

from matrix_core import load_keymaker_protocol_library
from matrix_gaussian.raman import read_gaussian_raman_tensors
from matrix_trinity.sers import run_sers_protocol, sers_stokes_lines, sphere_local_fields


def test_complex_reciprocity_and_interference():
    tensors = np.array([[[1, 0, 0], [1j, 0, 0], [0, 0, 0]]])
    result = sers_stokes_lines([1000], tensors, laser_nm=532, temperature_k=0,
                              excitation=[1, 0, 0], reciprocal=[[1, 1j, 0]])
    assert result.complex_tensor[0] == 0
    assert result.interference[0] == pytest.approx(-2 * result.real_only[0])
    assert result.imaginary_squared[0] == pytest.approx(result.real_only[0])


def test_sphere_matched_medium_and_optical_bounds():
    params = dict(optical_constants=[[500, 1.33, 0], [600, 1.33, 0]], radius_nm=10,
                  gap_nm=0.3, medium_index=1.33, normal=[0, 0, 1], polarization=[0, 1, 0])
    np.testing.assert_array_equal(sphere_local_fields(532, **params), [0, 1, 0])
    with pytest.raises(ValueError, match="cover"):
        sphere_local_fields([532, 601], **params)


def test_keymaker_gdv_and_link_same_tensor(tmp_path):
    log = tmp_path / "response.log"
    log.write_text(
        "Complex Raman tensor for mode 1 (1000.0000 cm**-1), Fr=2,"
        " W=0.08564540 a.u., iGamma=0.004000\n"
        "Units: Angstrom**2 / AMU**(1/2), Cartesian axes\n"
        "Real (X, Y, Z) Imaginary (X, Y, Z)\n"
        "X 1 0 0 0 0 0\nY 0 0 0 1.0D+00 0 0\nZ 0 0 0 0 0 0\n"
    )
    mode = read_gaussian_raman_tensors(log)[0]
    points = np.stack((mode.tensor.real, mode.tensor.imag), axis=-1).tolist()
    link = tmp_path / "link.json"
    link.write_text(json.dumps({
        "schema": "matrix.link.complex_raman_displacements.v1",
        "laser_nm": 532, "damping_hartree": 0.004,
        "modes": [{"mode": 1, "shift_cm": 1000, "step_angstrom_sqrt_amu": 0.5,
                   "minus": np.zeros((3, 3, 2)).tolist(), "plus": points}],
    }))
    request = tmp_path / "request.json"
    config = {
        "schema": "matrix.trinity.sers_request.v1", "laser_nm": 532, "temperature_k": 0,
        "grid_cm": {"start": 900, "stop": 1100, "step": 1, "fwhm": 10},
        "fields": {"excitation": [[1, 0], [0, 0], [0, 0]],
                   "reciprocal": [[[1, 0], [0, 1], [0, 0]]]},
    }
    request.write_text(json.dumps({**config, "gdv_log": log.name}))
    protocol = load_keymaker_protocol_library().resolve_action("prediction_assignment",
                                                               "trinity.sers")
    assert protocol.action == "run_sers_protocol"
    gdv = run_sers_protocol(request)
    request.write_text(json.dumps({**config, "link_response": link.name}))
    assert run_sers_protocol(request) == gdv
    assert gdv["intensity_complex"] == [0]
