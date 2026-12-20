from dataclasses import asdict
import json

import numpy as np
import pytest

from matrix_core import resolve_keymaker_protocol
from matrix_rovib.composite_rotational import (
    PROTOCOL_ID,
    assemble_composite_rotational_input,
)
from matrix_rovib.contracts import DeltaBVibAlphaRow


def test_approved_composite_input_excludes_explicit_motion_and_rotates_alpha(tmp_path, capsys):
    args = {
        "equilibrium_tensor_MHz": np.diag([5000.0, 3000.0, 2000.0]),
        "alpha_rows": (DeltaBVibAlphaRow(1, 60, 30, 40), DeltaBVibAlphaRow(2, 4, 2, -6)),
        "harmonic_frequencies_cm1": (-15.0, 200.0),
        "equilibrium_level": "BDPCS3",
        "vibration_rotation_level": "B3LYP/6-31+G(d)",
        "alpha_axes_in_equilibrium_frame": [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        "explicit_modes": (1,),
    }
    protocol = resolve_keymaker_protocol("lock_rotational_qm_default")
    result = assemble_composite_rotational_input(**args)
    assert result.protocol_id == protocol.protocol_id == PROTOCOL_ID
    np.testing.assert_allclose(result.passive_delta_vib_MHz, np.diag([-1.0, -2.0, 3.0]))
    np.testing.assert_allclose(result.reference_tensor_MHz, np.diag([4999.0, 2998.0, 2003.0]))

    from matrix_gui.keymaker_cli import run

    request = tmp_path / "rotation.json"
    payload = {
        **args,
        "schema": "matrix.lock.composite_rotation_request.v1",
        "equilibrium_tensor_MHz": args["equilibrium_tensor_MHz"].tolist(),
        "alpha_rows": [asdict(row) for row in args["alpha_rows"]],
    }
    request.write_text(json.dumps(payload), encoding="utf-8")
    assert run(["--assemble-composite-rotational-input", str(request)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["protocol_sha256"] == protocol.sha256
    np.testing.assert_allclose(output["reference_tensor_MHz"], result.reference_tensor_MHz)

    with pytest.raises(ValueError, match="requires BDPCS3"):
        assemble_composite_rotational_input(**(args | {"equilibrium_level": "B3LYP"}))
    with pytest.raises(ValueError, match=r"requires B3LYP/6-31"):
        assemble_composite_rotational_input(**(args | {"vibration_rotation_level": "B3LYP/def2-SVP"}))
    with pytest.raises(ValueError, match="complete, unique"):
        assemble_composite_rotational_input(**(args | {"alpha_rows": args["alpha_rows"][:1]}))
    with pytest.raises(ValueError, match="nonpositive passive frequency"):
        assemble_composite_rotational_input(**(args | {"explicit_modes": ()}))
