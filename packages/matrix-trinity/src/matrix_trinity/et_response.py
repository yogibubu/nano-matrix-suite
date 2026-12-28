"""Connect complete eT CPP tensors to the existing signed Raman reader."""

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM

from .omega_fqfmu import HARTREE_NM


def et_raman_displacements(modes, *, laser_nm, damping_hartree, electronic_model):
    """Export existing +/- eT responses without changing modes or electronic data.

    The caller supplies the qualified common electronic model and displacement
    geometry records. Coordinates differ along the stencil; the normal-coordinate
    definition, electronic model, optical conditions and Cartesian frame stay fixed.
    """
    from matrix_et.optical_response import read_et_complex_response

    if not np.isfinite([laser_nm, damping_hartree]).all() or min(laser_nm, damping_hartree) <= 0:
        raise ValueError("Laser wavelength and damping must be positive and finite")
    if not isinstance(electronic_model, dict) or electronic_model.get("backend") != "et":
        raise ValueError("Identify the common eT electronic model explicitly")
    for name in ("method", "basis", "ecp", "atoms", "frame", "normal_coordinate_reference"):
        if name not in electronic_model:
            raise ValueError(f"Missing eT electronic-model field: {name}")
    rows, seen = [], set()
    frequency = HARTREE_NM / laser_nm
    for mode in modes:
        identifier = mode["mode"]
        step, shift = float(mode["step_angstrom_sqrt_amu"]), float(mode["shift_cm"])
        if (
            isinstance(identifier, bool)
            or not isinstance(identifier, int)
            or identifier < 1
            or identifier in seen
            or not np.isfinite([step, shift]).all()
            or min(step, shift) <= 0
        ):
            raise ValueError(
                "Distinct positive modes, frequencies and displacement steps are required"
            )
        seen.add(identifier)
        row = dict(mode=identifier, shift_cm=shift, step_angstrom_sqrt_amu=step, source_sha256={})
        for side in ("minus", "plus"):
            matches = [
                r
                for r in read_et_complex_response(mode[side])
                if abs(r.frequency_hartree - frequency) < 1e-10
                and abs(r.damping_hartree - damping_hartree) < 1e-10
            ]
            if len(matches) != 1:
                raise ValueError("Select exactly one eT tensor at the common laser and damping")
            record = matches[0]
            tensor = record.tensor_au * BOHR_TO_ANGSTROM**3
            row[side] = np.stack((tensor.real, tensor.imag), axis=-1).tolist()
            row["source_sha256"][side] = record.source_sha256
        rows.append(row)
    if not rows:
        raise ValueError("At least one signed eT Raman displacement pair is required")
    return dict(
        schema="matrix.link.complex_raman_displacements.v1",
        laser_nm=float(laser_nm),
        damping_hartree=float(damping_hartree),
        modes=rows,
        electronic_model=dict(electronic_model),
    )
