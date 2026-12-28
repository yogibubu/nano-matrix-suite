"""Assemble the entrance-complex statistics from qualified resident owners.

No electronic, angular or reaction-path observations are acquired here.
Numerical execution is restricted to the verified Mac Studio.
"""

from pathlib import Path
import json
import pickle
import subprocess
import sys


def main():
    if (
        subprocess.check_output(["scutil", "--get", "ComputerName"], text=True).strip()
        != "Mac Studio di Vincenzo"
    ):
        raise SystemExit("verified Mac Studio required")
    root = Path(__file__).resolve().parents[2]
    job = root / "molecular"
    for pool in (job / "coordinate_owner/packages", root / "packages"):
        for source in sorted(pool.glob("*/src")):
            sys.path.insert(0, str(source))
    sys.path.insert(0, str(job / "runtime"))
    import numpy as np
    from dataclasses import replace
    from acquire_oh_ch3oh_internal_fields import save, digest
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, _modalize_sonic_field
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_trinity.hdc_polynomial import sam_hdc_polynomial_energy
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff

    folder = job / "output/RC_conditioned_local_LAM_SAM"
    certificate = json.loads((folder / "qualification.json").read_text())
    if certificate.get("qualified") is not True:
        raise ValueError("qualified conditional field required")
    if certificate["field_sha256"] != digest(folder / "field.npz"):
        raise ValueError("field differs from its numerical certificate")
    data = np.load(folder / "field.npz")
    field = SonicVPT2Input(
        *(data[k] for k in ("hessian", "cubic", "quartic", "G", "G1", "G2", "scalar")),
        "semidiagonal_model",
    )
    frequencies, modes, cubic, quartic, g1, g2 = _modalize_sonic_field(field)
    modal = SAMVPT2Field(
        frequencies,
        cubic,
        quartic,
        g1,
        g2,
        float(data["scalar"]),
        "semidiagonal_model",
        "RC:conditioned-ESALC-I:fixed-local-LAM",
    )
    model_path = folder / "HDC_model.pickle"
    if model_path.exists():
        model = pickle.loads(model_path.read_bytes())
        ground = json.loads((folder / "model_summary.json").read_text())["ground"]
    else:
        model = sam_hdc_polynomial_energy(modal)
        ground = anharmonic_zero_point_energy(field)
        model = replace(model, zero_point_cm=ground["zero_point_cm"])
        model_path.write_bytes(pickle.dumps(model))
        (folder / "modal_field.pickle").write_bytes(pickle.dumps(modal))
    cutoff, upper = _certified_polynomial_cutoff(model.fundamentals_cm, model.x_matrix_cm, None, 40)
    summary = dict(
        field_sha256=digest(folder / "field.npz"),
        frequencies_cm=frequencies,
        fundamentals_cm=model.fundamentals_cm,
        x_diagonal_cm=np.diag(model.x_matrix_cm),
        maximum_abs_cross_x_cm=float(
            np.max(abs(model.x_matrix_cm - np.diag(np.diag(model.x_matrix_cm))))
        ),
        ground=ground,
        certified_polynomial_quanta=cutoff,
        certified_polynomial_upper_cm=upper,
        coordinate_system=modal.basis_id,
        new_electronic_jobs=0,
        new_DVR_observations=0,
        qualified=False,
        rate_ready=False,
        status="local_HDC_model_prepared_not_a_complete_density_of_states",
        statistical_completion="requires independently qualified soft-motion spectra and frozen WL measure",
        maximum_requested_polynomial_quanta=40,
    )
    save(folder / "model_summary.json", summary)
    print(
        json.dumps(summary, default=lambda x: x.tolist() if hasattr(x, "tolist") else x, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
