"""Refit the spectrally screened ZAFF field around certified coefficients."""

from dataclasses import asdict
import json
import pickle

import numpy as np

from fit import BOHR, CM, MASSES, OUT
from matrix_architect.esalci_reconstruction import (
    EsalciHessianStencil,
    NativeResidualPointObservations,
    reconstruct_native_from_esalci_hessians,
)
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes


def main():
    primitives, _base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    certified = pickle.load(open(OUT / "pre_stiffness_fit.pkl", "rb"))
    screen = json.loads((OUT / "spectral_stiffness_screen.json").read_text())
    removed = set(screen["selected_global_indices"])
    retained = [term for index, term in enumerate(certified.corrections) if index not in removed]
    factors = tuple(term.factors for term in retained)
    prior = np.array([term.coefficient for term in retained])
    data = np.load(OUT / "qm_stencil.npz")
    observations_data = np.load(OUT / "point_residuals.npz")
    indices = observations_data["train"]
    observations = NativeResidualPointObservations(
        observations_data["coordinates"][indices],
        observations_data["energies"][indices],
        observations_data["gradients"][indices],
        0.25 / CM,
        0.00025,
    )
    limit = np.load(OUT / "qm_reference_limit.npz")
    centers = np.repeat(data["qm_hessians"][0][None, :, :], 24, axis=0)
    centers[limit["symmetry_breaking_modes"]] += limit["delta_cart_Eh_bohr2"] / BOHR**2
    frequencies, modes = _eckart_projected_cartesian_modes(
        data["qm_hessians"][0] * BOHR**2,
        data["coordinates"][0] / BOHR,
        MASSES,
        3,
    )
    gamma = np.sqrt(frequencies * CM) / HESSIAN_EIGENVALUE_TO_CM
    projection = BOHR * modes / gamma[None, :]
    result = reconstruct_native_from_esalci_hessians(
        field,
        primitives,
        EsalciHessianStencil(
            "ESALC-I",
            data["coordinates"],
            data["half_steps"],
            data["qm_hessians"],
            np.load(OUT / "baseline_hessians.npy"),
            centers,
        ),
        factors,
        odd_tolerance=0.1 / CM,
        even_tolerance=0.5 / CM,
        reference_hessian_tolerance=0.0001,
        relative_rank_cutoff=1e-8,
        maximum_matrix_bytes=16 * 1024**3,
        point_observations=observations,
        least_squares_driver="gelsy",
        hessian_projection=projection,
        coefficient_prior=prior,
        coefficient_prior_strength=1.0e9,
    )
    pickle.dump(result, open(OUT / "combined_pruned_fit.pkl", "wb"))
    report = {
        "schema": "matrix.architect.zaff.constrained_refit.v1",
        "prior_strength": 1.0e9,
        "input_terms": len(certified.corrections),
        "removed_terms": len(removed),
        "retained_terms": len(result.corrections),
        "coefficient_rms_change": float(np.sqrt(np.mean((result.coefficients - prior) ** 2))),
        "coefficient_max_change": float(np.max(abs(result.coefficients - prior))),
        "fit": {
            key: value
            for key, value in asdict(result).items()
            if key not in {"corrections", "coefficients", "normalized_term_contributions"}
        },
    }
    (OUT / "constrained_refit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
