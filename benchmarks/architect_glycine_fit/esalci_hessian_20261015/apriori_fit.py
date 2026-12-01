"""Fit glycine ZAFF3 from the transferable a-priori chemical catalog."""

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
from matrix_architect.zaff_apriori import (
    ZaffAprioriCouplingPolicy,
    select_zaff_apriori_couplings,
)
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from spectral_stiffness_screen import local_primitive_frequency_scales


def main():
    primitives, base, field = pickle.load(open(OUT / "baseline.pkl", "rb"))
    complete = pickle.load(open(OUT / "weighted_full_fit.pkl", "rb"))
    complete_factors = tuple(term.factors for term in complete.corrections)
    data = np.load(OUT / "qm_stencil.npz")
    reference = data["coordinates"][0]
    scales = local_primitive_frequency_scales(primitives, base, reference)
    policy = ZaffAprioriCouplingPolicy(
        maximum_primitive_gap=0,
        maximum_synthon_diameter=None,
        maximum_local_scale_ratio=8.0,
        preserve_local_torsion_couplings=True,
        preserve_geminal_xh_couplings=True,
    )
    selection = select_zaff_apriori_couplings(
        primitives,
        complete_factors,
        tuple(primitive.atoms for primitive in primitives if primitive.kind == "bond"),
        (6, 8, 8, 1, 6, 1, 1, 7, 1, 1),
        scales,
        policy=policy,
    )
    factors = tuple(
        factor for factor, retained in zip(complete_factors, selection.retained) if retained
    )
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
        reference / BOHR,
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
        independent_terms_only=True,
    )
    pickle.dump(result, open(OUT / "apriori_fit.pkl", "wb"))
    report = {
        "schema": "matrix.architect.zaff.apriori_fit.v1",
        "policy": asdict(policy),
        "selection": {key: value for key, value in asdict(selection).items() if key != "retained"},
        "complete_terms": len(complete_factors),
        "apriori_candidates": len(factors),
        "retained_independent_terms": len(result.corrections),
        "candidate_reduction_percent": 100.0
        * (len(complete_factors) - len(factors))
        / len(complete_factors),
        "fit": {
            key: value
            for key, value in asdict(result).items()
            if key not in {"corrections", "coefficients", "normalized_term_contributions"}
        },
        "anharmonic_quantities_used_for_selection": False,
    }
    (OUT / "apriori_fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
