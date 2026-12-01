"""Joint field/rate derivatives using one batched PT2 coefficient contraction."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from infer_scaled_transitions import ScaledTransitionEvaluation
from matrix_trinity.batched_transition_properties import BatchedSelectedTransitions
from matrix_trinity.spectroscopic_inference import electric_dipole_rates
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.transition_inference_statistics import (
    conditional_branching,
    infer_local_observable_uncertainty,
)
from matrix_trinity.targeted_polyads import _encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    ev = ScaledTransitionEvaluation(args.fit_directory, args.output)
    step = ev.request.get("jacobian_step", 2e-5)
    tags = ["center"]
    thetas = [ev.theta.copy()]
    for k, mode in enumerate(ev.active):
        for sign, name in [(1, "p"), (-1, "m")]:
            theta = ev.theta.copy()
            theta[mode] += sign * step
            thetas.append(theta)
            tags.append(f"{name}{k}")
    contexts = [ev.context(theta) for theta in thetas]
    # Electrical-anharmonicity diagnostic at exactly the same mechanical field.
    r, f, p, modal, d, o = contexts[0]
    contexts.append(
        (
            r,
            f,
            SonicPropertyDerivatives(p.first, np.zeros_like(p.second), np.zeros_like(p.third)),
            modal,
            d,
            o,
        )
    )
    tags.append("mechanical_only")
    thetas.append(ev.theta.copy())
    results = [x[0] for x in contexts]
    fields = [x[3] for x in contexts]
    properties = [x[2] for x in contexts]
    batch = BatchedSelectedTransitions(
        results, fields, properties, cache_path=args.output / "batch_bare.npz"
    )
    print("Batched property points", len(contexts), "selected rates", len(ev.pairs), flush=True)
    moments = batch.moments(
        ev.pairs,
        progress=lambda d: print(json.dumps(dict(d, seconds=perf_counter() - started)), flush=True),
    )
    allvalues = []
    branches = []
    for tag, theta, result, orders in zip(tags, thetas, results, moments):
        values = electric_dipole_rates(result.energies_cm, ev.pairs, orders)
        branch = conditional_branching(result.energies_cm, ev.pairs, values["rates_s_inverse"])
        allvalues.append(values)
        branches.append(branch)
        np.savez_compressed(
            args.output / f"batch_{tag}.npz",
            theta=theta,
            states=np.asarray(result.states),
            pairs=ev.pairs,
            energies_cm=result.energies_cm,
            **values,
            **branch,
        )
    # A single output vector keeps frequency/rate/branch correlations together.
    vectors = [
        np.r_[v["gaps_cm"], v["rates_s_inverse"], b["branching_probabilities"]]
        for v, b in zip(allvalues, branches)
    ]
    covariance = np.asarray(ev.summary["selected"]["parameter_covariance"])
    uncertainty = infer_local_observable_uncertainty(
        vectors[0],
        np.array(vectors[1 : 1 + 2 * len(ev.active) : 2]),
        np.array(vectors[2 : 1 + 2 * len(ev.active) : 2]),
        np.full(len(ev.active), step),
        covariance,
    )
    np.savez_compressed(args.output / "observable_uncertainty.npz", pairs=ev.pairs, **uncertainty)
    report = dict(
        schema="matrix.trinity.scaled-transition-uncertainty.v1",
        points=tags,
        active_modes_zero_based=ev.active.tolist(),
        steps_log_frequency_scale=[step] * len(ev.active),
        rates=len(ev.pairs),
        states=len(ev.ev.states),
        seconds=perf_counter() - started,
        conditional_lower_endpoints=[list(s) for s in ev.lower_endpoints],
        property_projection_relative_residuals=ev.property_projection_residuals,
        center_minimum_target_overlap=min(contexts[0][-1].values()),
        minimum_derivative_target_overlap=min(
            min(x[-1].values()) for x in contexts[1 : 1 + 2 * len(ev.active)]
        ),
        derivative_resonance_signatures=[
            x[4]["resonance_signature"] for x in contexts[: 1 + 2 * len(ev.active)]
        ],
        uncertainty_scope=uncertainty["scope"],
        coordinate_properties="fixed native dipole surface; full mechanical/electrical PT2 and metric at every parameter point",
        electrical_diagnostic="same mechanical model, with only D1 retained",
        pairs=ev.pairs.tolist(),
        sequence_pair_indices=ev.inverse,
        selected_rates_s_inverse=allvalues[0]["rates_s_inverse"].tolist(),
    )
    # Independent scalar calculation is reused if already present.
    native = args.output / "center.npz"
    if native.exists():
        scalar = np.load(native)
        if np.array_equal(scalar["pairs"], ev.pairs):
            error = float(np.max(abs(scalar["moment_orders_au"] - moments[0])))
            report["maximum_scalar_batched_moment_difference_au"] = error
            if error > 1e-8:
                raise ValueError(f"scalar/batched PT2 moments differ: {error}")
    (args.output / "uncertainty_report.json").write_text(
        json.dumps(report, indent=2, default=_encode) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("pairs", "selected_rates_s_inverse")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()
