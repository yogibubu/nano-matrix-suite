"""Complete probability/assignment/uncertainty reports from acquired PT2 data."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from infer_scaled_transitions import ScaledTransitionEvaluation
from matrix_trinity.spectroscopic_inference import (
    assigned_columns,
    assigned_matrix_result,
    SelectedTransitionWorkspace,
)
from matrix_trinity.transition_inference_statistics import (
    transition_phase_factors,
    propagate_amplitude_quadrature,
)
from matrix_trinity.polyad_assignment_inference import compare_polyad_roots, AssignmentObservations
from matrix_trinity.targeted_polyads import _encode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probability-observations", type=Path)
    args = parser.parse_args()
    ev = ScaledTransitionEvaluation(args.fit_directory, args.output)
    batch_report = json.loads((args.output / "uncertainty_report.json").read_text())
    tags = batch_report["points"]
    context = []
    energy = []
    amplitude = []
    phase = []
    reference = {ev.ev.states.index(t): v for t, v in ev.targets.items()}
    loaded = []
    for tag in tags:
        data = dict(np.load(args.output / f"batch_{tag}.npz"))
        loaded.append(data)
        if tag == "mechanical_only":
            continue
        result, field, prop, modal, d, overlap = ev.context(data["theta"])
        columns = assigned_columns(result)
        factor = transition_phase_factors(ev.pairs, columns, reference)
        energy.append(data["energies_cm"])
        amplitude.append(np.sum(data["moment_orders_au"], axis=1) * factor[:, None])
        phase.append(factor)
        context.append((result, field, prop, modal, d, overlap))
    energy = np.array(energy)
    amplitude = np.array(amplitude)
    step = np.asarray(batch_report["steps_log_frequency_scale"])
    je = np.moveaxis((energy[1::2] - energy[2::2]) / (2 * step[:, None]), 0, -1)
    jm = np.moveaxis((amplitude[1::2] - amplitude[2::2]) / (2 * step[:, None, None]), 0, -1)
    covariance = np.asarray(ev.summary["selected"]["parameter_covariance"])
    q5 = propagate_amplitude_quadrature(
        energy[0], amplitude[0], ev.pairs, je, jm, covariance, order=5
    )
    q7 = propagate_amplitude_quadrature(
        energy[0], amplitude[0], ev.pairs, je, jm, covariance, order=7
    )
    np.savez_compressed(
        args.output / "positive_uncertainty.npz",
        energy_jacobian=je,
        moment_jacobian=jm,
        phase_factors=np.array(phase),
        **q7,
    )
    result, field, prop, modal, d, _ = context[0]
    scalar = dict(np.load(args.output / "center.npz"))
    raw = loaded[0]["moment_orders_au"]
    anchor = np.einsum("arc,arc->a", scalar["moment_orders_au"].conj(), raw)
    alignment = np.divide(
        anchor.conj(), abs(anchor), out=np.ones_like(anchor), where=abs(anchor) > 0
    )
    scalar_error = float(np.max(abs(raw * alignment[:, None, None] - scalar["moment_orders_au"])))
    if scalar_error > 1e-8:
        raise ValueError(f"scalar and batched second-order amplitudes differ: {scalar_error}")
    workspace = SelectedTransitionWorkspace(
        result, field, prop, modalized=modal, cache_path=args.output / "center_bare.npz"
    )
    a = np.zeros((len(ev.request["observations"]), len(ev.ev.states)))
    values = np.array([o["value_cm"] for o in ev.request["observations"]])
    for i, o in enumerate(ev.request["observations"]):
        for s, w in zip(o["states"], o["coefficients"]):
            a[i, ev.ev.states.index(tuple(s))] += w
    observations = None
    if args.probability_observations is not None:
        observed = json.loads(args.probability_observations.read_text())
        observations = AssignmentObservations(
            np.asarray(observed["values"]),
            np.asarray(observed["covariance"]),
            tuple(tuple(s) for s in observed["selectors"]),
        )
    # Every measured upper state is assessed, rather than naming a molecule
    # or a problematic resonance inside the assignment algorithm.
    source_states = sorted({p[0] for p in ev.sequence_pairs[1::2]})
    assignments = []
    for state in source_states:
        index = ev.ev.states.index(state)
        if not any(index in b["indices"] for b in result.blocks):
            continue
        comparison = compare_polyad_roots(
            workspace,
            index,
            ev.pairs,
            observations=observations,
            energy_combinations=a,
            frequency_values=values,
            frequency_covariance=np.eye(len(values)),
        )
        assignments.append(comparison)
    (args.output / "assignment_candidates.json").write_text(
        json.dumps(assignments, default=_encode) + "\n"
    )
    # Probe the energy/assignment behavior over one fitted standard deviation
    # along each covariance eigenvector, without new property contractions.
    eigenvalues, vectors = np.linalg.eigh(covariance)
    sigma_diagnostics = []
    h0, di0 = ev.ev.matrix(ev.theta)
    for k in range(len(ev.active)):
        for sign in (-1, 1):
            delta = sign * np.sqrt(max(0, eigenvalues[k])) * vectors[:, k]
            theta = ev.theta.copy()
            theta[ev.active] += delta
            h, di = ev.ev.matrix(theta)
            rr, _, overlap = assigned_matrix_result(
                ev.ev.states, ev.ev.freq * np.exp(theta), h, target_columns=ev.targets
            )
            actual = a @ rr.energies_cm
            linear = a @ (energy[0] + je @ delta)
            sigma_diagnostics.append(
                dict(
                    direction=k,
                    sign=sign,
                    maximum_frequency_nonlinearity_cm=float(np.max(abs(actual - linear))),
                    minimum_target_overlap=min(overlap.values()),
                    resonance_signature_changed=di["resonance_signature"]
                    != di0["resonance_signature"],
                    direct_mask_changed=not np.array_equal(h != 0, h0 != 0),
                )
            )
    n = len(ev.pairs)
    rows = []
    for i, seq in enumerate(ev.assignments["sequences"]):
        cold, hot = ev.inverse[2 * i : 2 * i + 2]
        r = loaded[0]
        mech = loaded[-1]
        rows.append(
            dict(
                label=seq["label"],
                cold_pair_index=cold,
                hot_pair_index=hot,
                cold_A_s_inverse=float(r["rates_s_inverse"][cold]),
                hot_A_s_inverse=float(r["rates_s_inverse"][hot]),
                hot_A_local_std_s_inverse=float(
                    np.load(args.output / "observable_uncertainty.npz")["standard_deviations"][
                        n + hot
                    ]
                ),
                hot_A_positive_mean_s_inverse=float(q7["mean"][n + hot]),
                hot_A_positive_std_s_inverse=float(q7["standard_deviations"][n + hot]),
                mechanical_only_hot_A_s_inverse=float(mech["rates_s_inverse"][hot]),
                strength_ratio_hot_over_cold=float(r["strengths_au"][hot] / r["strengths_au"][cold])
                if r["strengths_au"][cold] > 0
                else None,
                selected_endpoint_branching=float(r["branching_probabilities"][hot]),
                branching_positive_mean=float(q7["mean"][2 * n + hot]),
                branching_positive_std=float(q7["standard_deviations"][2 * n + hot]),
            )
        )
    report = dict(
        schema="matrix.trinity.spectroscopic-inference.v1",
        independent_parameters=len(ev.active),
        selected_rates=n,
        lower_endpoints=[list(s) for s in ev.lower_endpoints],
        sequences=rows,
        maximum_scalar_batched_amplitude_difference_au=scalar_error,
        quadrature_order=7,
        quadrature_nodes=q7["nodes"],
        quadrature_mean_relative_change=float(
            np.linalg.norm(q7["mean"] - q5["mean"]) / max(np.linalg.norm(q7["mean"]), 1e-30)
        ),
        quadrature_std_relative_change=float(
            np.linalg.norm(q7["standard_deviations"] - q5["standard_deviations"])
            / max(np.linalg.norm(q7["standard_deviations"]), 1e-30)
        ),
        probability_observations_available=observations is not None,
        assignment_inference="joint"
        if observations is not None
        else "frequency_only_with_predicted_probability_discriminants",
        assignment_comparisons=len(assignments),
        sigma_diagnostics=sigma_diagnostics,
        uncertainty_scope=q7["scope"],
        discrete_uncertainty="alternative one-to-one root assignments; no invented averaging weights",
        field_sha256=hashlib.sha256(
            (args.fit_directory / "dual_level_field.npz").read_bytes()
        ).hexdigest(),
    )
    (args.output / "inference_report.json").write_text(
        json.dumps(report, indent=2, default=_encode) + "\n"
    )
    print(json.dumps(report, default=_encode), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()
