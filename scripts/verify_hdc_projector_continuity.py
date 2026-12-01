#!/usr/bin/env python3
"""Fixed checks for local gate continuity, multiplets, and a global counterexample.

This report deliberately preserves the failed global decoupling limit. No
formula, support, gate order or stage count is changed between its rays.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in sorted((ROOT/"packages").glob("*/src"))]
from matrix_trinity.hdc_pair_composition import compose_hdc_pairs, _regularized_residual_gate
from qualify_hdc_pair_composition import model, metrics


def regularized_gate_projector(h, a, b):
    c, z, unresolved = _regularized_residual_gate(h, a, b)
    u = np.eye(len(h), dtype=complex)
    u[a, a] = u[b, b] = c
    u[b, a] = -z
    u[a, b] = z.conjugate()
    v = u[:, a]
    return np.outer(v, v.conjugate()), unresolved


def verify():
    # The full three-state model is nondegenerate at the embedded pair origin.
    center = np.array([[0., 0., 1.], [0., 0., 0.], [1., 0., 2.]], complex)
    target = np.diag([1., 0., 0.])
    local = []
    for step in (1e-3, 1e-6, 1e-9):
        defects = []
        for slope, phase in ((0., 0.), (1., .7), (-1., -1.2), (10., 2.1)):
            h = center.copy()
            h[1, 0] = step*np.exp(1j*phase)
            h[0, 1] = h[1, 0].conjugate()
            h[1, 1] = slope*step
            p, unresolved = regularized_gate_projector(h, 0, 1)
            if unresolved:
                raise RuntimeError("embedded pair incorrectly marked isolated degenerate")
            defects.append(float(np.linalg.norm(p-target)))
        local.append(dict(step=step, maximum_projector_distance=max(defects)))

    # Exactly degenerate cluster: the individual frames vary but its sum does not.
    multiplet = []
    o = np.array([[.2, .1j, 1.], [-.1j, -.3, .4j], [1., -.4j, .7]], complex)
    for step in (1e-3, 1e-6, 0.):
        for slope, phase in ((0., 0.), (1., .7), (-1., -1.2)):
            e = np.array([0., slope*step, 5.])
            v = np.zeros((3, 3), complex)
            v[1, 0] = step*np.exp(1j*phase)
            v[0, 1] = v[1, 0].conjugate()
            r = compose_hdc_pairs(e, v, ansatz="regularized_feedback")
            multiplet.append(dict(step=step, slope=slope,
                projector_error=float(np.linalg.norm(r.projector([0, 1])-np.diag([1., 1., 0.]))),
                summed_strength_error=float(abs(r.transition_strength([2], [0, 1], o)-1.16))))

    e, v = model([0., .1, .2], [(0, 1, .3), (1, 2, .25), (0, 2, .15j)])
    result = compose_hdc_pairs(e, v, ansatz="regularized_feedback")
    angle = .37
    w = np.array([[np.cos(angle), 1j*np.sin(angle)],
                  [1j*np.sin(angle), np.cos(angle)]])
    changed = result.rotation.copy()
    changed[:, :2] = changed[:, :2] @ w
    rotated = replace(result, rotation=changed)
    factor = np.array([[np.sqrt(.7), 0.], [.2j, np.sqrt(.26)]])
    tensor = np.stack((o, 1j*o.T))
    before = result.transition_strength([0, 1], [2], tensor, density_factor=factor)
    after = rotated.transition_strength([0, 1], [2], tensor, density_factor=w.conj().T @ factor)
    density = result.rotation[:, :2] @ factor
    density = density @ density.conj().T
    final_projector = result.projector([2])
    explicit = np.array([np.trace(final_projector @ component @ density @ component.conj().T).real
                         for component in tensor])
    total = sum(result.transition_strength([0, 1], group, tensor, density_factor=factor)
                for group in ([0, 1], [2]))
    expected_total = np.array([np.trace(component @ density @ component.conj().T).real
                               for component in tensor])
    unweighted = result.transition_strength([0, 1], [2], o)
    averaged = result.transition_strength([0, 1], [2], o, density_factor=np.eye(2)/np.sqrt(2))
    observable = dict(
        internal_rotation_projector_error=float(np.linalg.norm(result.projector([0, 1])-rotated.projector([0, 1]))),
        density_covariance_error=float(np.linalg.norm(before-after)),
        explicit_projector_trace_error=float(np.linalg.norm(before-explicit)),
        complete_final_partition_error=float(np.linalg.norm(total-expected_total)),
        uniform_average_error=float(abs(averaged-unweighted/2)),
        minimum_component_strength=float(min(before)),
        default_initial_population="identity; sum, not average",
    )

    # A new limit required by a global assertion: nondegenerate, reversed gaps,
    # and all couplings vanish. The limiting physical matrix is the SAME on
    # every ray and has minimum spectral separation 1.
    diagonal = np.array([4., 3., 2., 1.])
    decoupling = []
    for step in (1e-3, 1e-6, 1e-9):
        families, exact_families = [], []
        for weights in ((1., 1., 1.), (1., 2., 3.), (3., 2., 1.)):
            coupling = np.zeros((4, 4))
            coupling[0, 1:] = np.asarray(weights)*step
            coupling[1:, 0] = coupling[0, 1:]
            r = compose_hdc_pairs(diagonal, coupling, ansatz="regularized_feedback")
            # Reference matching is used ONLY to compare unlabeled projectors.
            rows, columns = linear_sum_assignment(-abs(r.rotation)**2)
            columns = columns[np.argsort(rows)]
            families.append(np.stack([r.projector([i]) for i in columns]))
            _, exact = np.linalg.eigh(np.diag(diagonal)+coupling)
            rows, columns = linear_sum_assignment(-abs(exact)**2)
            columns = columns[np.argsort(rows)]
            exact_families.append(np.stack([np.outer(exact[:, i], exact[:, i].conjugate()) for i in columns]))
        span = lambda p: float(max(np.linalg.norm(a-b) for a in p for b in p))
        decoupling.append(dict(step=step, ansatz_projector_span=span(families),
                                physical_projector_span=span(exact_families)))

    e, v = model([0., .1, .2, .3],
                 [(0, 1, .2), (1, 2, .25), (2, 3, .3), (0, 3, .1j)])
    accuracy = {}
    for mode in ("collective_feedback", "regularized_feedback"):
        accuracy[mode] = metrics(compose_hdc_pairs(e, v, ansatz=mode))
    return dict(
        status="local_regularization_and_multiplet_identities_verified_global_counterexample_retained",
        global_continuity_proved=False,
        local_embedded_pair_scan=local,
        true_degenerate_multiplet=multiplet,
        projector_and_density_identities=observable,
        nondegenerate_decoupling=dict(
            status="global_continuity_failed", limiting_diagonal_cm=diagonal.tolist(),
            minimum_limiting_spectral_gap_cm=1., scan=decoupling),
        four_state_accuracy=accuracy,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = verify()
    module = ROOT/"packages/matrix-trinity/src/matrix_trinity/hdc_pair_composition.py"
    report["source_sha256"] = hashlib.sha256(module.read_bytes()).hexdigest()
    report["verification_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["status"])
    print("local limit:", report["local_embedded_pair_scan"][-1])
    print("multiplet identities:", report["projector_and_density_identities"])
    print("global counterexample:", report["nondegenerate_decoupling"]["scan"][-1])
    for mode, value in report["four_state_accuracy"].items():
        print(mode, "maximum line probability error:", value["maximum_absolute_line_probability_error_two_stage"])


if __name__ == "__main__":
    main()
