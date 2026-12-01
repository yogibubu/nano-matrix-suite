#!/usr/bin/env python3
"""Small, fixed numerical qualification of the two-stage pair ansatz.

The eigensolver and assignment are independent references in this script only.
There are no molecular calculations, fitted constants, parameter tuning, or
automatic additional stages when an example fails.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(p) for p in sorted((ROOT/"packages").glob("*/src"))]
from matrix_trinity.hdc_pair_composition import compose_hdc_pairs


def model(diagonal, edges):
    diagonal = np.asarray(diagonal, float)
    v = np.zeros((len(diagonal), len(diagonal)), complex)
    for a, b, z in edges:
        v[b, a] = z
        v[a, b] = np.conjugate(z)
    return diagonal, v


def match(reference, approximate):
    overlaps = abs(reference.conj().T @ approximate)**2
    rows, cols = linear_sum_assignment(-overlaps)
    order = cols[np.argsort(rows)]
    return order, overlaps[np.arange(len(order)), order]


def metrics(result):
    h = result.pair_hamiltonian_cm
    energies, ref = np.linalg.eigh(h)  # Independent physical reference only.
    order, fidelities = match(ref, result.rotation)
    order1, fidelities1 = match(ref, result.first_rotation)
    source = np.array([1.] + [(.3j if i % 2 else .2)/i
                             for i in range(1, len(h))], complex)
    source /= np.linalg.norm(source)
    exact_p = abs(ref.conj().T @ source)**2
    approx_p = abs(result.rotation[:, order].conj().T @ source)**2
    first_p = abs(result.first_rotation[:, order1].conj().T @ source)**2
    o = np.outer(source, source.conjugate())
    tensor = np.stack((o, 1j*o, o.T))
    got = result.transform_property(tensor)
    expected = np.stack([result.rotation.conj().T @ c @ result.rotation for c in tensor])
    return dict(
        reference_energies_cm=energies.tolist(),
        minimum_projector_fidelity_first_stage=float(min(fidelities1)),
        minimum_projector_fidelity_two_stage=float(min(fidelities)),
        maximum_absolute_line_probability_error_first_stage=float(max(abs(exact_p-first_p))),
        maximum_absolute_line_probability_error_two_stage=float(max(abs(exact_p-approx_p))),
        source_probability_sum_error=float(abs(np.sum(approx_p)-1)),
        tensor_transformation_error=float(np.linalg.norm(got-expected)),
        diagnostics=result.diagnostics,
    )


def projectors_in_reference_order(reference, u):
    order, _ = match(reference, u)
    return np.stack([np.outer(u[:, i], u[:, i].conjugate()) for i in order])


def qualify():
    cases = []

    def add(name, diagonal, edges, **kwargs):
        e, v = model(diagonal, edges)
        result = compose_hdc_pairs(e, v, **kwargs)
        baseline = compose_hdc_pairs(e, v, ansatz="bare", **kwargs)
        frozen = compose_hdc_pairs(e, v, ansatz="collective", **kwargs)
        cases.append(dict(name=name, **metrics(result), bare_composition=metrics(baseline),
                          frozen_collective_composition=metrics(frozen)))
        return result

    add("isolated_dc_pair", [0, 2], [(0, 1, .4)])
    add("isolated_complex_resonant_dc_pair", [0, 0], [(0, 1, .4*np.exp(.7j))])
    supplied = add("isolated_supplied_shift_not_new_scalar_model", [0, 2], [(0, 1, .4)],
                   pair_shifts_cm=np.array([[0., .1], [.1, 0.]]))
    prescribed = np.array([-.1, 2.1])
    completed, energy_check = supplied.complete_prescribed_energies(prescribed)
    energy_check["prescribed_eigenpair_residual_cm"] = float(np.linalg.norm(
        completed @ supplied.rotation-supplied.rotation*prescribed))
    add("two_disjoint_pairs", [0, 2, 5, 7], [(0, 1, .4), (2, 3, .6j)],
        blocks=(0, 0, 1, 1))
    add("nonresonant_chain", [0, 2, 5], [(0, 1, .4), (1, 2, .3)])
    add("resonant_chain", [0, .1, .2], [(0, 1, .3), (1, 2, .25)])
    add("resonant_star", [0, 0, 0], [(0, 1, .3), (0, 2, .4)])
    triangle = add("resonant_triangle", [0, .1, .2],
                   [(0, 1, .3), (0, 2, .15), (1, 2, .25)])
    complex_result = add("complex_resonant_triangle", [0, .1, .2],
                         [(0, 1, .3), (0, 2, .15j), (1, 2, .25)])
    add("four_state_loop", [0, .1, .2, .3],
        [(0, 1, .2), (1, 2, .25), (2, 3, .3), (0, 3, .1j)])

    # Non-Abelian partner factorization: a scalar block h_mult tensor I_d.
    base_e, base_v = model([0, 2], [(0, 1, .4j)])
    base = compose_hdc_pairs(base_e, base_v)
    repeated = compose_hdc_pairs(np.repeat(base_e, 2), np.kron(base_v, np.eye(2)),
                                 blocks=(0, 1, 0, 1))
    partner_error = float(np.linalg.norm(repeated.rotation-np.kron(base.rotation, np.eye(2))))

    # Rephasing covariance, keeping the same support and pair order.
    phase = np.diag(np.exp(1j*np.array([.2, -.4, .7])))
    h = complex_result.pair_hamiltonian_cm
    rephased_h = phase.conj().T @ h @ phase
    v = rephased_h.copy()
    np.fill_diagonal(v, 0)
    rephased = compose_hdc_pairs(rephased_h.diagonal().real, v)
    back = phase @ rephased.rotation
    original_projectors = projectors_in_reference_order(complex_result.rotation,
                                                       complex_result.rotation)
    rephased_projectors = projectors_in_reference_order(complex_result.rotation, back)
    gauge_error = float(np.linalg.norm(original_projectors-rephased_projectors))

    # Pair order is part of the ansatz, not a converged invariant.
    h = triangle.pair_hamiltonian_cm
    v = h.copy()
    np.fill_diagonal(v, 0)
    reversed_result = compose_hdc_pairs(h.diagonal().real, v,
        pair_order=tuple(reversed(triangle.diagnostics["pair_order"])))
    a = projectors_in_reference_order(triangle.rotation, triangle.rotation)
    b = projectors_in_reference_order(triangle.rotation, reversed_result.rotation)
    order_effect = float(np.linalg.norm(a-b))

    # Shared-path coefficient; no parameter is adjusted to this example.
    scaling = []
    for lam in (.04, .02, .01):
        e, v = model([0, 2, 5], [(0, 1, .4*lam), (1, 2, .3*lam)])
        r = compose_hdc_pairs(e, v)
        _, ref = np.linalg.eigh(r.pair_hamiltonian_cm)
        first = (r.first_rotation[2, 0]*r.first_rotation[0, 0].conjugate()).real/lam**2
        second = (r.rotation[2, 0]*r.rotation[0, 0].conjugate()).real/lam**2
        exact = (ref[2, 0]*ref[0, 0].conjugate()).real/lam**2
        scaling.append(dict(coupling_scale=lam, first_stage_coefficient=float(first),
                            corrected_coefficient=float(second), reference_coefficient=float(exact),
                            perturbative_limit=.012))

    # Retain the original failure and a distinct, exactly resonant star case.
    def continuity_check(center, pair):
        center_values, center_ref = np.linalg.eigh(center)
        scan = []
        for step in (1e-3, 1e-6, 1e-9):
            approximate, baseline, reference = [], [], []
            for slope in (0., 1., -1., 10.):
                h = center.copy()
                a, b = pair
                h[a, b] = h[b, a] = step
                h[b, b] = center[b, b]+slope*step
                v = h.copy()
                np.fill_diagonal(v, 0)
                r = compose_hdc_pairs(h.diagonal(), v)
                old = compose_hdc_pairs(h.diagonal(), v, ansatz="bare")
                approximate.append(projectors_in_reference_order(center_ref, r.rotation))
                baseline.append(projectors_in_reference_order(center_ref, old.rotation))
                _, ref = np.linalg.eigh(h)
                reference.append(projectors_in_reference_order(center_ref, ref))
            span = lambda values: float(max(np.linalg.norm(a-b) for a in values for b in values))
            scan.append(dict(step=step, approximate_projector_span=span(approximate),
                             bare_projector_span=span(baseline), physical_projector_span=span(reference)))
        converges = scan[-1]["approximate_projector_span"] < 1e-6 and (
            scan[-1]["approximate_projector_span"] < scan[0]["approximate_projector_span"]*1e-3)
        return dict(status="tested_rays_converge" if converges else "continuity_test_failed",
                    physical_spectrum_at_center=center_values.tolist(), scan=scan,
                    global_continuity_proved=False)

    continuity = continuity_check(np.array([[0., 0., 1.], [0., 0., 0.], [1., 0., 2.]]), (0, 1))
    star_continuity = continuity_check(np.array([[0., .3, .4], [.3, 0., 0.], [.4, 0., 0.]]), (1, 2))

    # Negative controls reject invalid input instead of silently repairing it.
    invalid = []
    for name, diagonal, coupling, kwargs in (
        ("nonhermitian", [0., 1.], [[0., 1.], [0., 0.]], {}),
        ("unspecified_phase_at_positive_shift", [0., 1.], [[0., 0.], [0., 0.]],
         {"pair_shifts_cm": [[0., .1], [.1, 0.]]}),
        ("forbidden_sector_coupling", [0., 1.], [[0., .1], [.1, 0.]], {"blocks": (0, 1)}),
        ("imaginary_diagonal", [0., 1.+.1j], [[0., .1], [.1, 0.]], {}),
    ):
        try:
            compose_hdc_pairs(diagonal, coupling, **kwargs)
        except ValueError:
            invalid.append(dict(case=name, rejected=True))
        else:
            invalid.append(dict(case=name, rejected=False))

    return dict(
        status="pair_feedback_ansatz_qualified_on_fixed_models_not_global_proof",
        stages=2,
        reference_solver="numpy.linalg.eigh; qualification only",
        scalar_hdc_energies_revalidated=False,
        occupation_formula_derived=True,
        production_occupation_compiler_implemented=False,
        cases=cases,
        supplied_energy_check=energy_check,
        symmetry_partner_factorization_error=partner_error,
        diagonal_rephasing_projector_error=gauge_error,
        reversed_order_projector_difference=order_effect,
        shared_path_scaling=scaling,
        embedded_pair_continuity=continuity,
        resonant_star_continuity=star_continuity,
        invalid_inputs=invalid,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = qualify()
    source = ROOT/"packages/matrix-trinity/src/matrix_trinity/hdc_pair_composition.py"
    report["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    report["qualification_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["numpy_version"] = np.__version__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["status"])
    print("cases:", len(report["cases"]))
    print("maximum unitarity defect:", max(c["diagnostics"]["unitarity_frobenius"] for c in report["cases"]))
    print("shared-path coefficients:", report["shared_path_scaling"][-1])
    print("continuity limit:", report["embedded_pair_continuity"]["scan"][-1])
    print("report:", args.output)


if __name__ == "__main__":
    main()
