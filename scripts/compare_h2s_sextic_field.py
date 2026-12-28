"""Evaluate isolated H2S quartics using the sextic field on Oracle.

The comparison uses the canonical Bloch perturbation equations with a
harmonic oscillator closure and no variational diagonalization. Angular
word length and vibrational perturbation order have independent cutoffs.
"""

import argparse
from collections import defaultdict
from itertools import combinations_with_replacement
from math import factorial, prod
from pathlib import Path
import json
import socket

import numpy as np
from scipy.sparse import csr_matrix

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_rovib import reduce_watson_a, reduce_watson_a_series
from matrix_rovib.centrifugal_algebra import centrifugal_metric_vertices
from matrix_rovib.ram import CM1_TO_MHZ
from matrix_trinity.normal_rovib import contract_normal_operators
from matrix_trinity.occupation_operators import ladder_polynomial_from_qp
from matrix_trinity.rectilinear_rovibrational import rectilinear_kinetic_taylor


def effective_words(omega, vertices, target, perturbation_cutoff, angular_cutoff, shell):
    occupations = sorted({tuple(np.bincount(word, minlength=3))
                          for n in range(shell+1)
                          for word in combinations_with_replacement(range(3), n)})
    index = occupations.index(target)
    outside = np.delete(np.arange(len(occupations)), index)
    gap = (np.asarray(target) - np.asarray(occupations)[outside]) @ omega
    if np.any(abs(gap) < .01):
        raise ValueError("the isolated level requires a coupled vibrational model")
    budget = perturbation_cutoff + angular_cutoff

    def empty():
        return [dict() for _ in range(budget+1)]

    def key_product(left, right):
        p = left[0] + right[0]
        if p <= perturbation_cutoff and len(left[1]) + len(right[1]) <= angular_cutoff:
            return p, left[1] + right[1]
        return None

    pp, pq, qp, qq = empty(), empty(), empty(), empty()
    combined = {}
    for order, word, operator in vertices:
        key = (order, word)
        combined[key] = combined[key] + operator if key in combined else operator
    for (order, word), operator in combined.items():
        if order > perturbation_cutoff or len(word) > angular_cutoff:
            continue
        key = order, word
        grade = order+len(word)
        matrix, = contract_normal_operators((operator,), occupations)
        matrix[abs(matrix) < 1e-16] = 0
        if matrix[index, index]:
            pp[grade][key] = matrix[index, index]
        if np.any(matrix[index, outside]):
            pq[grade][key] = matrix[index, outside]
        if np.any(matrix[outside, index]):
            qp[grade][key] = matrix[outside, index]
        block = csr_matrix(matrix[np.ix_(outside, outside)])
        if block.nnz:
            qq[grade][key] = block

    k, chi = empty(), empty()
    for grade in range(1, budget+1):
        folded = defaultdict(complex, pp[grade])
        for s in range(1, grade):
            for left, a in pq[s].items():
                for right, b in chi[grade-s].items():
                    if (key := key_product(left, right)) is not None:
                        folded[key] += a @ b
        k[grade] = {key: value for key, value in folded.items() if abs(value) >= 1e-16}
        rhs = {key: value.copy() for key, value in qp[grade].items()}
        for s in range(1, grade):
            for left, a in qq[s].items():
                for right, b in chi[grade-s].items():
                    if (key := key_product(left, right)) is not None:
                        rhs[key] = rhs.get(key, 0) + a @ b
            for left, a in chi[grade-s].items():
                for right, b in k[s].items():
                    if (key := key_product(left, right)) is not None:
                        rhs[key] = rhs.get(key, 0) - b * a
        chi[grade] = {key: value / gap for key, value in rhs.items() if np.max(abs(value)) >= 1e-16}

    # M = I + chi†chi, H = M^(1/2) K M^(-1/2).
    wave = {key: value for block in chi for key, value in block.items()}
    correction = defaultdict(complex)
    for (p, word), a in wave.items():
        for right, b in wave.items():
            if (key := key_product((p, word[::-1]), right)) is not None:
                correction[key] += np.vdot(a, b)

    def multiply(left, right):
        result = defaultdict(complex)
        for a, x in left.items():
            for b, y in right.items():
                if (key := key_product(a, b)) is not None:
                    result[key] += x*y
        return result

    def binomial(exponent):
        terms = defaultdict(complex, {(0, ()): 1.})
        power, factor = dict(terms), 1.
        for n in range(1, budget//2 + 1):
            power = multiply(power, correction)
            factor *= (exponent - n + 1) / n
            for key, value in power.items():
                terms[key] += factor * value
        return terms

    folded = {key: value for block in k for key, value in block.items()}
    raw = multiply(multiply(binomial(.5), folded), binomial(-.5))
    hermiticity = max(abs(value - raw.get((order, word[::-1]), 0.).conjugate())
                      for (order, word), value in raw.items())
    if hermiticity > 1e-7:
        raise ValueError(f"rotational expansion lacks Hermiticity: {hermiticity:g} cm^-1")
    result = defaultdict(dict)
    for (order, word), value in raw.items():
        symmetric = .5*(value + raw.get((order, word[::-1]), 0.).conjugate())
        if abs(symmetric) >= 1e-16:
            result[order].setdefault(len(word), {})[word] = symmetric * CM1_TO_MHZ
    return result


def h2s_metric_symmetry(kinematics):
    """Parity under the two reflections of H2S in its principal-axis frame."""
    s, h1, h2 = kinematics.coordinates_principal_A
    plane = np.cross(h1-s, h2-s)
    exchange = h1-h2
    plane /= np.linalg.norm(plane)
    exchange /= np.linalg.norm(exchange)
    polar_exchange = np.eye(3)-2*np.outer(exchange, exchange)
    modes = kinematics.modes_principal_mw
    mode_exchange = np.sign(np.einsum("ijk,ijk->i", modes, modes[:, [0, 2, 1]] @ polar_exchange))
    exchange_parity = np.r_[mode_exchange, np.sign(-np.diag(polar_exchange))]
    plane_parity = np.r_[np.ones(3), np.sign(2*plane**2-1)]
    return mode_exchange, np.outer(exchange_parity, exchange_parity), np.outer(plane_parity, plane_parity)==1


def run(field, taylor_order, angular_order, shell):
    omega = field["frequencies_cm"]
    if "metric_coefficients_cm" in field:
        coordinate_id = "h2s-internal-squared-distances"
        indices = [tuple(int(i) for i in row if i >= 0) for row in field["metric_indices"]]
        metric = dict(zip(indices, field["metric_coefficients_cm"], strict=True))
        scalar = dict(zip(indices, field["scalar_coefficients_cm"], strict=True))
        mechanical = centrifugal_metric_vertices(
            omega, metric, scalar, coordinate_id=coordinate_id, taylor_order=taylor_order,
        )
    else:
        coordinate_id = "h2s-rectilinear"
        kinetic = rectilinear_kinetic_taylor(field["geometry_bohr"] * BOHR_TO_ANGSTROM,
            field["masses_amu"], field["modes_mw"], omega, maximum_order=taylor_order)
        mode_exchange, exchange_mask, plane_mask = h2s_metric_symmetry(kinetic.kinematics)
        metric = {}
        scalar = {}
        for modes, block in kinetic.metric_cm.items():
            parity = np.prod(mode_exchange[list(modes)])
            metric[modes] = np.where((exchange_mask*parity==1) & plane_mask, block, 0.)
            scalar[modes] = kinetic.podolsky_cm[modes] if parity == 1 else 0.
        mechanical = centrifugal_metric_vertices(
            omega, metric, scalar, coordinate_id=coordinate_id, taylor_order=taylor_order,
        )
    positions = list(field["powers"])
    all_results = []
    for derivatives in field["derivatives_cm"]:
        chemical = []
        for degree in range(3, taylor_order+3):
            terms = [
                (derivative / prod(factorial(n) for n in powers),
                 tuple(("q", i) for i, n in enumerate(powers) for _ in range(n)))
                for powers, derivative in zip(positions, derivatives, strict=True) if sum(powers) == degree
            ]
            if terms:
                chemical.append((degree-2, (), ladder_polynomial_from_qp(3, terms, coordinate_id=coordinate_id)))
        results = []
        evaluated_first = []
        for occupation in ((0, 0, 0), (1, 0, 0)):
            raw = effective_words(omega, (*mechanical, *chemical), occupation,
                                  taylor_order, angular_order, shell)
            series = reduce_watson_a_series(raw, taylor_order=taylor_order, maximum_order=angular_order)
            arrays = [order.coefficients()[4:] / CM1_TO_MHZ for order in series.orders]
            summed = defaultdict(lambda: defaultdict(complex))
            for angular in raw.values():
                for grade, words in angular.items():
                    for word, coefficient in words.items():
                        summed[grade][word] += coefficient
            evaluated_first.append(reduce_watson_a(
                summed, maximum_order=angular_order,
            ).coefficients()[4:] / CM1_TO_MHZ)
            print(f"reduced {occupation}, shell={shell}", flush=True)
            results.append(np.array(arrays))
        converted = np.array(results)
        converted[:, :, :5] *= -1
        evaluated = np.asarray(evaluated_first)
        evaluated[:, :5] *= -1
        all_results.append({
            "ground_by_taylor_order": converted[0].tolist(),
            "bend_by_taylor_order": converted[1].tolist(),
            "bend_minus_ground_by_taylor_order": (converted[1]-converted[0]).tolist(),
            "evaluated_before_rotational_reduction": {
                "ground": evaluated[0].tolist(), "bend": evaluated[1].tolist(),
                "bend_minus_ground": (evaluated[1]-evaluated[0]).tolist(),
            },
        })
    return all_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--angular-order", type=int, default=4)
    parser.add_argument("--shell", type=int, default=7)
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("Oracle is required for this benchmark")
    if args.shell < 1 + 3*args.order//2:
        raise ValueError("shell does not include the closed perturbation paths")
    with np.load(args.field) as field:
        results = run(field, args.order, args.angular_order, args.shell)
    args.output.write_text(json.dumps({"results": results, "taylor_order": args.order,
                                      "angular_order": args.angular_order, "shell": args.shell}, indent=2)+"\n")


if __name__ == "__main__":
    main()
