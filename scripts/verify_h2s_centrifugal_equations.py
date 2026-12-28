"""Independent transcription of the centrifugal Communication and SI equations."""

from collections import defaultdict
from functools import cache
from itertools import product
from math import factorial, prod
from pathlib import Path
import argparse
import hashlib
import json
import socket
import numpy as np
from scipy.sparse import csr_matrix

P, N, ZMAX = 6, 8, 7
ZERO = (0, 0, 0)
GROUPS = sorted(product(range(P + 1), range(N + 1)), key=sum)
POW3 = [3**g for g in range(N + 1)]
QUARTIC = ["Delta_J", "Delta_JK", "Delta_K", "delta_J", "delta_K"]
OCTIC = ["L_J", "L_JJK", "L_JK", "L_KKJ", "L_K", "l_J", "l_JK", "l_KJ", "l_K"]


def rectilinear(field, kappa):
    mass = field["masses_amu"]
    xyz = field["geometry_bohr"]
    xyz = xyz - np.average(xyz, weights=mass, axis=0)
    inertia = np.eye(3) * np.sum(mass[:, None] * xyz**2) - xyz.T @ (mass[:, None] * xyz)
    _, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    xyz = xyz @ axes
    modes = field["modes_mw"] @ axes
    omega = field["frequencies_cm"]
    tangent = (
        modes * np.sqrt(kappa / omega)[:, None, None] / np.sqrt(mass)[None, :, None]
    )
    unit = np.eye(3)[:, None, :]
    vel = {ZERO: np.concatenate((tangent, np.cross(unit, xyz)))}
    for i, power in enumerate(np.eye(3, dtype=int)):
        vel[tuple(power)] = np.concatenate(
            (np.zeros_like(tangent), np.cross(unit, tangent[i]))
        )
    gram = defaultdict(lambda: np.zeros((6, 6)))
    for u, v in product(vel, repeat=2):
        gram[tuple(np.add(u, v))] += np.einsum("aic,i,bic->ab", vel[u], mass, vel[v])
    inv = np.linalg.inv(gram.pop(ZERO))
    assert np.allclose((kappa * inv)[:3, :3], np.diag(omega), atol=1e-7)
    terms = sorted((p for p in product(range(P + 1), repeat=3) if sum(p) <= P), key=sum)
    metric = {ZERO: kappa * inv}
    for w in terms[1:]:
        metric[w] = -inv @ sum(
            m @ metric[tuple(np.subtract(w, u))]
            for u, m in gram.items()
            if all(a >= b for a, b in zip(w, u))
        )
    s, h1, h2 = xyz
    normal = np.cross(h1 - s, h2 - s)
    normal /= np.linalg.norm(normal)
    exchange = (h1 - h2) / np.linalg.norm(h1 - h2)
    reflect = np.eye(3) - 2 * np.outer(exchange, exchange)
    mode_sign = np.sign(np.einsum("mij,mij->m", modes, modes[:, [0, 2, 1]] @ reflect))
    sym = np.r_[mode_sign, -np.sign(np.diag(reflect))]
    plane = np.r_[np.ones(3), np.sign(2 * normal**2 - 1)]
    for w, g in metric.items():
        g = (g + g.T) / 2
        mask = (np.outer(sym, sym) * prod(mode_sign**w) == 1) & (
            np.outer(plane, plane) == 1
        )
        metric[w] = np.where(mask, g, 0)
    return metric, {w: -np.trace(g[3:, 3:]) / 8 for w, g in metric.items()}


def read_tensors(path, kappa):
    with np.load(path) as f:
        omega = f["frequencies_cm"]
        potential = {
            tuple(p): v / prod(factorial(i) for i in p)
            for p, v in zip(f["powers"], f["derivatives_cm"][0])
        }
        if "metric_indices" in f:
            idx = [
                tuple(row.tolist().count(i) for i in range(3))
                for row in f["metric_indices"]
            ]
            metric = dict(zip(idx, f["metric_coefficients_cm"]))
            scalar = dict(zip(idx, f["scalar_coefficients_cm"]))
        else:
            metric, scalar = rectilinear(f, kappa)
    return omega, potential, metric, scalar


@cache
def ladder(qp):
    if not qp:
        return ((ZERO, ZERO, 1 + 0j),)
    prefix, (kind, i) = qp[:-1], qp[-1]
    result = defaultdict(complex)
    factor = (1j if kind == "p" else 1) / np.sqrt(2)
    for r, s, v in ladder(prefix):
        rr, ss = list(r), list(s)
        rr[i] += 1
        ss[i] += 1
        result[tuple(rr), s] += factor * v
        result[r, tuple(ss)] += (-factor if kind == "p" else factor) * v
        if s[i]:
            ss[i] -= 2
            result[r, tuple(ss)] += factor * v * s[i]
    return tuple((r, s, v) for (r, s), v in result.items() if v)


def vertices(potential, metric, scalar):
    labels = defaultdict(lambda: defaultdict(complex))

    def add(order, word, qp, factor):
        if factor:
            for r, s, v in ladder(qp):
                labels[order, word][r, s] += v * factor

    def qword(p):
        return tuple(("q", i) for i, n in enumerate(p) for _ in range(n))

    for p, v in potential.items():
        add(sum(p) - 2, (), qword(p), v)
    for p, g in metric.items():
        order, q = sum(p), qword(p)
        for a, b in product(range(3), repeat=2):
            add(order, (a, b), q, g[3 + a, 3 + b] / 2)
            if order:
                add(order, (), (("p", a),) + q + (("p", b),), g[a, b] / 2)
                add(order, (b,), (("p", a),) + q, g[a, 3 + b] / 2)
                add(order, (b,), q + (("p", a),), g[a, 3 + b] / 2)
        if order + 2 <= P:
            add(order + 2, (), q, scalar[p])
    return labels


def closed_moments(omega, labels, target):
    # Group words by excursions between returns to d=0. Away from the target
    # denominator coefficients are [z^k](D+z)^-1. Their geometric convolution
    # is exactly the SI complete homogeneous sum B_a.
    shifts = [
        tuple(np.subtract(n, target))
        for n in product(range(11), repeat=3)
        if sum(n) <= sum(target) + 3 * P // 2 and n != target
    ]
    positions = {d: i + 1 for i, d in enumerate(shifts)}
    positions[ZERO] = 0
    all_shifts = [ZERO, *shifts]
    gap = -np.array(shifts) @ omega
    sector = [
        np.flatnonzero(np.sum(np.abs(shifts), axis=1) <= 3 * min(p, P - p))
        for p in range(P + 1)
    ]
    blocks = {}
    for (p, w), terms in labels.items():
        matrix = defaultdict(complex)
        for (r, s), value in terms.items():
            if not value:
                continue
            for i, d in enumerate(all_shifts):
                n = tuple(a + b for a, b in zip(d, target))
                if any(k < k0 for k, k0 in zip(n, s)):
                    continue
                end = tuple(a + b - c for a, b, c in zip(d, r, s))
                if end in positions:
                    matrix[positions[end], i] += value * prod(
                        factorial(k) // factorial(k - k0) for k, k0 in zip(n, s)
                    )
        ij = [(i, j, v) for (i, j), v in matrix.items() if abs(v) > 1e-15]
        if ij:
            rr, cc, vv = zip(*ij)
            m = csr_matrix((vv, (rr, cc)), shape=(len(all_shifts),) * 2)
            word_index = sum(x * 3 ** (len(w) - i - 1) for i, x in enumerate(w))
            blocks[p, w] = (word_index, m)
    wave, sigma = {}, {}
    for p, g in GROUPS[1:]:
        ns = sector[p]
        maxz = 1 + (P + N - p - g) // 2
        direct = np.zeros((maxz + 1, POW3[g]), complex)
        cur = np.zeros((maxz + 1, POW3[g], len(ns)), complex)
        for (deg, w), (idx, m) in blocks.items():
            ang = len(w)
            if deg > p or ang > g:
                continue
            pp, gg = p - deg, g - ang
            sl = slice(idx * POW3[gg], (idx + 1) * POW3[gg])
            if (pp, gg) == (0, 0):
                direct[0, idx] += m[0, 0]
                if len(ns):
                    cur[0, idx, :] += m[ns + 1, 0].toarray().ravel()
            elif (pp, gg) in wave:
                prior = wave[pp, gg][: maxz + 1]
                old = sector[pp] + 1
                flat = prior.reshape(-1, len(old))
                exit_row = m[0, old]
                if exit_row.nnz:
                    direct[:, sl] += (exit_row @ flat.T).reshape(maxz + 1, POW3[gg])
                qm = m[ns + 1, :][:, old]
                if qm.nnz:
                    cur[:, sl, :] += (qm @ flat.T).T.reshape(
                        maxz + 1, POW3[gg], len(ns)
                    )
        if np.any(direct):
            sigma[p, g] = direct
        if cur.size and np.any(cur):
            assert np.all(abs(gap[ns]) > 0.01)
            for z in range(maxz + 1):
                if z:
                    cur[z] -= cur[z - 1]
                cur[z] /= gap[ns]
            wave[p, g] = cur
        # The smallest nonzero self-energy word has combined grade two.
        if p + g == 1 and np.any(direct):
            raise ValueError("the grade-one diagonal must vanish")
    del wave

    def polynomial_product(a, b):
        out = {}
        for (p, g), x in a.items():
            for (q, h), y in b.items():
                key = p + q, g + h
                if key[0] > P or key[1] > N:
                    continue
                val = np.multiply.outer(x, y).ravel()
                if key in out:
                    out[key] += val
                else:
                    out[key] = val
        return out

    # m excursions leave m+1 returns to the target in the full resolvent.
    # S is the z^-1 residue and T the z^-2 residue before inverse-root dressing.
    one = {(0, 0): np.ones(1, complex)}
    accum = {(0, 0): one}
    S, T = {}, {}
    degs = [
        {k: v[z] for k, v in sigma.items() if z < len(v) and np.any(v[z])}
        for z in range(ZMAX + 1)
    ]
    for m in range(1, (P + N) // 2 + 1):
        nxt = {}
        for (_, z), old in accum.items():
            for k in range(ZMAX + 1 - z):
                value = polynomial_product(degs[k], old)
                dest = nxt.setdefault((m, z + k), {})
                for d, c in value.items():
                    if d in dest:
                        dest[d] += c
                    else:
                        dest[d] = c
        for z, output in ((m, S), (m - 1, T)):
            for d, c in nxt.get((m, z), {}).items():
                if d in output:
                    output[d] += c
                else:
                    output[d] = c.copy()
        accum = nxt
    factor, power = 1.0, one
    inv = {k: v.copy() for k, v in one.items()}
    for n in range(1, (P + N) // 2 + 1):
        factor *= -(2 * n - 1) / (2 * n)
        power = polynomial_product(power, S)
        for d, c in power.items():
            if d in inv:
                inv[d] += factor * c
            else:
                inv[d] = factor * c
    return polynomial_product(polynomial_product(inv, T), inv)


@cache
def ordered(word):
    for i, (a, b) in enumerate(zip(word, word[1:])):
        if a > b:
            corrections = {(1, 0): (-1, 1), (2, 0): (1, 2), (2, 1): (-2, 0)}
            factor, axis = corrections[a, b]
            left, right = word[:i], word[i + 2 :]
            out = dict(ordered(left + (b, a) + right))
            for w, c in ordered(left + (axis,) + right):
                out[w] = out.get(w, 0) + factor * c
            return tuple((w, c) for w, c in out.items() if c)
    return ((word, 1),)


def plus(out, value, scale=1):
    for w, c in value.items():
        if c:
            out[w] = out.get(w, 0) + scale * c
    return out


def mul(a, b):
    out = defaultdict(complex)
    for x, c in a.items():
        for y, d in b.items():
            if c and d:
                for w, k in ordered(x + y):
                    out[w] += c * d * k
    return {w: c for w, c in out.items() if c}


def bracket(a, b):
    return plus(mul(a, b), mul(b, a), -1)


UNIT = {(): 1}
A = {(0,): 1}
B = {(1,): 0.5, (2,): 0.5}
C = {(1,): 0.5j, (2,): -0.5j}
AXES = A, B, C
SQUARE = [mul(x, x) for x in AXES]
J2 = plus(plus({}, SQUARE[0]), plus(dict(SQUARE[1]), SQUARE[2]))
Y = plus(dict(SQUARE[1]), SQUARE[2], -1)


@cache
def ang_power(base, n):
    return mul(ang_power(base, n - 1), (J2, A)[base]) if n else UNIT


@cache
def cart(word):
    return mul(cart(word[:-1]), AXES[word[-1]]) if word else UNIT


@cache
def weyl(p):
    if not sum(p):
        return UNIT
    out = {}
    for i, k in enumerate(p):
        if k:
            smaller = tuple(n - (j == i) for j, n in enumerate(p))
            plus(out, mul(AXES[i], weyl(smaller)), k / sum(p))
    return out


def contact(raw, evaluate_first=False):
    h = {key: {} for key in GROUPS}
    for (p, g), row in raw.items():
        group = (0 if evaluate_first else p, g)
        for w, c in zip(product(range(3), repeat=g), row):
            if c:
                plus(h[group], cart(w), c)
    ps = 1 if evaluate_first else P + 1
    rigid = [h[p, 2] for p in range(ps)]
    basis = [UNIT, *SQUARE]
    for grade in range(3, N + 1):
        n = grade // 2
        if grade % 2 == 0:
            basis.extend(
                mul(ang_power(0, n - k), ang_power(1, 2 * k)) for k in range(n + 1)
            )
            basis.extend(
                mul(
                    ang_power(0, n - k - 1),
                    plus(mul(ang_power(1, 2 * k), Y), mul(Y, ang_power(1, 2 * k))),
                )
                for k in range(n)
            )
        generators = [
            {w: 1j * c for w, c in weyl((a, b, d - a - b)).items()}
            for d in range(1, 2 * n, 2)
            for a in range(d + 1)
            for b in range(d - a + 1)
        ]
        columns = [*basis, *(bracket(k, rigid[0]) for k in generators)]
        rows = sorted(
            {w for column in columns for w, c in column.items() if abs(c) > 1e-13}
            | {w for p in range(ps) for w in h[p, grade]}
        )
        matrix = np.array([[x.get(w, 0) for x in columns] for w in rows])
        matrix = np.vstack((matrix.real, matrix.imag))
        norm = np.linalg.norm(matrix, axis=0)
        scaled = matrix / norm
        before = {key: val.copy() for key, val in h.items()}
        applied = []
        for p in range(ps):
            rhs = h[p, grade].copy()
            for q, k in enumerate(applied):
                plus(rhs, bracket(k, rigid[p - q]), -1)
            missing = max((abs(c) for w, c in rhs.items() if w not in rows), default=0)
            if missing > 1e-10:
                raise ValueError(f"Missing contact rows: {missing}")
            target = np.array([rhs.get(w, 0) for w in rows])
            target = np.r_[target.real, target.imag]
            u, _, rank, _ = np.linalg.lstsq(scaled, target, rcond=1e-12)
            assert rank == len(columns), (grade, rank, len(columns))
            err = np.max(abs(scaled @ u - target))
            if err > 1e-10:
                raise ValueError(
                    f"Contact residual {err} at Taylor {p} angular {grade}"
                )
            u /= norm
            reduced = {}
            for weight, w in zip(u, basis):
                plus(reduced, w, weight)
            h[p, grade] = reduced
            k = {}
            for weight, w in zip(u[len(basis) :], generators):
                plus(k, w, weight)
            applied.append(k)
        step = grade - 2
        for g in range(grade + 1, N + 1):
            for m in range(1, (g - 2) // step + 1):
                if g - m * step < 2:
                    continue
                series = [before[p, g - m * step] for p in range(ps)]
                for _ in range(m):
                    next_series = []
                    for p in range(ps):
                        value = {}
                        for q in range(p + 1):
                            plus(value, bracket(applied[q], series[p - q]))
                        next_series.append(value)
                    series = next_series
                for p, val in enumerate(series):
                    plus(h[p, g], val, (-1) ** m / factorial(m))
    return h


def extract(h, p):
    total = {}
    for g in range(9):
        plus(total, h[p, g])

    def k(a, b, c):
        return total.get((0,) * a + (1,) * b + (2,) * c, 0).real

    a0, a1, a2, a3, a4 = [k(2 * i, 4 - i, 4 - i) for i in range(5)]
    b0, b1, b2, b3 = [k(2 * i, 3 - i, 5 - i) for i in range(4)]
    octic = [
        a0,
        a1 - 4 * a0,
        a2 - 3 * a1 + 6 * a0,
        a3 - 2 * a2 + 3 * a1 - 4 * a0,
        a4 - a3 + a2 - a1 + a0,
        b0,
        b1 - 3 * b0,
        b2 - 2 * b1 + 3 * b0,
        b3 - b2 + b1 - b0,
    ]

    def subtract(n, diagonal, asymmetry):
        for i, c in enumerate(diagonal):
            plus(total, mul(ang_power(0, n - i), ang_power(1, 2 * i)), -c)
        for i, c in enumerate(asymmetry):
            z = ang_power(1, 2 * i)
            plus(total, mul(ang_power(0, n - i - 1), plus(mul(z, Y), mul(Y, z))), -c)

    subtract(4, octic[:5], octic[5:])
    c0, c1, c2, c3 = [k(2 * i, 3 - i, 3 - i) for i in range(4)]
    e0, e1, e2 = [k(2 * i, 2 - i, 4 - i) for i in range(3)]
    sextic = [
        c0,
        c1 - 3 * c0,
        c2 - 2 * c1 + 3 * c0,
        c3 - c2 + c1 - c0,
        e0,
        e1 - 2 * e0,
        e2 - e1 + e0,
    ]
    subtract(3, sextic[:4], sextic[4:])
    a, b, c, d, e = k(0, 2, 2), k(2, 1, 1), k(4, 0, 0), k(0, 1, 3), k(2, 0, 2)
    quartic = [-a, 2 * a - b, -c + b - a, -d, d - e]
    return [*quartic, *sextic, *octic]


def compare(path, reference, kappa):
    omega, *tensors = read_tensors(path, kappa)
    labels = vertices(*tensors)
    checks = {}
    actual = {}
    for label, occupation in [("ground", (0, 0, 0)), ("bend", (1, 0, 0))]:
        raw = closed_moments(omega, labels, occupation)
        print(path.name, label, "closed contractions", flush=True)
        h = contact(raw)
        actual[label + "_by_taylor_order"] = np.array(
            [extract(h, p) for p in range(P + 1)]
        )
        actual["evaluated_" + label] = np.array(
            extract(contact(raw, evaluate_first=True), 0)
        )
        print(path.name, label, "Watson coefficients", flush=True)
    actual["bend_minus_ground_by_taylor_order"] = (
        actual["bend_by_taylor_order"] - actual["ground_by_taylor_order"]
    )
    actual["evaluated_bend_minus_ground"] = (
        actual["evaluated_bend"] - actual["evaluated_ground"]
    )
    for name, array in actual.items():
        ref = (
            reference["evaluated_before_rotational_reduction"][
                name.removeprefix("evaluated_")
            ]
            if name.startswith("evaluated_")
            else reference[name]
        )
        error = array - np.array(ref)
        checks[name] = {
            "quartic": float(np.max(abs(error[..., :5]))),
            "octic": float(np.max(abs(error[..., 12:]))),
        }
    return {
        "tensor_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checks_cm-1": checks,
        "quartic_bend_shift_cm-1": dict(
            zip(QUARTIC, actual["bend_minus_ground_by_taylor_order"].sum(axis=0)[:5])
        ),
        "octic_ground_cm-1": dict(
            zip(OCTIC, actual["ground_by_taylor_order"].sum(axis=0)[12:])
        ),
        "octic_bend_cm-1": dict(
            zip(OCTIC, actual["bend_by_taylor_order"].sum(axis=0)[12:])
        ),
        "evaluated_octic_ground_cm-1": dict(
            zip(OCTIC, actual["evaluated_ground"][12:])
        ),
        "evaluated_octic_bend_cm-1": dict(zip(OCTIC, actual["evaluated_bend"][12:])),
        "evaluated_octic_bend_shift_cm-1": dict(
            zip(OCTIC, actual["evaluated_bend_minus_ground"][12:])
        ),
        "evaluated_quartic_bend_shift_cm-1": dict(
            zip(QUARTIC, actual["evaluated_bend_minus_ground"][:5])
        ),
    }


def main():
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("Run on Oracle")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("field", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--kappa", type=float, required=True)
    args = p.parse_args()
    ref = json.loads(args.reference.read_text())
    assert (ref["taylor_order"], ref["angular_order"]) == (P, N)
    result = compare(args.field, ref["results"][0], args.kappa)
    result.update(
        host=socket.getfqdn(),
        field=args.field.name,
        reference=args.reference.name,
        taylor_order=P,
        angular_order=N,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
