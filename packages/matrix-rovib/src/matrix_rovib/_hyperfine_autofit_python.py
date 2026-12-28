"""Independent Python implementation of the Link 717 blind-fit protocol."""

from dataclasses import asdict, replace
from itertools import combinations
import math

import numpy as np
from scipy.linalg import svd

from .native_rotor import (
    angular_momentum_operators,
    diagonalize_rotor,
    dipole_transition_matrix,
)
from .spectral_fit import FitVariable, _apply_variables
from .spin_hyperfine import solve_spin_hyperfine_rotor

ROT = ("A_MHz", "B_MHz", "C_MHz")


def _groups(peaks):
    groups = []
    for value in sorted(float(row["frequency_MHz"]) for row in peaks):
        if not groups or value - groups[-1][-1] > 1.15 or value - groups[-1][0] > 3.5:
            groups.append([])
        groups[-1].append(value)
    return np.array([np.mean(group) for group in groups])


def _rigid_catalog(rotor, dipole, jmax):
    blocks = [diagonalize_rotor(rotor, j) for j in range(jmax + 1)]
    energies = {}
    design = {}
    orders = []
    for block in blocks:
        j = block.J
        order = sorted(
            range(2 * j + 1),
            key=lambda k: j + block.assignments[k][0] - block.assignments[k][1],
        )
        orders.append(order)
        vectors = block.vectors
        grad = [
            np.sum(np.abs(operator @ vectors) ** 2, axis=0)
            for operator in angular_momentum_operators(j, rotor.representation)
        ]
        for k, label in enumerate(block.assignments):
            key = (j, *label[:2])
            energies[key] = block.energies_MHz[k]
            design[key] = np.array([entry[k] for entry in grad])
    frequencies, strengths, derivatives, labels = [], [], [], []
    for jl, left in enumerate(blocks):
        for ju in range(jl, min(jmax, jl + 1) + 1):
            right = blocks[ju]
            body = sum(
                dipole[k] * dipole_transition_matrix(jl, ju, axis, rotor.representation)
                for k, axis in enumerate("abc")
            )
            amp = np.abs(left.vectors.conj().T @ body @ right.vectors) ** 2
            for b, ku in enumerate(orders[ju]):
                for a, kl in enumerate(orders[jl]):
                    if (jl == ju and a >= b) or amp[kl, ku] <= 1e-16:
                        continue
                    u = (ju, *right.assignments[ku][:2])
                    lower = (jl, *left.assignments[kl][:2])
                    if energies[u] < energies[lower]:
                        u, lower = lower, u
                    freq = energies[u] - energies[lower]
                    if freq > 1e-8:
                        labels.append((u, lower))
                        frequencies.append(freq)
                        derivatives.append(design[u] - design[lower])
                        strengths.append(amp[kl, ku] * freq**2)
    return np.array(frequencies), np.array(derivatives), np.array(strengths), labels


def _group_scores(targets, predicted, sigma):
    predicted = np.atleast_2d(predicted)
    high = np.clip(np.searchsorted(targets, predicted), 1, len(targets) - 1)
    lo = high - 1
    index = np.where(
        abs(targets[lo] - predicted) <= abs(targets[high] - predicted), lo, high
    )
    distances = targets[index] - predicted
    weight = np.exp(-0.5 * (distances / sigma) ** 2)
    weight[abs(distances) > 4 * sigma] = 0.0
    best = np.zeros((len(predicted), len(targets)))
    np.maximum.at(best, (np.arange(len(predicted))[:, None], index), weight)
    return best.sum(axis=1)


def _refine_shift(target, f0, design, shift, domain):
    for sigma in (1.0, 0.55, 0.30):
        for _ in range(5):
            predicted = f0 + design @ shift
            near = abs(target[:, None] - predicted)
            index = np.argmin(near, axis=1)
            winners = {}
            for i, k in enumerate(index):
                residual = target[i] - predicted[k]
                if abs(residual) < 3 * sigma and (
                    k not in winners or abs(residual) < abs(winners[k])
                ):
                    winners[k] = residual
            if len(winners) < 6:
                break
            ii = sorted(winners)
            residuals = np.array([winners[k] for k in ii])
            jac = design[ii]
            weight = np.exp(-((residuals / sigma) ** 2))
            matrix = jac.T @ (weight[:, None] * jac)
            if np.linalg.cond(matrix, "fro") > 1e10:
                break
            step = np.linalg.solve(matrix, jac.T @ (weight * residuals))
            shift = np.clip(shift + step, -domain, domain)
    return shift


def _triplet_start(rotor, dipole, peaks, jmax):
    target = _groups(peaks)
    values = np.array([getattr(rotor, name) for name in ROT])
    if len(target) < 3:
        return values
    rigid = replace(
        rotor,
        quartic_MHz=(0.0,) * 5,
        sextic_MHz=(0.0,) * 7,
        octic_MHz=(0.0,) * 9,
        angular_terms_MHz=(),
    )
    f0, design, strengths, pairs = _rigid_catalog(rigid, dipole, jmax)
    if len(f0) < 3:
        return values
    delta = np.array([abs(u[1] - lower[1]) for u, lower in pairs])
    strengths[(f0 < target[0] - 250.0) | (f0 > target[-1] + 250.0) | (delta > 1)] = -1
    anchors = []
    counts = [0, 0]
    for k in np.argsort(strengths, kind="stable")[::-1]:
        if strengths[k] < 0:
            break
        family = int(delta[k] != 0)
        if counts[family] < 12 + 6 * family:
            anchors.append(k)
            counts[family] += 1
    asym = abs(design[:, 1] - design[:, 2])
    if anchors:
        asym[anchors] = -1.0
    asym[(strengths < 0) | (delta != 0)] = -1.0
    anchors += [k for k in np.argsort(-asym, kind="stable")[:8] if asym[k] >= 0]
    if len(anchors) < 3:
        return values
    domain = np.array([72.0, 16.0, 16.0])
    radii = np.array([1.0, 0.3, 0.3])
    windows = {
        k: np.flatnonzero(abs(target - f0[k]) <= abs(design[k]) @ domain + 2)
        for k in anchors
    }
    strong = strengths >= 0.003 * max(strengths)
    kept = []
    for triplet in combinations(anchors, 3):
        ii = list(triplet)
        neigh = [windows[k] for k in ii]
        if not all(len(w) for w in neigh):
            continue
        matrix = design[ii] * domain
        if abs(np.linalg.det(matrix)) < 1e-14 or np.linalg.cond(matrix, "fro") > 70:
            continue
        idx = np.array(np.meshgrid(*neigh, indexing="ij")).reshape(3, -1).T
        distinct = (
            (idx[:, 0] != idx[:, 1])
            & (idx[:, 0] != idx[:, 2])
            & (idx[:, 1] != idx[:, 2])
        )
        shifts = (target[idx[distinct]] - f0[ii]) @ np.linalg.inv(matrix).T
        shifts = shifts[np.max(abs(shifts), axis=1) <= 1] * domain
        if not len(shifts):
            continue
        scores = _group_scores(target, f0[strong] + shifts @ design[strong].T, 0.7)
        for score, shift in zip(scores, shifts, strict=True):
            if len(kept) == 80 and score <= kept[-1][0]:
                continue
            if any(
                val >= score and np.sum(((s - shift) / radii) ** 2) < 0.25
                for val, s in kept
            ):
                continue
            pos = next((k for k, (val, _) in enumerate(kept) if val < score), len(kept))
            kept.insert(pos, (score, shift))
            del kept[80:]
    best = -1
    start = values
    for _, shift in kept:
        trial = values + _refine_shift(target, f0, design, shift, domain)
        exact = replace(rigid, **dict(zip(ROT, trial, strict=True)))
        levels = {}
        for j in range(jmax + 1):
            block = diagonalize_rotor(exact, j)
            for e, label in zip(block.energies_MHz, block.assignments, strict=True):
                levels[j, *label[:2]] = e
        freqs = np.array([levels[u] - levels[lower] for u, lower in pairs])
        score = _group_scores(target, freqs, 0.45)[0]
        if score > best:
            best, start = score, trial
    return start


def _level_key(state):
    return (
        state["N"],
        state["Ka"],
        state["Kc"],
        state["two_F"],
        tuple(state["nuclear_path"]),
    )


def _fit_rows(
    rotor, model, variables, values, resolved, multiplets, jmax, extra_sigma=0.0, *, linear=False
):
    rows = sorted([*resolved, *multiplets], key=lambda row: row["peak"]["_input_order"])
    if not rows or not variables:
        return values
    parsed = [
        (_level_key(row["transition"]["upper"]), _level_key(row["transition"]["lower"]))
        for row in rows
    ]
    obs = np.array([row["peak"]["frequency_MHz"] for row in rows])
    sig = np.sqrt(
        [
            row["peak"]["uncertainty_MHz"] ** 2
            + extra_sigma**2
            + row.get("component_spread_MHz", 0.0) ** 2
            for row in rows
        ]
    )
    weights = np.array([row["peak"].get("weight", 1.0) for row in rows])
    scale = np.array([v.scale for v in variables])
    lower = [v.lower for v in variables]
    upper = [v.upper for v in variables]
    prior_sigma = np.array([v.prior_sigma or np.inf for v in variables])
    center = np.array(
        [v.prior_value if v.prior_value is not None else v.initial for v in variables]
    )

    def residual(x):
        params, spin = _apply_variables(rotor, model, variables, x)
        solution = solve_spin_hyperfine_rotor(
            params,
            spin,
            n_values=range(jmax + 2),
            assembly_backend="numpy",
            diagonalizer_backend="numpy",
            linear=linear,
        )
        levels = {
            (
                lower.N,
                lower.Ka,
                lower.Kc,
                lower.two_F,
                lower.nuclear_path,
            ): lower.energy_MHz
            for block in solution.blocks
            for lower in block.levels
        }
        predicted = np.array([levels[u] - levels[lower] for u, lower in parsed])
        return (obs - predicted) / sig

    def cost(x, res):
        return sum(weights * 18 * (np.sqrt(1 + (res / 3) ** 2) - 1)) + sum(
            ((x - center) / prior_sigma) ** 2
        )

    original = values.copy()
    derivatives = np.maximum(1e-6, 1e-4 * scale)
    for _ in range(10):
        current = residual(values)
        factor = np.sqrt(weights / np.sqrt(1 + (current / 3) ** 2))
        jac = np.empty((len(obs), len(values)))
        for j, delta in enumerate(derivatives):
            trial = values.copy()
            trial[j] += delta
            plus = residual(trial)
            trial[j] -= 2 * delta
            minus = residual(trial)
            jac[:, j] = (minus - plus) * scale[j] * factor / (2 * delta)
        matrix = np.vstack((jac, np.diag(scale / prior_sigma)))
        right = np.r_[current * factor, (center - values) / prior_sigma]
        u, s, vt = svd(matrix, full_matrices=False, lapack_driver="gesdd")
        if s[-1] <= 1e-10 * s[0]:
            return original
        step = scale * (vt.T @ ((u.T @ right) / s))
        old = cost(values, current)
        for k in range(10):
            trial = np.clip(values + 2.0 ** (-k) * step, lower, upper)
            if np.max(abs(trial - values) / scale) < 1e-7:
                return values
            new = cost(trial, residual(trial))
            if new < old:
                values = trial
                if old - new < 1e-9 * max(1.0, old):
                    return values
                break
        else:
            return values
    return values


def python_link717_autofit(rotor, model, request, peaks):
    from .rotational_autofit import (
        _assignment_quality,
        _multiplet_assignments,
        _resolved_catalog,
        propose_spectral_assignments,
    )

    linear = bool(request.get("linear", False))
    specs = request.get(
        "variables", [{"path": f"rotor.{name}", "scale": 10.0} for name in ROT]
    )
    vari = [FitVariable.from_dict(v, rotor, model, k) for k, v in enumerate(specs)]
    paths = {f"rotor.{name}" for name in ROT}
    is_rot = [len(v.targets) == 1 and v.targets[0].path in paths for v in vari]
    variables = [v for v, r in zip(vari, is_rot, strict=True) if r]
    n_rot = len(variables)
    variables += [v for v, r in zip(vari, is_rot, strict=True) if not r]
    values = np.array([v.initial for v in variables])
    origin, spin = _apply_variables(rotor, model, variables, values)
    dipole = request["dipole_debye"]
    temp = float(request.get("temperature_K", 3.0))
    jmax = int(request.get("J_max", 9))
    if not 2 <= jmax <= 98 or not math.isfinite(temp) or temp <= 0:
        raise ValueError("Invalid J_max or temperature.")
    peaks = [dict(p, _input_order=k) for k, p in enumerate(peaks)]
    training = [p for p in peaks if p.get("role", "training") == "training"]
    low_ids = request.get("low_J_peak_ids")
    low = [p for p in training if low_ids is None or p["id"] in low_ids]
    band = (
        max(1e-8, min(p["frequency_MHz"] for p in peaks) - 50),
        max(p["frequency_MHz"] for p in peaks) + 50,
    )
    median = float(np.median([p["uncertainty_MHz"] for p in peaks]))
    final = min(0.065, 0.4 * median)
    if n_rot == 3 and not linear:
        start = dict(
            zip(ROT, _triplet_start(origin, dipole, low, min(6, jmax)), strict=True)
        )
        for k, v in enumerate(variables[:3]):
            values[k] = np.clip(
                start[v.targets[0].path.split(".")[1]], v.lower, v.upper
            )
    seed = values.copy()
    stages = []
    best = None

    def assign(x, subset, maximum, width, refined):
        p, m = _apply_variables(rotor, model, variables, x)
        cat = _resolved_catalog(
            p, m, dipole, temp, maximum, band, width,
            diagonalizer_backend="numpy", linear=linear,
        )
        cat.sort(key=_catalogue_order)
        options = dict(
            ambiguity_cost=2.0,
            maximum_assignment_solves=18000,
            cycle_tolerance_sigma=4.0 if refined else max(4.0, 2 * width / median),
        )
        report = propose_spectral_assignments(
            subset,
            cat,
            combination_difference_weight=3.0 if refined else 0.0,
            **options,
        )
        resolved = [row for row in report["rows"] if row["status"] == "accepted"]
        multiplets = _multiplet_assignments(report, cat) if refined else []
        return resolved, multiplets, report

    for delayed in range(1 + int(0 < n_rot < len(variables))):
        values = seed.copy()
        for stage, width in enumerate(
            (0.32, 0.21, 0.13, 0.065, 0.13, 0.075, 0.035, final)
        ):
            maximum = min((6, 8, jmax)[min(stage, 2)], jmax)
            subset = low if stage == 0 else training
            if stage >= 4:
                accepted, rotational, report = assign(
                    values, training, jmax, final, True
                )
                score = _assignment_quality(accepted, rotational)
                if best is None or score > best[0]:
                    best = score, values.copy()
            accepted, rotational, _ = assign(values, subset, maximum, width, stage >= 4)
            stages.append(
                dict(
                    delayed=bool(delayed),
                    J_max=maximum,
                    width_MHz=width,
                    accepted=len(accepted),
                    rotational_parent_only=len(rotational),
                )
            )
            nvar = n_rot if stage == 0 or delayed and stage < 4 else len(variables)
            if not nvar or len(accepted) + len(rotational) < nvar + 3:
                continue
            if stage < 4 and nvar > n_rot > 0:
                subset_rows = [
                    r
                    for r in accepted
                    if max(r["transition"][s]["N"] for s in ("upper", "lower")) <= 6
                ]
                if len(subset_rows) >= n_rot:
                    seed_rotor, seed_spin = _apply_variables(
                        rotor, model, variables, values
                    )
                    values[:n_rot] = _fit_rows(
                        seed_rotor,
                        seed_spin,
                        variables[:n_rot],
                        values[:n_rot],
                        subset_rows,
                        [],
                        maximum,
                        linear=linear,
                    )
            base, base_spin = _apply_variables(rotor, model, variables, values)
            values[:nvar] = _fit_rows(
                base,
                base_spin,
                variables[:nvar],
                values[:nvar],
                accepted,
                rotational,
                maximum,
                width if stage == 0 else 0.0,
                linear=linear,
            )
        accepted, rotational, _ = assign(values, training, jmax, final, True)
        score = _assignment_quality(accepted, rotational)
        if best is None or score > best[0]:
            best = score, values.copy()
    score, values = best
    accepted, rotational, report = assign(values, training, jmax, final, True)
    p, m = _apply_variables(rotor, model, variables, values)
    for row in accepted + rotational:
        row["peak"] = {k: v for k, v in row["peak"].items() if k != "_input_order"}
    status = (
        "converged"
        if len(accepted) == len(training)
        else "partial_assignment"
        if accepted or rotational
        else "unresolved"
    )
    return dict(
        schema="matrix.lock.rotational_autofit_result.v1",
        engine="python",
        status=status,
        score=score,
        stages=stages,
        accepted=accepted,
        rotational_initialization=dict(values=seed[:n_rot].tolist()),
        rotational_parent_only=rotational,
        fit=dict(
            success=status != "unresolved",
            fitted_rotor=asdict(p),
            fitted_spin_hyperfine=m.to_dict(),
        ),
    )


def _catalogue_order(line):
    def rank(level):
        return (
            level["two_F"],
            level["N"],
            level["two_J"],
            tuple(level["nuclear_path"]),
            level["N"] + level["Ka"] - level["Kc"],
        )

    a, b = sorted((rank(line["upper"]), rank(line["lower"])))
    return a[0], b[0], b[1:], a[1:]
