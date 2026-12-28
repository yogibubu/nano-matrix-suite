"""Low-J rotational starts and progressive blind refinement for closed-shell rotors."""

from __future__ import annotations

from dataclasses import replace
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .assignment_search import assignments_to_observations, propose_spectral_assignments
from .native_rotor import diagonalize_rotor, simulate_native_rotor
from .spectral_fit import (
    SPECTRAL_FIT_SCHEMA,
    _fit_assigned_spectrum,
    fit_assigned_spectrum,
)
from .spin_hyperfine import solve_spin_hyperfine_rotor, spin_hyperfine_transitions

ROT_NAMES = ("A_MHz", "B_MHz", "C_MHz")
ROTATIONAL_AUTOFIT_SCHEMA = "matrix.lock.rotational_autofit.v1"


def _rot_values(rotor):
    return np.array([getattr(rotor, key) for key in ROT_NAMES])


def _nearby(target, frequencies, derivatives, shift):
    values = frequencies + derivatives @ shift
    order = np.argsort(values)
    sorted_values = values[order]
    high = np.clip(np.searchsorted(sorted_values, target), 1, len(values) - 1)
    lo = high - 1
    closest = np.where(
        abs(target - sorted_values[lo]) <= abs(target - sorted_values[high]), lo, high
    )
    return order[closest], target - sorted_values[closest]


def _frequency_score(target, frequencies, derivatives, shift, width):
    ids, errors = _nearby(target, frequencies, derivatives, shift)
    # A theoretical component can contribute at most once.
    weight = np.exp(-0.5 * (errors / width) ** 2)
    unique_weight = np.zeros(len(frequencies))
    np.maximum.at(unique_weight, ids, weight)
    return float(unique_weight.sum())


def rigid_triplet_starts(
    rotor, dipoles, peaks, band, *, jmax, search_radius, temperature_K
):
    """Fit three independent observed rotational frequencies before LOCK assignment."""
    domain = np.asarray(search_radius, dtype=float)
    rotor = replace(
        rotor,
        quartic_MHz=(0.0,) * 5,
        sextic_MHz=(0.0,) * 7,
        octic_MHz=(0.0,) * 9,
        angular_terms_MHz=(),
    )
    x = _rot_values(rotor)
    band_wide = band[0] - 400, band[1] + 400
    catalog = simulate_native_rotor(
        rotor,
        temperature_K=temperature_K,
        dipole_debye=dipoles,
        j_max=jmax,
        frequency_min_MHz=band_wide[0],
        frequency_max_MHz=band_wide[1],
    )
    parent_strength = {
        (
            (line["Ju"], line["Ka_u"], line["Kc_u"]),
            (line["Jl"], line["Ka_l"], line["Kc_l"]),
        ): line["Relative intensity"]
        for line in catalog
        if line["Relative intensity"] >= 0.02
    }
    pairs = sorted(parent_strength, key=parent_strength.get, reverse=True)
    if len(pairs) < 3 or len(peaks) < 3:
        return [], {"status": "insufficient_transitions", "J_max": jmax}

    def spectrum(values):
        r = replace(rotor, **dict(zip(ROT_NAMES, values, strict=True)))
        levels = {}
        for j in range(jmax + 1):
            block = diagonalize_rotor(r, j)
            for i, label in enumerate(block.assignments):
                levels[j, *label[:2]] = block.energies_MHz[i]
        return np.array([levels[upper] - levels[lower] for upper, lower in pairs])

    f0 = spectrum(x)
    design = np.array([(spectrum(x + 0.04 * e) - f0) / 0.04 for e in np.eye(3)]).T
    # Merge only _nearby measured components for the rigid-rotor bootstrap.
    # No experimental assignment or published F value enters this operation.
    measured = sorted(p["frequency_MHz"] for p in peaks)
    groups = []
    for value in measured:
        if not groups or value - groups[-1][-1] > 1.15 or value - groups[-1][0] > 3.5:
            groups.append([])
        groups[-1].append(value)
    target = np.array([np.mean(group) for group in groups])
    groups_indices = np.arange(len(target))
    eligible = [
        i
        for i in range(len(pairs))
        if measured[0] - 250 < f0[i] < measured[-1] + 250
        and abs(pairs[i][0][1] - pairs[i][1][1]) <= 1
    ]
    # Sample each dependence: a-R for B+C, asymmetry splittings for B-C,
    # and transitions changing Ka for A.
    same_ka = [i for i in eligible if pairs[i][0][1] == pairs[i][1][1]]
    different_ka = [i for i in eligible if pairs[i][0][1] != pairs[i][1][1]]
    asymmetry = sorted(same_ka, key=lambda i: -abs(design[i, 1] - design[i, 2]))
    anchor = list(dict.fromkeys(same_ka[:12] + different_ka[:18] + asymmetry[:8]))

    hypotheses = []
    candidates = 0
    for ix in combinations(anchor, 3):
        ii = list(ix)
        mat = design[ii]
        if np.linalg.cond(mat * domain) > 55:
            continue
        limits = abs(mat) @ domain
        neighborhood = [
            groups_indices[abs(target - f0[i]) <= lim + 2.0]
            for i, lim in zip(ii, limits, strict=True)
        ]
        if any(len(part) == 0 for part in neighborhood):
            continue
        triplets = np.stack(np.meshgrid(*neighborhood, indexing="ij"), axis=-1).reshape(
            -1, 3
        )
        mask = (
            (triplets[:, 0] != triplets[:, 1])
            & (triplets[:, 0] != triplets[:, 2])
            & (triplets[:, 1] != triplets[:, 2])
        )
        triplets = triplets[mask]
        shift = (target[triplets] - f0[ii]) @ np.linalg.inv(mat).T
        valid = np.all(abs(shift) <= domain, axis=1)
        if valid.any():
            candidates += int(valid.sum())
            hypotheses.extend(shift[valid])
    if not hypotheses:
        return [], {"status": "no_identifiable_triplets", "J_max": jmax}
    hypotheses = np.asarray(hypotheses)
    # Pool triplets that imply the same parameters to avoid testing duplicates.
    _, selected = np.unique(
        np.rint(hypotheses / [0.5, 0.15, 0.15]).astype(int), axis=0, return_index=True
    )
    hypotheses = hypotheses[selected]
    # Score against all measured frequency groups, including unused triplets.
    tree = cKDTree(target[:, None])
    strong = np.array(
        [i for i, pair in enumerate(pairs) if parent_strength[pair] > 0.3]
    )
    scored = []
    for lo in range(0, len(hypotheses), 256):
        block = hypotheses[lo : lo + 256]
        dist, index = tree.query((block @ design[strong].T + f0[strong]).reshape(-1, 1))
        dist = dist.reshape(len(block), -1)
        index = index.reshape(len(block), -1)
        for i in range(len(block)):
            weight = np.zeros(len(target))
            np.maximum.at(weight, index[i], np.exp(-0.5 * (dist[i] / 0.7) ** 2))
            scored.append(weight.sum())

    refined = []
    for k in np.argsort(-np.array(scored), kind="stable")[:80]:
        shift = hypotheses[k]
        if any(
            np.linalg.norm((shift - prev) / [1.0, 0.3, 0.3]) < 1.0
            for _, prev in refined
        ):
            continue
        for sigma in (1.0, 0.55, 0.30):
            for _ in range(5):
                idx, residual = _nearby(target, f0, design, shift)
                winners = {}
                for i in np.argsort(abs(residual)):
                    if abs(residual[i]) < 3 * sigma:
                        winners.setdefault(idx[i], i)
                indices = list(winners.values())
                if len(indices) < 6:
                    break
                mat = design[idx[indices]]
                err = residual[indices]
                weight = np.exp(-0.5 * (err / sigma) ** 2)
                step = np.linalg.lstsq(mat * weight[:, None], err * weight, rcond=None)[
                    0
                ]
                shift = np.clip(shift + step, -domain, domain)
        exact = spectrum(x + shift)
        # Exact diagonalization rescores linearized triplets.
        score = _frequency_score(
            target, exact, np.zeros_like(design), np.zeros(3), 0.45
        )
        if all(
            np.linalg.norm((shift - prev) / [1.0, 0.3, 0.3]) > 0.45
            for _, prev in refined
        ):
            refined.append((score, shift))
    refined.sort(key=lambda t: t[0], reverse=True)
    guesses = [
        replace(rotor, **dict(zip(ROT_NAMES, x + d, strict=True)))
        for _, d in refined[:6]
    ]
    return guesses, dict(
        status="candidate_rotors",
        J_max=jmax,
        merged_frequency_groups=len(groups),
        valid_triplets=candidates,
        unique_hypotheses=len(hypotheses),
        domain_MHz=domain.tolist(),
        finalists=[
            dict(score=float(score), ABC_MHz=(x + d).tolist())
            for score, d in refined[:6]
        ],
    )


def _resolved_catalog(rotor, model, dipole, temperature_K, jmax, band, width, *,
                      diagonalizer_backend=None, linear=False):
    solution = solve_spin_hyperfine_rotor(
        rotor, model, n_values=range(jmax + 2), assembly_backend="numpy",
        diagonalizer_backend=diagonalizer_backend, linear=linear,
    )
    rows = []
    for line in spin_hyperfine_transitions(
        solution, dipole, temperature_K=temperature_K
    ):
        if (
            line.relative_intensity < 0.02
            or not band[0] <= line.frequency_MHz <= band[1]
        ):
            continue
        if (
            max(line.upper_N, line.lower_N) > jmax
            or abs(line.upper_N - line.lower_N) > 1
        ):
            continue
        states = {}
        for side in ("upper", "lower"):
            j = getattr(line, f"{side}_N")
            ka = getattr(line, f"{side}_Ka")
            kc = getattr(line, f"{side}_Kc")
            f = getattr(line, f"{side}_two_F")
            path = getattr(line, f"{side}_nuclear_path")
            state_id = "/".join(map(str, (j, ka, kc, f, *path)))
            states[side] = dict(
                N=j,
                Ka=ka,
                Kc=kc,
                two_J=2 * j,
                two_F=f,
                nuclear_path=path,
                state_id=state_id,
            )
        upper, lower = states["upper"], states["lower"]
        parity = ((upper["Ka"] - lower["Ka"]) % 2, (upper["Kc"] - lower["Kc"]) % 2)
        branch = {(0, 1): "a", (1, 1): "b", (1, 0): "c"}.get(parity)
        if branch is None:
            continue
        rows.append(
            dict(
                id=upper["state_id"] + "-" + lower["state_id"],
                **states,
                family=f"{branch}/{upper['N'] - lower['N']}",
                frequency_MHz=line.frequency_MHz,
                relative_intensity=line.relative_intensity,
                uncertainty_MHz=width,
            )
        )
    return rows


def _rotational_parent(transition):
    """Strip F and the nuclear coupling path from a resolved line."""
    return tuple(
        tuple(transition[side][name] for name in ("N", "Ka", "Kc"))
        for side in ("upper", "lower")
    )


def _multiplet_assignments(report, catalog):
    """Retain the rotational parent when all competitive F alternatives agree."""
    by_id = {line["id"]: line for line in catalog}
    ambiguity_cost = report["search"]["ambiguity_cost"]
    proposed = []
    for row in report["rows"]:
        line = row.get("transition")
        if row["status"] != "ambiguous" or line is None:
            continue
        choices = [
            candidate["catalogue_id"]
            for candidate in row["candidates"]
            if candidate["global_cost_increase"] < ambiguity_cost
        ]
        if not choices or None in choices:
            continue
        parent = _rotational_parent(line)
        if any(_rotational_parent(by_id[key]) != parent for key in choices):
            continue
        frequencies = np.array([by_id[key]["frequency_MHz"] for key in choices])
        chosen_frequency = line["frequency_MHz"]
        # The global one-to-one solution supplies a provisional F label
        # for refinement. Spread among the alternatives reduces its weight.
        spread = float(np.sqrt(np.mean((frequencies - chosen_frequency) ** 2)))
        proposed.append(
            dict(
                row,
                status="rotational_parent_only",
                rotational_parent=parent,
                hyperfine_candidates=choices,
                component_spread_MHz=spread,
            )
        )
    return proposed


def _multiplet_observations(accepted, rotational):
    rows = accepted + [
        dict(
            row,
            status="accepted",
            peak={
                **row["peak"],
                "uncertainty_MHz": float(
                    np.hypot(
                        row["peak"]["uncertainty_MHz"], row["component_spread_MHz"]
                    )
                ),
            },
        )
        for row in rotational
    ]
    return assignments_to_observations({"rows": rows})


def _assignment_quality(accepted, rotational):
    def weight(row):
        residual = row["peak"]["frequency_MHz"] - row["transition"]["frequency_MHz"]
        return float(np.exp(-0.5 * (residual / 0.10) ** 2))

    return sum(map(weight, accepted)) + 0.8 * sum(map(weight, rotational))


def _multiplet_search(rotor, model, peaks, options, *, width):
    dipole, temperature, jmax, band, search = options
    catalog = _resolved_catalog(rotor, model, dipole, temperature, jmax, band, width)
    report = propose_spectral_assignments(
        peaks, catalog, combination_difference_weight=3.0, **search
    )
    accepted = [row for row in report["rows"] if row["status"] == "accepted"]
    rotational = _multiplet_assignments(report, catalog)
    diagnostics = {
        "assignment_status_counts": dict(
            Counter(row["status"] for row in report["rows"])
        ),
        "combination_difference_evidence": report["search"]["combination_differences"],
    }
    return accepted, rotational, diagnostics


def _refine_multiplet_solution(rotor, model, peaks, variables, options):
    """Re-estimate constants while leaving ambiguous F labels provisional."""
    jmax = options[2]
    measurement = float(np.median([row["uncertainty_MHz"] for row in peaks]))
    # Rank candidate fits using a common final window. The intermediate
    # windows allow a line to enter before its frequency is well predicted.
    final_width = min(0.065, 0.4 * measurement)
    accepted, rotational, counts = _multiplet_search(
        rotor, model, peaks, options, width=final_width
    )
    best = (
        _assignment_quality(accepted, rotational),
        accepted,
        rotational,
        None,
        counts,
    )
    stages = []
    for width in (0.13, 0.075, 0.035, final_width):
        strict, unresolved, _ = _multiplet_search(
            rotor, model, peaks, options, width=width
        )
        observations = _multiplet_observations(strict, unresolved)
        if len(observations) < len(variables) + 3:
            continue
        request = dict(
            schema=SPECTRAL_FIT_SCHEMA,
            n_values=list(range(jmax + 2)),
            variables=variables,
            observations=observations,
            options=dict(
                loss="soft_l1",
                f_scale=3.0,
                tracking="labels",
                jacobian="three_point",
                assembly_backend="numpy",
            ),
        )
        fitted = _fit_assigned_spectrum(rotor, model, request)
        stages.append(
            dict(
                width_MHz=width,
                accepted=len(strict),
                rotational_parent_only=len(unresolved),
                status=fitted.payload["status"],
            )
        )
        if not fitted.payload["success"]:
            continue
        rotor, model = fitted.parameters, fitted.model
        accepted, rotational, counts = _multiplet_search(
            rotor, model, peaks, options, width=final_width
        )
        score = _assignment_quality(accepted, rotational)
        if score > best[0]:
            best = (score, accepted, rotational, fitted, counts)
    return (*best, stages)


def autofit_rotational_spectrum(rotor, model, request):
    """Fit measured peaks through a mandatory low-J rigid start, then refine."""
    if request.get("schema") != ROTATIONAL_AUTOFIT_SCHEMA or model.electron.two_S:
        raise ValueError(
            "rotational autofit requires a closed-shell rotational request"
        )
    engine = request.get("autofit_engine", "python")
    if engine not in {"python", "python_reference"}:
        raise ValueError(f"Unknown rotational autofit engine: {engine}")
    link717_protocol = engine == "python" and any(n.two_I for n in model.nuclei)
    peaks = [
        row for row in request["peaks"]
        if link717_protocol or row.get("role", "training") == "training"
    ]
    if not link717_protocol:
        peaks.sort(key=lambda row: row["frequency_MHz"])
    if len(peaks) < 4:
        raise ValueError("rotational autofit requires at least four training peaks")
    if len({str(row["id"]) for row in peaks}) != len(peaks) or any(
        not np.isfinite(row["frequency_MHz"])
        or row["frequency_MHz"] <= 0
        or not np.isfinite(row["uncertainty_MHz"])
        or row["uncertainty_MHz"] <= 0
        for row in peaks
    ):
        raise ValueError(
            "rotational autofit requires distinct IDs and positive frequencies and uncertainties"
        )
    if link717_protocol:
        from ._hyperfine_autofit_python import python_link717_autofit

        return python_link717_autofit(rotor, model, request, peaks)
    jmax = int(request.get("J_max", 9))
    if jmax < 2:
        raise ValueError("rotational autofit requires J_max >= 2")
    first_j = min(6, jmax)
    dipole = request["dipole_debye"]
    temperature = float(request.get("temperature_K", 3.0))
    band = (peaks[0]["frequency_MHz"] - 50.0, peaks[-1]["frequency_MHz"] + 50.0)
    radius = np.asarray(
        request.get("search_radius_MHz", (72.0, 16.0, 16.0)), dtype=float
    )
    if radius.shape != (3,) or not np.all(np.isfinite(radius) & (radius > 0.0)):
        raise ValueError("search_radius_MHz must give three positive finite radii")
    startup_ids = request.get("low_J_peak_ids")
    low = peaks if startup_ids is None else [p for p in peaks if p["id"] in startup_ids]
    starts, bootstrap = rigid_triplet_starts(
        rotor,
        dipole,
        low,
        band,
        jmax=first_j,
        search_radius=radius,
        temperature_K=temperature,
    )
    result = dict(
        schema="matrix.lock.rotational_autofit_result.v1",
        rotational_initialization=bootstrap,
        status="unresolved",
    )
    if not starts:
        return result

    variables = [dict(path="rotor." + name, scale=10.0) for name in ROT_NAMES]
    refined_variables = request.get("variables", variables)
    search = dict(
        frequency_window_sigma=3.0,
        ambiguity_cost=2.0,
        minimum_family_lines=2,
        maximum_component_rows=180,
        maximum_component_candidates=1000,
        maximum_assignment_solves=18000,
    )
    candidate_results = []
    for start in starts:
        current = replace(
            rotor, **dict(zip(ROT_NAMES, _rot_values(start), strict=True))
        )
        spin = model
        stages = []
        last_fit = None
        for i, (maximum, width) in enumerate(
            ((first_j, 0.32), (min(8, jmax), 0.21), (jmax, 0.13), (jmax, 0.065))
        ):
            selected_peaks = low if i == 0 else peaks
            catalog = _resolved_catalog(
                current, spin, dipole, temperature, maximum, band, width
            )
            report = propose_spectral_assignments(
                selected_peaks,
                catalog,
                cycle_tolerance_sigma=max(
                    4.0,
                    2.0
                    * width
                    / np.median([row["uncertainty_MHz"] for row in selected_peaks]),
                ),
                **search,
            )
            observations = assignments_to_observations(report)
            varied = variables if i == 0 else refined_variables
            stages.append(
                dict(
                    J_max=maximum, accepted=len(observations), fit_status="insufficient"
                )
            )
            if len(observations) < len(varied) + 3:
                continue
            if i == 0:
                for row in observations:
                    row["uncertainty_MHz"] = float(
                        np.hypot(row["uncertainty_MHz"], width)
                    )
            fit_request = dict(
                schema=SPECTRAL_FIT_SCHEMA,
                n_values=list(range(maximum + 2)),
                variables=varied,
                observations=observations,
                options=dict(
                    loss="soft_l1",
                    f_scale=3.0,
                    tracking="labels",
                    jacobian="three_point",
                    assembly_backend="numpy",
                ),
            )
            fitted = fit_assigned_spectrum(current, spin, fit_request)
            stages[-1]["fit_status"] = fitted.payload["status"]
            if fitted.payload["success"]:
                current, spin, last_fit = fitted.parameters, fitted.model, fitted
        accepted, rotational, counts = _multiplet_search(
            current, spin, peaks, (dipole, temperature, jmax, band, search), width=0.065
        )
        score = _assignment_quality(accepted, rotational)
        candidate_results.append((score, stages, current, spin, last_fit))

    options = (dipole, temperature, jmax, band, search)
    shortlisted = sorted(candidate_results, key=lambda item: -item[0])[:2]
    recovered = []
    for _, stages, current, spin, last_fit in shortlisted:
        score, accepted, rotational, fitted, counts, multiplet_stages = (
            _refine_multiplet_solution(current, spin, peaks, refined_variables, options)
        )
        recovered.append(
            (
                score,
                stages,
                accepted,
                rotational,
                fitted or last_fit,
                counts,
                multiplet_stages,
            )
        )
    score, stages, accepted, rotational, fitted, counts, multiplet_stages = max(
        recovered, key=lambda item: item[0]
    )
    result.update(
        score=score,
        stages=stages,
        multiplet_stages=multiplet_stages,
        accepted=accepted,
        rotational_parent_only=rotational,
        **counts,
        candidate_scores=[entry[0] for entry in candidate_results],
    )
    if fitted is not None:
        status = "converged" if len(accepted) == len(peaks) else "partial_assignment"
        result.update(status=status, fit=fitted.to_dict())
    return result
