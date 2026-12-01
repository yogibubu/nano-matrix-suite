"""Parallel REWL for the complete learned E(q(n), symmetry, branch).

Finite resolved-state domains are explicit. No ground-bin or monotonic-energy
assumption, X/Y substitution, implicit multiplet weight, or reference-state list
is used. Normalization counts integer states, never effective coordinates.
"""
from collections import defaultdict
import hashlib
import json
import math

import numpy as np

from .quantum_rewl import WindowedWangLandauResult, _wham, _windows
from .quantum_thermal import _positive_integer


def _integer_vector(value, modes, name):
    a = np.asarray(value)
    if a.shape != (modes,) or a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a > 10**6):
        raise ValueError(f"{name}: one integer per mode in [0, 1000000] required")
    return a.astype(np.int64)


def _domains(model, definitions, maximum_dp_states, allow_extrapolation):
    categories, modes = model.categories, len(model.scales)
    if definitions is None:
        if len(categories) != 1:
            raise ValueError("multiple symmetry/branch categories require explicit category_domains")
        definitions = {categories[0]: {}}
    if not definitions or any(key not in categories for key in definitions):
        raise ValueError("category_domains must select calibrated (symmetry, branch) keys")
    labels, lower, upper, caps, constraints, counts = [], [], [], [], [], []
    for label in categories:
        if label not in definitions:
            continue
        spec = dict(definitions[label])
        if set(spec)-{"minimum_occupations", "maximum_occupations", "max_total_quanta", "congruences"}:
            raise ValueError("unknown category-domain control")
        lo = _integer_vector(spec.get("minimum_occupations", np.zeros(modes, int)), modes, "minimum_occupations")
        hi = _integer_vector(spec.get("maximum_occupations", model.maximum_occupations), modes, "maximum_occupations")
        cap = _positive_integer(spec.get("max_total_quanta", model.maximum_total_quanta), "max_total_quanta", 0)
        if cap > 10**6 or np.any(lo > hi):
            raise ValueError("invalid finite occupation domain")
        if not allow_extrapolation and (np.any(hi > model.maximum_occupations) or cap > model.maximum_total_quanta):
            raise ValueError("domain exceeds calibration envelope; explicit extrapolation consent required")
        rows = []
        for constraint in spec.get("congruences", ()):
            if set(constraint) != {"coefficients", "modulus", "residue"}:
                raise ValueError("congruence requires coefficients, modulus, residue")
            modulus = _positive_integer(constraint["modulus"], "modulus")
            residue = constraint["residue"]
            coefficients = np.asarray(constraint["coefficients"])
            if (modulus > 10**6 or isinstance(residue, bool) or not isinstance(residue, int)
                    or coefficients.shape != (modes,) or coefficients.dtype.kind not in "iu"):
                raise ValueError("bounded integer congruence data required")
            coefficients = np.remainder(coefficients, modulus).astype(np.int64)
            rows.append((coefficients, modulus, residue % modulus))
        # Exact generating-function count, with residues retained in the DP key.
        zero = (0,)+(0,)*len(rows)
        dp = {zero: 1}
        for i in range(modes):
            following = defaultdict(int)
            for key, count in dp.items():
                for occupation in range(int(lo[i]), min(int(hi[i]), cap-key[0])+1):
                    new = (key[0]+occupation, *[(key[k+1]+int(row[0][i])*occupation) % row[1]
                                               for k, row in enumerate(rows)])
                    following[new] += count
                    if len(following) > maximum_dp_states:
                        raise MemoryError("domain counting exceeded maximum_dp_states")
            dp = following
        count = sum(count for key, count in dp.items()
                    if all(key[k+1] == row[2] for k, row in enumerate(rows)))
        if not count:
            raise ValueError(f"empty resolved-state domain for {label}")
        labels.append(label)
        lower.append(lo)
        upper.append(hi)
        caps.append(cap)
        constraints.append(rows)
        counts.append(count)
    largest = max(map(len, constraints))
    matrices = np.zeros((len(labels), largest, modes), np.int64)
    moduli = np.ones((len(labels), largest), np.int64)
    residues = np.zeros_like(moduli)
    sizes = np.array(list(map(len, constraints)), np.int64)
    for c, rows in enumerate(constraints):
        for k, (coefficient, modulus, residue) in enumerate(rows):
            matrices[c, k], moduli[c, k], residues[c, k] = coefficient, modulus, residue
    offsets = np.zeros((len(labels), modes))
    start = modes+2*len(model.mode_pairs)
    for c, label in enumerate(labels):
        index = categories.index(label)
        if index:
            offsets[c] = model.latent_parameters[start+(index-1)*modes:start+index*modes]
    return (tuple(labels), np.array(lower), np.array(upper), np.array(caps, np.int64),
            matrices, moduli, residues, sizes, offsets, counts)


def _energy_enclosure(model, lower, upper, offsets, extension=None):
    """Conservative interval enclosure of the complete composed polynomial.

    Dependency widening is intentional: this certifies finite-domain coverage,
    not the accuracy of the potential or unseen-state prediction.
    """
    modes, pairs = len(model.scales), model.mode_pairs
    lo, hi = lower.astype(float).copy(), upper.astype(float).copy()

    def add(a, b, coefficient, target):
        lo[:, target] += np.minimum(coefficient*a, coefficient*b)
        hi[:, target] += np.maximum(coefficient*a, coefficient*b)

    for i in range(modes):
        a = lower[:, i]*(lower[:, i]-1.)
        b = upper[:, i]*(upper[:, i]-1.)
        add(a, b, model.latent_parameters[i]/model.scales[i], i)
    for k, (i, j) in enumerate(pairs):
        a, b = lower[:, i]*lower[:, j], upper[:, i]*upper[:, j]
        add(a, b, model.latent_parameters[modes+2*k]/model.scales[j], i)
        add(a, b, model.latent_parameters[modes+2*k+1]/model.scales[i], j)
    lo += offsets
    hi += offsets
    low = np.full(len(lower), model.energy_coefficients_cm[0])
    high = low.copy()
    magnitude = abs(low)

    def term(a, b, coefficient):
        nonlocal low, high, magnitude
        low += np.minimum(a*coefficient, b*coefficient)
        high += np.maximum(a*coefficient, b*coefficient)
        magnitude += np.maximum(abs(a*coefficient), abs(b*coefficient))

    for i in range(modes):
        term(lo[:, i], hi[:, i], model.energy_coefficients_cm[1+i]/model.scales[i])
        a, b = lo[:, i]*(lo[:, i]-1), hi[:, i]*(hi[:, i]-1)
        minimum = np.minimum(a, b)
        minimum[(lo[:, i] <= .5) & (hi[:, i] >= .5)] = -.25
        term(minimum, np.maximum(a, b), model.energy_coefficients_cm[1+modes+i]/model.scales[i]**2)
    for k, (i, j) in enumerate(pairs):
        products = np.array([lo[:, i]*lo[:, j], lo[:, i]*hi[:, j], hi[:, i]*lo[:, j], hi[:, i]*hi[:, j]])
        term(products.min(axis=0), products.max(axis=0),
             model.energy_coefficients_cm[1+2*modes+k]/(model.scales[i]*model.scales[j]))
    if extension is not None:
        powers, coefficients, _, cache, _, anchor_categories, anchor_energies = extension
        for k, power in enumerate(powers):
            a = np.prod((lower/model.scales)**power, axis=1)
            b = np.prod((upper/model.scales)**power, axis=1)
            term(a, b, coefficients[:, k])
        for c in range(len(lower)):
            known = cache[c, np.isfinite(cache[c])]
            if len(known):
                low[c], high[c] = min(low[c], known.min()), max(high[c], known.max())
                magnitude[c] = max(magnitude[c], float(abs(known).max()))
            extra = anchor_energies[anchor_categories == c]
            if len(extra):
                low[c], high[c] = min(low[c], extra.min()), max(high[c], extra.max())
                magnitude[c] = max(magnitude[c], float(abs(extra).max()))
    # Widen for floating evaluation and protect constant-energy domains.
    margin = 4096*np.finfo(float).eps*(modes+len(pairs)+1)*max(1., float(magnitude.max()))
    low, high = float(low.min()-margin), float(high.max()+margin)
    if not np.isfinite(low+high) or high <= low:
        raise ValueError("finite, nonzero energy enclosure required")
    return low, high


def sample_effective_quantum_wang_landau(model, *, inverse_temperatures,
        category_domains=None, allow_extrapolation=False, energy_bins=192,
        window_bins=None, overlap_fraction=.5, ladders=8, adaptation_steps=2000000,
        measurement_steps=1000000, burn_in_steps=50000, block_steps=4096,
        minimum_visits_per_bin=10, flatness_fraction=.7,
        target_log_modification_factor=1e-4, partition_relative_standard_error=.01,
        global_proposal_probability=.1, maximum_dp_states=1000000,
        seed_attempts=100000, seed=61453, observables=None, resume=None):
    """Compiled parallel sampling of the exact learned energy on a finite domain.

    Each category domain contains resolved states of multiplicity one. Declare
    physical category membership with bounds and optional linear congruences;
    do not copy an occupation into several categories as implicit degeneracy.
    Full-domain state counts normalize WHAM, including interleaved spectra.

    Frozen observable callbacks receive (occupations, *, sectors, branches).
    Temperatures use beta in cm, with energies in cm^-1. Partition sums retain
    the model's energy origin. Checkpoints resume the same energy and domain.
    No physical-domain accuracy certificate is inferred from successful sampling.
    """
    from ._effective_quantum_wl_cpu import advance_model_replicas, seed_windows, valid_state, model_energy
    # Structural interface keeps SENTINEL independent of a TRINITY installation.
    if model.to_dict().get("schema") not in {"matrix.trinity.gvpt2-effective-quantum-rates.v1",
                                              "matrix.trinity.gvpt2-conditional-rates.v1",
                                              "matrix.trinity.gvpt2-polynomial-energy.v1",
                                              "matrix.trinity.gvpt2-hybrid-rates.v1"}:
        raise ValueError("a saved/loaded EffectiveQuantumRateModel is required")
    beta = np.asarray(inverse_temperatures, float)
    if beta.ndim != 1 or not len(beta) or not np.all(np.isfinite(beta)) or np.any(beta <= 0):
        raise ValueError("positive finite inverse temperatures required")
    bins = _positive_integer(energy_bins, "energy_bins", 2)
    groups = _positive_integer(ladders, "ladders", 2)
    adapt = _positive_integer(adaptation_steps, "adaptation_steps", 0)
    measure = _positive_integer(measurement_steps, "measurement_steps", 0)
    burn = _positive_integer(burn_in_steps, "burn_in_steps", 0)
    block = _positive_integer(block_steps, "block_steps")
    visits = _positive_integer(minimum_visits_per_bin, "minimum_visits_per_bin")
    seed = _positive_integer(seed, "seed", 0)
    seed_attempts = _positive_integer(seed_attempts, "seed_attempts")
    maximum_dp_states = _positive_integer(maximum_dp_states, "maximum_dp_states")
    if (not 0 < overlap_fraction < 1 or not 0 < flatness_fraction < 1
            or not 0 < global_proposal_probability <= 1
            or not np.isfinite(target_log_modification_factor) or target_log_modification_factor <= 0
            or not np.isfinite(partition_relative_standard_error) or partition_relative_standard_error <= 0):
        raise ValueError("valid WL fractions, modification target and partition precision required")
    labels, lower, upper, caps, matrices, moduli, residues, sizes, offsets, counts = _domains(
        model, category_domains, maximum_dp_states, allow_extrapolation)
    total_states = sum(counts)
    if math.log(total_states) > 650:
        raise ValueError("finite-domain DOS exceeds the floating normalization range")
    extension = model.compiled_energy_extension(labels) if hasattr(model, 'compiled_energy_extension') else None
    if extension is not None:
        # Normalizing a DOS requires an energy for every counted low state,
        # including states a short trajectory may never visit.
        cutoff = extension[2]
        reference = model.low_reference
        for c, label in enumerate(labels):
            cap = min(int(caps[c]), cutoff)
            if int(lower[c].sum()) > cap:
                continue
            spec = dict(minimum_occupations=lower[c], maximum_occupations=upper[c],
                max_total_quanta=cap, congruences=[dict(coefficients=matrices[c, k],
                    modulus=int(moduli[c, k]), residue=int(residues[c, k])) for k in range(sizes[c])])
            expected = _domains(model, {label: spec}, maximum_dp_states, allow_extrapolation)[-1][0]
            known = sum(valid_state(row, c, lower, upper, caps, matrices, moduli, residues, sizes)
                for row, s, b in zip(reference.occupations, reference.sectors, reference.branches)
                if (s, b) == label)
            if known != expected:
                raise ValueError('declared WL domain contains missing exact low-state energies')
    edge_low, edge_high = _energy_enclosure(model, lower, upper, offsets, extension)
    if max(abs(edge_low), abs(edge_high))*max(beta) > 650:
        raise ValueError("energy origin/temperature exceeds direct moment range; shift the reference origin")
    width = bins if window_bins is None else min(bins, _positive_integer(window_bins, "window_bins", 2))
    overlap = max(1, min(width-1, int(np.ceil(width*overlap_fraction))))
    ranges = _windows(bins, width, overlap)
    windows, replicas = len(ranges), groups*len(ranges)
    low, high = np.tile(ranges[:, 0], groups), np.tile(ranges[:, 1], groups)
    pairs = np.asarray(model.mode_pairs, np.int64).reshape(-1, 2)
    scales = np.asarray(model.scales, float)
    latent, coefficients = np.asarray(model.latent_parameters, float), np.asarray(model.energy_coefficients_cm, float)
    controls = dict(bins=bins, windows=ranges.tolist(), ladders=groups, beta=beta.tolist(),
        flatness=flatness_fraction, visits=visits, target=target_log_modification_factor,
        seed=seed, block=block, global_probability=global_proposal_probability)
    identity = dict(schema="matrix.sentinel.effective_quantum_wang_landau.v1",
        coordinate_id=model.coordinate_id,
        extended_rate_identity=getattr(model, "extended_rate_identity", None),
        rate_coefficients=model.rate_coefficients.tolist(), rate_scales=model.rate_scales.tolist(),
        channels=model.channels, rate_degree=model.rate_degree, energy=dict(scales=scales.tolist(), pairs=pairs.tolist(), latent=latent.tolist(),
        offsets=offsets.tolist(), coefficients=coefficients.tolist()), labels=labels,
        lower=lower.tolist(), upper=upper.tolist(), caps=caps.tolist(), matrices=matrices.tolist(),
        moduli=moduli.tolist(), residues=residues.tolist(), sizes=sizes.tolist(), controls=controls)
    if identity["extended_rate_identity"] is None:
        del identity["extended_rate_identity"]
    if extension is not None:
        powers, residual, cutoff, cache, anchor_n, anchor_c, anchor_e = extension
        identity['energy']['extension'] = dict(powers=powers.tolist(), residual=residual.tolist(),
            cutoff=cutoff, low_cache=[[float(x) if np.isfinite(x) else None for x in row] for row in cache],
            anchor_occupations=anchor_n.tolist(), anchor_categories=anchor_c.tolist(), anchor_energies=anchor_e.tolist())
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if resume is None:
        base, cats, energies = seed_windows(scales, pairs, latent, offsets, coefficients,
            lower, upper, caps, matrices, moduli, residues, sizes, ranges,
            edge_low, edge_high, bins, seed_attempts, seed, extension)
        states, categories, energies = np.tile(base, (groups, 1)), np.tile(cats, groups), np.tile(energies, groups)
        biases = np.zeros((replicas, bins))
        factors, refinements = np.ones(replicas), np.zeros(replicas, np.int64)
        one_t, elapsed = np.zeros(replicas, bool), np.zeros(replicas, np.int64)
        flat, adaptive_hist = np.zeros((replicas, bins), np.int64), np.zeros((replicas, bins), np.int64)
        epoch = 0
    else:
        if resume.get("signature") != signature:
            raise ValueError("checkpoint learned energy/domain/algorithm signature differs")
        states, categories, energies, biases, factors, refinements, one_t, elapsed, flat, adaptive_hist = (
            np.array(resume[name], copy=True) for name in
            ("states", "categories", "energies", "biases", "factors", "refinements", "one_t", "elapsed", "flat_hist", "adaptive_hist"))
        if (states.shape != (replicas, len(scales)) or states.dtype.kind not in "iu"
                or categories.shape != (replicas,) or categories.dtype.kind not in "iu"
                or biases.shape != (replicas, bins) or energies.shape != (replicas,)
                or any(a.shape != (replicas,) for a in (factors, refinements, one_t, elapsed))
                or flat.shape != biases.shape or adaptive_hist.shape != biases.shape
                or not np.all(np.isfinite(biases)) or not np.all(np.isfinite(factors)) or np.any(factors <= 0)):
            raise ValueError("invalid checkpoint array structure")
        for r in range(replicas):
            cat = categories[r]
            if cat < 0 or cat >= len(labels) or not valid_state(states[r], cat, lower, upper, caps, matrices, moduli, residues, sizes):
                raise ValueError("checkpoint resolved state lies outside the declared domain")
            energy = model_energy(states[r], cat, scales, pairs, latent, offsets, coefficients, extension)
            if not np.isfinite(energies[r]) or energies[r] != energy:
                raise ValueError("checkpoint energy differs from learned function")
            cell = int((energy-edge_low)*bins/(edge_high-edge_low))
            if not low[r] <= cell < high[r]:
                raise ValueError("checkpoint state lies outside its window")
        epoch = int(resume["epoch"])
    hist = np.zeros((replicas, bins), np.int64)
    moments = np.zeros((replicas, bins, len(beta), 3))
    accepted = np.zeros(replicas, np.int64)
    swaps = np.zeros(max(0, windows-1), np.int64)
    swap_accepts = swaps.copy()
    callbacks = {} if observables is None else dict(observables)
    if not all(isinstance(name, str) and callable(fn) for name, fn in callbacks.items()):
        raise ValueError("named callable frozen observables required")
    property_counts, properties = np.zeros(bins, np.int64), {}
    continuing = resume is not None and resume.get("phase") == "frozen"
    completed = int(resume["completed_measurement_steps"]) if continuing else 0
    if completed > measure:
        raise ValueError("measurement budget is below the completed checkpoint work")
    if continuing:
        if set(callbacks) != set(resume["property_sums"]):
            raise ValueError("frozen resume requires the same observable names and definitions")
        hist[:] = resume["production_hist"]
        moments[:] = resume["moments"]
        property_counts[:] = resume["property_counts"]
        properties = {name: np.array(value, copy=True) for name, value in resume["property_sums"].items()}

    def cells():
        return ((energies-edge_low)*bins/(edge_high-edge_low)).astype(int)

    def advance(work, adaptive):
        errors = advance_model_replicas(states, categories, energies, biases, low, high,
            scales, pairs, latent, offsets, coefficients, lower, upper, caps, matrices,
            moduli, residues, sizes, edge_low, edge_high, work, seed, epoch, adaptive,
            flatness_fraction, visits, 1024, global_proposal_probability, factors,
            refinements, one_t, elapsed, flat, adaptive_hist, hist, moments, beta, accepted, extension)
        if np.any(errors):
            raise ArithmeticError("learned energy escaped its finite-domain enclosure")

    def exchange():
        rng = np.random.default_rng(seed+epoch*7919)
        cell = cells()
        for g in range(groups):
            for w in range(epoch % 2, windows-1, 2):
                i, j = g*windows+w, g*windows+w+1
                a, b = cell[i], cell[j]
                if low[i] <= b < high[i] and low[j] <= a < high[j]:
                    swaps[w] += 1
                    ratio = biases[i, a]+biases[j, b]-biases[i, b]-biases[j, a]
                    if np.log(max(rng.random(), 1e-300)) < min(0., ratio):
                        states[[i, j]], categories[[i, j]] = states[[j, i]], categories[[j, i]]
                        energies[[i, j]] = energies[[j, i]]
                        swap_accepts[w] += 1
    spent = 0
    while spent < adapt and not np.all(factors <= target_log_modification_factor):
        work = np.full(replicas, min(block, adapt-spent), np.int64)
        advance(work, True)
        exchange()
        epoch += 1
        spent += int(work[0])
    adapted = bool(np.all(factors <= target_log_modification_factor))
    frozen_hash = hashlib.sha256(biases.tobytes()).hexdigest()
    measured_steps = completed
    if adapted and measure:
        for remaining, collect in ((0 if continuing else burn, False), (measure-completed, True)):
            done = 0
            while done < remaining:
                work = np.full(replicas, min(block, remaining-done), np.int64)
                advance(work, False)
                exchange()
                epoch += 1
                done += int(work[0])
                if not collect:
                    hist[:] = 0
                    moments[:] = 0
                else:
                    measured_steps += int(work[0])
                    if callbacks:
                        cell = cells()
                        np.add.at(property_counts, cell, 1)
                        sectors = tuple(labels[c][0] for c in categories)
                        branches = tuple(labels[c][1] for c in categories)
                        for name, fn in callbacks.items():
                            values = np.asarray(fn(states.copy(), sectors=sectors, branches=branches))
                            if values.ndim < 1 or len(values) != replicas or not np.all(np.isfinite(values)):
                                raise ValueError("observable must return finite sample-first values")
                            if name not in properties:
                                properties[name] = np.zeros((bins,)+values.shape[1:], dtype=np.result_type(values, complex))
                            if properties[name].shape[1:] != values.shape[1:]:
                                raise ValueError("observable component shape changed")
                            np.add.at(properties[name], cell, values)
    frozen_unchanged = hashlib.sha256(biases.tobytes()).hexdigest() == frozen_hash
    if not frozen_unchanged:
        raise ArithmeticError("measurement changed the frozen bias")
    checkpoint = dict(signature=signature, states=states.copy(), categories=categories.copy(),
        energies=energies.copy(), biases=biases.copy(), factors=factors.copy(),
        refinements=refinements.copy(), one_t=one_t.copy(), elapsed=elapsed.copy(),
        flat_hist=flat.copy(), adaptive_hist=adaptive_hist.copy(), epoch=epoch,
        phase="frozen" if adapted and measured_steps else "adaptive",
        completed_measurement_steps=measured_steps, production_hist=hist.copy(), moments=moments.copy(),
        property_counts=property_counts.copy(), property_sums={k: v.copy() for k, v in properties.items()})
    density = np.full(bins, np.nan)
    part = np.full(len(beta), np.nan)
    first, second, se = part.copy(), part.copy(), part.copy()
    measured, failure, wham = bool(adapted and measured_steps), None, []
    if measured:
        try:
            densities, group_values = [], []
            for g in range(groups):
                ids = slice(g*windows, (g+1)*windows)
                dos, diag = _wham(hist[ids], biases[ids], low[ids], high[ids], normalization_count=total_states)
                count = hist[ids].sum(axis=0)
                sums = moments[ids].sum(axis=0)
                mean = np.divide(sums, count[:, None, None], out=np.zeros_like(sums), where=count[:, None, None] > 0)
                densities.append(dos)
                group_values.append(np.sum(dos[:, None, None]*mean, axis=0))
                wham.append(diag)
            values = np.asarray(group_values)
            density = np.mean(densities, axis=0)
            part, first, second = values.mean(axis=0).T
            se = values[:, :, 0].std(axis=0, ddof=1)/np.sqrt(groups)
        except ValueError as exc:
            measured, failure = False, str(exc)
    sampling_ok = bool(measured and np.all(np.isfinite(part)) and np.all(part > 0)
                       and np.all(se/part <= partition_relative_standard_error))
    for name, values in properties.items():
        shape = (bins,)+(1,)*(values.ndim-1)
        properties[name] = dict(mean=np.divide(values, property_counts.reshape(shape),
            out=np.full_like(values, np.nan), where=property_counts.reshape(shape) > 0),
            sample_count=property_counts.copy(), adaptive_samples_used=False)
    diagnostics = dict(schema="matrix.sentinel.effective_quantum_wang_landau.v1",
        energy_function="complete_E_of_q_integer_symmetry_branch", compiled=True, parallel_replicas=True,
        energy_origin="unchanged_from_model", energy_enclosure_cm=[edge_low, edge_high],
        normalization="exact_resolved_integer_state_count", total_domain_states=total_states,
        category_labels=labels, category_state_counts=counts, physical_domain_qualified=False,
        calibration_extrapolation_allowed=bool(allow_extrapolation),
        energy_range_certified=True, energy_range_truncated=False, energy_tail_upper_bound=np.zeros(len(beta)),
        adaptation_converged=adapted, measurement_complete=measured, sampling_converged=sampling_ok,
        converged=bool(adapted and sampling_ok), unseen_state_coverage_certified=False,
        frozen_bias_unchanged=frozen_unchanged, adaptive_observations_used=False,
        independent_errors_from_ladders=True, ladders=groups, windows=windows,
        partition_relative_standard_error_tolerance=partition_relative_standard_error,
        final_log_modification_factors=factors.copy(), refinement_counts=refinements.copy(),
        one_over_t=one_t.copy(), adaptation_steps_per_replica=spent,
        measurement_steps_per_replica=measured_steps, previous_measurement_steps=completed,
        microcanonical_snapshot_stride=block, exchange_attempts=swaps,
        exchange_accepts=swap_accepts, accepted_proposals=accepted,
        global_proposal_probability=global_proposal_probability, wham=wham, failure_reason=failure, seed=seed)
    return WindowedWangLandauResult(np.linspace(edge_low, edge_high, bins+1), density,
        part, se, first, second, properties, ranges, diagnostics, checkpoint)
