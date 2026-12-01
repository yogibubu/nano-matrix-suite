"""Compiled effective-occupation energy and parallel resolved-state REWL moves."""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def model_energy(state, category, scales, pairs, latent, offsets, coefficients, extension=None):
    if extension is not None:
        powers, residual, cutoff, cache, anchor_n, anchor_c, anchor_e = extension
        # Lexicographic binary lookup: O(modes * log(exact states)), with no
        # mixed-radix integer overflow or dense high-energy cache.
        left, right = 0, len(anchor_e)
        while left < right:
            middle = (left+right)//2
            comparison = 0
            if anchor_c[middle] != category:
                comparison = -1 if anchor_c[middle] < category else 1
            else:
                for i in range(len(state)):
                    if anchor_n[middle, i] != state[i]:
                        comparison = -1 if anchor_n[middle, i] < state[i] else 1
                        break
            if comparison == 0:
                return anchor_e[middle]
            if comparison < 0:
                left = middle+1
            else:
                right = middle
        if np.sum(state) <= cutoff:
            cumulative, rank = 0, 0
            for i in range(len(state)):
                cumulative += state[i]
                top, bottom = cumulative+i, i+1
                k = min(bottom, top-bottom)
                choose = 0 if top < bottom else 1
                for j in range(1, k+1):
                    choose = choose*(top-k+j)//j
                rank += choose
            return cache[category, rank]
    modes = len(state)
    q = state.astype(np.float64)
    for i in range(modes):
        q[i] += latent[i]*state[i]*(state[i]-1.)/scales[i]+offsets[category, i]
    for k in range(len(pairs)):
        i, j = pairs[k]
        product = float(state[i])*state[j]
        q[i] += latent[modes+2*k]*product/scales[j]
        q[j] += latent[modes+2*k+1]*product/scales[i]
    value = coefficients[0]
    for i in range(modes):
        value += coefficients[1+i]*q[i]/scales[i]
        value += coefficients[1+modes+i]*q[i]*(q[i]-1.)/scales[i]**2
    for k in range(len(pairs)):
        i, j = pairs[k]
        value += coefficients[1+2*modes+k]*q[i]*q[j]/(scales[i]*scales[j])
    if extension is not None:
        for k in range(len(powers)):
            term = residual[category, k]
            for i in range(modes):
                if powers[k, i]:
                    term *= (state[i]/scales[i])**powers[k, i]
            value += term
    return value


@njit(cache=True)
def valid_state(state, category, lower, upper, caps, matrices, moduli, residues, sizes):
    total = 0
    for i in range(len(state)):
        if state[i] < lower[category, i] or state[i] > upper[category, i]:
            return False
        total += state[i]
    if total > caps[category]:
        return False
    for row in range(sizes[category]):
        modulus = moduli[category, row]
        value = 0
        for i in range(len(state)):
            value = (value+matrices[category, row, i]*(state[i] % modulus)) % modulus
        if value != residues[category, row]:
            return False
    return True


@njit(cache=True)
def uniform_composition(modes, cap):
    """Uniform on all n >= 0 with sum(n) <= cap, via stars and bars.

    Floyd's algorithm samples bar positions without allocating a cap-sized array.
    The unobserved final component is unused occupation capacity.
    """
    size = cap+modes
    bars = np.empty(modes, np.int64)
    for k in range(modes):
        last = size-modes+k
        candidate = np.random.randint(last+1)
        for j in range(k):
            if bars[j] == candidate:
                candidate = last
                break
        bars[k] = candidate
    bars.sort()
    state = np.empty(modes, np.int64)
    previous = -1
    for i in range(modes):
        state[i] = bars[i]-previous-1
        previous = bars[i]
    return state


@njit(cache=True)
def seed_windows(scales, pairs, latent, offsets, coefficients, lower, upper, caps,
                 matrices, moduli, residues, sizes, ranges, edge_low, edge_high,
                 bins, maximum_attempts, seed, extension=None):
    np.random.seed(seed % 4294967295)
    states = np.empty((len(ranges), len(scales)), np.int64)
    categories = np.empty(len(ranges), np.int64)
    energies = np.empty(len(ranges))
    span = edge_high-edge_low
    for w in range(len(ranges)):
        found = False
        for attempt in range(maximum_attempts):
            cat = np.random.randint(len(caps))
            state = uniform_composition(len(scales), np.max(caps))
            if not valid_state(state, cat, lower, upper, caps, matrices, moduli, residues, sizes):
                continue
            energy = model_energy(state, cat, scales, pairs, latent, offsets, coefficients, extension)
            if not np.isfinite(energy):
                raise ValueError('missing/nonfinite exact low-state energy in declared WL domain')
            cell = int((energy-edge_low)*bins/span)
            if ranges[w, 0] <= cell < ranges[w, 1]:
                states[w] = state
                categories[w] = cat
                energies[w] = energy
                found = True
                break
        if not found:
            raise ValueError("cannot seed declared WL window; widen windows or raise seed_attempts")
    return states, categories, energies


@njit(cache=True, parallel=True)
def advance_model_replicas(states, categories, energies, biases, low, high,
        scales, pairs, latent, offsets, coefficients, lower, upper, caps,
        matrices, moduli, residues, sizes, edge_low, edge_high, work, seed, epoch,
        adaptive, flatness, minimum_visits, check_interval, global_probability,
        factors, refinements, one_t, elapsed, flat_hist, adaptive_hist,
        production_hist, moments, beta, accepted, extension=None):
    replicas, bins = biases.shape
    modes = len(scales)
    span = edge_high-edge_low
    errors = np.zeros(replicas, np.bool_)
    common_cap = np.max(caps)
    for r in prange(replicas):
        np.random.seed((seed+104729*r+32452843*epoch) % 4294967295)
        state = states[r].copy()
        cat, energy = categories[r], energies[r]
        current = int((energy-edge_low)*bins/span)
        active = 0
        if adaptive:
            for b in range(low[r], high[r]):
                active += int(adaptive_hist[r, b] > 0)
        for step in range(work[r]):
            candidate = state.copy()
            new_cat = cat
            # Uniform proposals on a common occupation simplex x category set
            # guarantee symmetric reachability even for parity-restricted domains.
            if np.random.random() < global_probability:
                candidate = uniform_composition(modes, common_cap)
                new_cat = np.random.randint(len(caps))
            else:
                move = np.random.randint(3)
                i = np.random.randint(modes)
                if move == 0:
                    candidate[i] += 1 if np.random.random() < .5 else -1
                elif move == 1 and modes > 1:
                    j = np.random.randint(modes-1)
                    if j >= i:
                        j += 1
                    candidate[i] += 1
                    candidate[j] -= 1
                else:
                    new_cat = np.random.randint(len(caps))
            if valid_state(candidate, new_cat, lower, upper, caps, matrices, moduli, residues, sizes):
                en = model_energy(candidate, new_cat, scales, pairs, latent, offsets, coefficients, extension)
                if not np.isfinite(en) or en < edge_low or en >= edge_high:
                    errors[r] = True
                    continue
                nb = int((en-edge_low)*bins/span)
                if low[r] <= nb < high[r]:
                    logratio = biases[r, current]-biases[r, nb]
                    if np.log(max(np.random.random(), 1e-300)) < min(0., logratio):
                        state[:] = candidate
                        cat, energy, current = new_cat, en, nb
                        accepted[r] += 1
            elapsed[r] += 1
            if adaptive:
                if adaptive_hist[r, current] == 0:
                    flat_hist[r, :] = 0
                    active += 1
                flat_hist[r, current] += 1
                adaptive_hist[r, current] += 1
                biases[r, current] += factors[r]
                if one_t[r]:
                    factors[r] = active/elapsed[r]
                if elapsed[r] % check_interval == 0:
                    minimum, count = elapsed[r]+1, 0
                    for b in range(low[r], high[r]):
                        if adaptive_hist[r, b]:
                            minimum = min(minimum, flat_hist[r, b])
                            count += flat_hist[r, b]
                    if active > 0 and not one_t[r] and minimum >= minimum_visits and minimum >= flatness*count/active:
                        factors[r] *= .5
                        refinements[r] += 1
                        flat_hist[r, :] = 0
                        if factors[r] <= active/elapsed[r]:
                            one_t[r] = True
                            factors[r] = active/elapsed[r]
                    offset = biases[r, low[r]]
                    for b in range(low[r], high[r]):
                        biases[r, b] -= offset
            else:
                production_hist[r, current] += 1
                for t in range(len(beta)):
                    weight = np.exp(-beta[t]*energy)
                    for order in range(3):
                        moments[r, current, t, order] += weight
                        weight *= energy
        states[r], categories[r], energies[r] = state, cat, energy

    return errors
