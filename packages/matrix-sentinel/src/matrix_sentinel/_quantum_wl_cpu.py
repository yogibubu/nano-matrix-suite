"""Compiled independent CPU walkers for the integer occupation WL kernel."""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _energy(state, nu, x, levels, keys, coefficients):
    value = 0.
    for i in range(len(state)):
        ni = state[i]
        if levels.shape[1]:
            value += levels[i,ni]
        else:
            value += nu[i]*ni + x[i,i]*ni*(ni-1)
        for j in range(i):
            value += x[i,j]*ni*state[j]
    for k in range(len(coefficients)):
        a,b,c = keys[k]
        value += coefficients[k]*state[a]*(state[b]-int(a == b))*(state[c]-int(a == c)-int(b == c))
    return value


@njit(cache=True)
def _increment(state, candidate, move, nu, x, levels, keys, coefficients):
    """At most two changed modes: O(m) quadratic update and sparse Y."""
    value = 0.
    for i in range(len(state)):
        delta = move[i]
        if not delta:
            continue
        n = state[i]
        if levels.shape[1]:
            value += levels[i,candidate[i]]-levels[i,n]
        else:
            value += nu[i]*delta+x[i,i]*(2*n*delta+delta*delta-delta)
        for j in range(len(state)):
            if i != j:
                value += delta*x[i,j]*state[j]+.5*delta*x[i,j]*move[j]
    for k in range(len(coefficients)):
        a,b,c = keys[k]
        if move[a] or move[b] or move[c]:
            before = state[a]*(state[b]-int(a == b))*(state[c]-int(a == c)-int(b == c))
            after = candidate[a]*(candidate[b]-int(a == b))*(candidate[c]-int(a == c)-int(b == c))
            value += coefficients[k]*(after-before)
    return value


@njit(cache=True, parallel=True)
def independent_cpu_walkers(nu, x, levels, keys, coefficients, moves, beta,
                            max_quanta, bins, edge_max, steps, walkers,
                            flatness, minimum_visits, check_interval, seed, excluded_moment_states=None):
    """One PRNG stream, mutable bias and histogram per prange iteration."""
    biases = np.zeros((walkers,bins))
    totals = np.zeros((walkers,bins), np.int64)
    moments = np.zeros((3,walkers,bins,len(beta)))
    factors = np.ones(walkers)
    refinements = np.zeros(walkers,np.int64)
    one_t = np.zeros(walkers,np.bool_)
    accepted = np.zeros(walkers,np.int64)
    for walker in prange(walkers):
        np.random.seed((seed + 104729*walker) % 4294967295)
        state = np.zeros(len(nu),np.int64)
        candidate = np.zeros(len(nu),np.int64)
        hist = np.zeros(bins,np.int64)
        energy = 0.
        current = 0
        active = 0
        for iteration in range(steps):
            if len(nu) > 1 and np.random.random() < .5:
                chosen = np.random.randint(2*len(nu))
            elif len(nu) > 1:
                chosen = np.random.randint(2*len(nu),len(moves))
            else:
                chosen = np.random.randint(len(moves))
            total = 0
            valid = True
            for i in range(len(nu)):
                candidate[i] = state[i]+moves[chosen,i]
                total += candidate[i]
                if candidate[i] < 0:
                    valid = False
            valid = valid and total <= max_quanta
            if valid:
                next_energy = energy+_increment(state,candidate,moves[chosen],nu,x,levels,keys,coefficients)
                if total == 0:
                    # The excitation origin is exactly zero. Roundoff in a
                    # long incremental path must not reject the ground state.
                    next_energy = 0.
                next_bin = min(bins-1,int(next_energy*bins/edge_max))
                if next_energy >= 0 and next_energy < edge_max:
                    log_ratio = biases[walker,current]-biases[walker,next_bin]
                    if np.log(max(np.random.random(),1e-300)) < min(0.,log_ratio):
                        state[:] = candidate
                        energy = next_energy
                        current = next_bin
                        accepted[walker] += 1
            if totals[walker,current] == 0:
                hist[:] = 0
                active += 1
            hist[current] += 1
            totals[walker,current] += 1
            biases[walker,current] += factors[walker]
            excluded = False
            if excluded_moment_states is not None:
                for row in range(len(excluded_moment_states)):
                    same = True
                    for i in range(len(nu)):
                        if state[i] != excluded_moment_states[row,i]:
                            same = False
                            break
                    if same:
                        excluded = True
                        break
            if not excluded:
                for t in range(len(beta)):
                    w = np.exp(-beta[t]*energy)
                    moments[0,walker,current,t] += w
                    moments[1,walker,current,t] += energy*w
                    moments[2,walker,current,t] += energy*energy*w
            if one_t[walker]:
                factors[walker] = active/(iteration+1.)
            if (iteration+1) % check_interval == 0:
                # Reanchor incremental sums; no long-run floating-point random walk.
                energy = _energy(state,nu,x,levels,keys,coefficients)
                minimum = steps+1
                count = 0
                for k in range(bins):
                    if totals[walker,k]:
                        minimum = min(minimum,hist[k])
                        count += hist[k]
                if (not one_t[walker] and minimum >= minimum_visits
                        and minimum >= flatness*count/active):
                    factors[walker] *= .5
                    hist[:] = 0
                    refinements[walker] += 1
                    if factors[walker] <= active/(iteration+1.):
                        one_t[walker] = True
                        factors[walker] = active/(iteration+1.)
                # Only differences in log DOS matter; keep floating-point headroom.
                offset = biases[walker,0]
                biases[walker,:] -= offset
    return biases, totals, moments, factors, refinements, one_t, accepted
