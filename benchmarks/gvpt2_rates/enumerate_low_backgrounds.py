"""Exact low-energy product enumeration under a certified monotone continuation."""
import numpy as np
from continued_operators import energies


def enumerate_lower_shell(w, linear, quadratic, energy, continuation, maximum_states=200000):
    if continuation is None:
        raise ValueError('exact enumeration requires a certified monotone continuation')
    low, high = energy-3600., energy-2400.
    if high <= 0:
        raise ValueError('no lower states in the requested shell')
    domain = 1.5*energy+5000.
    size = len(w); eye = np.eye(size, dtype=int)
    stack = [(np.zeros(size, dtype=int), 0, 0.)]
    accepted = []; visited = 0
    while stack:
        state, first, value = stack.pop(); visited += 1
        if visited > maximum_states:
            raise RuntimeError('exact lower-state enumeration exceeds its declared limit')
        if low < value < high:
            accepted.append(state)
        children = state+eye[first:]
        values = energies(children, linear, quadratic, continuation)
        if np.any(values <= value):
            raise ValueError('nonmonotone energy in exact enumeration')
        for mode, child, child_value in zip(range(first, size), children, values):
            if child_value < high and child@w < domain:
                stack.append((child, mode, float(child_value)))
    if not accepted:
        raise ValueError('empty exact lower shell')
    accepted = np.array(sorted(accepted, key=tuple))
    count = len(accepted)
    return accepted, dict(exact_enumeration=True, exact_lower_state_count=count,
        enumerated_states=visited, effective_sample_size=float(count), lower_energy_window_cm=[low, high],
        harmonic_domain_cm=domain, sample_importance_weights=[1.]*count, sample_strata=[0]*count,
        scope='All lower-shell product states, each evaluated once; no sampling uncertainty within this shell')
