"""Validate shift-only cubic resonance masks for connected-moment screening."""
from collections import namedtuple

import numpy as np
from saturated_second_order import prepare as prepare_saturated

Tables = namedtuple('Tables', 'saturated cubic fixed_internal linear_max')


def prepare(data):
    base = prepare_saturated(data)
    nc = int(data.offsets[1])
    deg = np.abs(data.shifts[:nc]).sum(1)
    high = np.flatnonzero(deg == 3)
    if np.any(data.terms[high+1]-data.terms[high] != 1):
        raise ValueError('Expected one normal monomial per degree-three shift')
    c = np.zeros(nc, complex)
    c[high] = data.hamiltonian_coefficients[data.terms[high]]
    internal = np.zeros(nc, bool)
    if len(data.fermi_groups):
        internal = data.fermi_groups[:nc].copy()
    if np.any(internal & ((deg != 3) | (abs(c) < data.fermi_zero))):
        raise ValueError('The cubic partition can depend on occupation')
    lookup = {tuple(data.shifts[g]): int(g) for g in high}
    for i, n in enumerate(data.mask_states):
        for m in data.mask_targets[data.mask_offsets[i]:data.mask_offsets[i+1]]:
            shift = m-n
            degree = abs(shift).sum()
            if degree == 6:
                raise ValueError('An internal degree-six edge requires native evaluation')
            if degree % 2 and degree <= 3:
                group = lookup.get(tuple(shift))
                if group is None or not internal[group]:
                    raise ValueError('An explicit odd edge is outside the shift-only cubic partition')
    values = np.zeros((2*len(data.omega)+1, data.coefficients.shape[1]), complex)
    for g in range(data.offsets[2], data.offsets[3]):
        s = data.shifts[g]
        if abs(s).sum() != 1 or data.terms[g+1] != data.terms[g]+1:
            raise ValueError('Expected one monomial per linear dipole shift')
        mode = np.flatnonzero(s)[0]
        token = 2*mode+1+int(s[mode] > 0)
        values[token] = data.coefficients[data.terms[g]-data.property_term_start]
    return Tables(base,c,internal,np.max(abs(values),axis=1))
