"""Exact remainder from amplitude-dependent numerical Fermi exclusions."""
import numpy as np
from numba import njit
from matrix_trinity.native_resonant_property import _find,_field_value


def threshold_sensitive_groups(operator):
    """Find all reversal-paired cubic shifts whose cutoff can depend on n."""
    data=operator.native.data;groups=set();minimum=np.inf
    for group in np.flatnonzero(operator.resonant_groups):
        shift=data.shifts[group];reverse=_find(0,-shift,data)
        if reverse<0 or not operator.resonant_groups[reverse]:
            raise ValueError('quadratic reconstruction requires reversal-symmetric virtual exclusions')
        if int(np.abs(shift).sum())!=3:
            raise ValueError('fixed Fermi shifts must have degree three')
        initial=np.maximum(-shift,0)
        value=_field_value(0,initial,shift,data,np.zeros(1,np.int64),1000000000,operator.native._field_cache())
        minimum=min(minimum,float(abs(value)))
        if abs(value)<operator.zero:groups.update((int(group),int(reverse)))
    return np.asarray(sorted(groups),np.int64),dict(
        selected_virtual_shift_groups=int(np.count_nonzero(operator.resonant_groups)),
        threshold_sensitive_shift_groups=len(groups),minimum_selected_amplitude_cm=float(minimum))


@njit(nogil=True)
def diagonal_threshold_remainder(states, groups, data, zero, tolerance, memo):
    """Retain the original cutoff exactly; no weak virtual term is dropped."""
    answer=np.zeros(len(states));counter=np.zeros(1,np.int64)
    for row in range(len(states)):
        for group in groups:
            shift=data.shifts[group]
            denominator=-np.dot(data.omega,shift.astype(np.float64))
            if abs(denominator)<=tolerance:
                # The original kernel also omits these sub-cutoff poles.
                continue
            value=_field_value(0,states[row],shift,data,counter,1000000000,memo)
            if abs(value)<zero:
                answer[row]+=(np.conjugate(value)*value).real/denominator
    return answer
