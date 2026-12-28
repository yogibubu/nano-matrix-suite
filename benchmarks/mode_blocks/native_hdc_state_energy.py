"""Compiled HDCPT2 occupation energies from the supplied curvilinear field.

No polynomial fit in occupations and no variational mixing is performed.
The pair regularization and its exact-degeneracy convention are those of the
existing scalar HDCPT2 implementation.
"""
import numpy as np
from numba import njit
from matrix_vpt2_vci.hdcpt2 import _hybrid_cubic_term
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.native_resonant_property import NativeResonantProperty,_field_value,_valid_step
from matrix_trinity.reduced_resonant_transitions import PairReducedField
from native_effective_operator import quartic_expectation_indexed

_hybrid_native=njit(cache=True)(_hybrid_cubic_term)


@njit(nogil=True)
def _energies(states,data,f4,g2,scalar,alpha,beta,tolerance,memo):
    energies=np.empty(len(states));degenerate=np.zeros(len(states),np.int64)
    for row in range(len(states)):
        state=states[row];counter=np.zeros(1,np.int64)
        energy=np.dot(data.omega,state+.5)+quartic_expectation_indexed(state,f4,g2,scalar)
        for group in range(data.offsets[0],data.offsets[1]):
            shift=data.shifts[group].astype(np.int64)
            if not np.any(shift) or not _valid_step(state,shift):continue
            coupling=_field_value(0,state,shift,data,counter,1000000000,memo)
            if abs(coupling)<1e-14:continue
            gap=-np.dot(data.omega,shift.astype(np.float64))
            if abs(gap)<=tolerance:gap=0.;degenerate[row]+=1
            energy+=_hybrid_native(abs(coupling),gap,alpha,beta)
        energies[row]=energy
    return energies,degenerate


def native_hdc_state_energies(field,states,*,modalized=None,alpha=1.,beta_cm2=5e5,degeneracy_tolerance_cm=1e-8):
    """Return absolute HDCPT2 energies, including the equilibrium scalar term."""
    states=np.asarray(states)
    if states.ndim!=2 or states.dtype.kind not in 'iu' or np.any(states<0):
        raise ValueError('Nonnegative integer occupations required')
    if not np.isfinite(alpha) or alpha<=0 or not np.isfinite(beta_cm2) or beta_cm2<0 or not np.isfinite(degeneracy_tolerance_cm) or degeneracy_tolerance_cm<0:
        raise ValueError('Valid published HDCPT2 controls required')
    modal=_modalize_sonic_field(field) if modalized is None else modalized
    w,_,f3,f4,g1,g2=modal;n=len(w)
    if states.shape[1]!=n:raise ValueError('Occupation and field mode counts disagree')
    zero4=np.zeros_like(f4)
    provider=NativeResonantProperty(PairReducedField(w,f3,zero4,g1,zero4,{},prepare_codes=False),
        np.zeros((1,n)),np.zeros((1,n,n)),np.zeros((1,n,n,n)),moment_cache_bytes=0)
    energies,degenerate=_energies(np.asarray(states,np.int64),provider.data,f4,g2,float(field.pseudopotential_cm),
        float(alpha),float(beta_cm2),float(degeneracy_tolerance_cm),provider._field_cache())
    if not np.all(np.isfinite(energies)):raise ValueError('Nonfinite HDCPT2 energy')
    return energies,dict(method='scalar-HDCPT2',variational_mixing=False,occupation_polynomial_fit=False,
        alpha=float(alpha),beta_cm2=float(beta_cm2),degeneracy_tolerance_cm=float(degeneracy_tolerance_cm),
        degenerate_cubic_terms=degenerate.tolist(),potential_and_metric_retained=True,
        supplied_equilibrium_scalar_cm=float(field.pseudopotential_cm))
