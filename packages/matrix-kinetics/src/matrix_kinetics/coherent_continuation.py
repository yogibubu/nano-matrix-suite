"""Coherent scalar-channel continuation of the local quantum normal form.

A nonmonotone transverse-channel potential is an effective 1D scattering
problem. It cannot be replaced by expit(-2*sum(forbidden actions)): allowed
wells carry phases and may support resonances. This module retains them and
uses the existing flux-conserving discrete resolvent. It does not assert an
exact multidimensional molecular scattering Hamiltonian.
"""
from dataclasses import dataclass
import numpy as np
from .path_continuation import ActionEquivalentEckartCore,C1PathContinuation
from .quartic_path_core import discrete_1d_transmission


@dataclass(frozen=True)
class QuantumNormalFormEckart:
    """Symmetric operator with E(I)=A+B*I+C*I^2 quantum barrier parameters.

    Let D=B^2/(4C), a=sqrt(2C/K). The operator potential is
    A-D+(D+C/4)*sech(a*x)^2. Its exact scattering formula contains
    sqrt((D+C/4)/C-1/4)=B/(2C), hence recovers the prescribed Miller action,
    with the exact open-lead threshold factor retained. The C/4 belongs to
    the operator, not to a second correction of the Miller energy A.
    """
    A_cm: float
    B_cm: float
    C_cm: float

    def __post_init__(self):
        # The existing core owns finite/positive validation.
        ActionEquivalentEckartCore(self.A_cm,self.B_cm,self.C_cm)

    @property
    def operator_core(self):
        return ActionEquivalentEckartCore(self.A_cm+self.C_cm/4,
                                          float(np.hypot(self.B_cm,self.C_cm)),self.C_cm)

    @property
    def threshold_cm(self):return self.A_cm-self.B_cm**2/(4*self.C_cm)

    def log_transmission(self,energies_cm):
        E=np.asarray(energies_cm,float)
        if not np.all(np.isfinite(E)):raise ValueError('finite energies required')
        y=np.pi*np.sqrt(np.maximum((E-self.threshold_cm)/self.C_cm,0.))
        b=np.pi*self.B_cm/(2*self.C_cm)
        with np.errstate(divide='ignore',invalid='ignore'):
            log_sinh=y+np.log(-np.expm1(-2*y))-np.log(2.)
        log_cosh=np.logaddexp(b,-b)-np.log(2.)
        result=-np.logaddexp(0.,2*(log_cosh-log_sinh))
        return np.where(E>self.threshold_cm,result,-np.inf)


class CoherentChannelContinuation:
    """Retain every source tail extremum and resolve its coherent transmission.

    C1 construction uses the resident owner with a declared energy span.
    Unlike a near-contact rejection test, the bridge matches both endpoints
    exactly even when the unjoined slopes differ. That diagnostic is retained
    in metadata; the bridge span is not a potential-error tolerance. Source extrema are explicitly enabled; the scalar-action
    shortcut is not used. Grid refinement only samples this frozen analytic /
    interpolated potential: there is no new electronic or DVR acquisition.
    """
    def __init__(self,path,A_cm,B_cm,C_cm,*,bridge_energy_span_cm=10.,saddle_resolution_cm=10.):
        self.normal_form_core=QuantumNormalFormEckart(A_cm,B_cm,C_cm)
        self.continuation=C1PathContinuation(path,self.normal_form_core.operator_core,
            contact_tolerance_cm=bridge_energy_span_cm,allow_source_extrema=True,source_interpolation='cubic_spline',contact_mismatch_budget_cm=np.inf,saddle_resolution_cm=saddle_resolution_cm)

    def transmission(self,energies_cm,*,maximum_step=.002,check_flux=True):
        if not np.isscalar(maximum_step) or not np.isfinite(maximum_step) or maximum_step<=0:
            raise ValueError('finite positive spatial step required')
        model=self.continuation
        count=max(5,int(np.ceil((model.right-model.left)/maximum_step))+1)
        grid=np.linspace(model.left,model.right,count)
        potential=model.potential(grid)
        result=discrete_1d_transmission(grid,potential,energies_cm,check_flux=check_flux)
        result.update(maximum_step=float(grid[1]-grid[0]),
            finite_lead_threshold_cm=float(max(potential[0],potential[-1])),
            retained_tail_extrema_preserved=True,coherent_multibarrier_scattering=True)
        return result

    def metadata(self):
        out=self.continuation.metadata()
        out.update(schema='matrix.kinetics.coherent_channel_continuation.v1',
            quantum_normal_form_A_B_C_cm=[self.normal_form_core.A_cm,self.normal_form_core.B_cm,self.normal_form_core.C_cm],
            operator_scalar_correction_cm=self.normal_form_core.C_cm/4,
            bridge_energy_span_cm=self.continuation.contact_tolerance_cm,
            quantum_ordering='A is the Miller scalar; the operator top is A+C/4',
            propagation='resident flux-conserving discrete 1D resolvent; allowed-well phases retained',
            channel_model='independent adiabatic channels; no off-diagonal transverse nonadiabatic coupling claimed',
            coherent_multibarrier_scattering=True,absolute_molecular_accuracy_qualified=False)
        return out
