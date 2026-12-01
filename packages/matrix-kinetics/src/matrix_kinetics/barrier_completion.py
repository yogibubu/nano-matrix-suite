"""Experimental ground-channel SCTST/SCT action matching and overlap subtraction.

The matching rule is a declared interpolation model, not Wagner's three-Eckart
formula or a derivation of multidimensional SCTST. It preserves the local VPT2
action near the top and uses the actual SCT action in the deep region.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import log_expit
from .advanced_tunneling import SCTPath, sct_log_transmission, kinetic_scale_cm


@dataclass(frozen=True)
class LocalVPT2Barrier:
    """E(a)=top-frequency*a-x_ff*a**2, a=theta/pi, on its monotone branch.

    Parameters describe one explicitly prepared ground transverse channel.
    They must include the same transverse energy origin used by the SCT path.
    No tensor component is reinterpreted here as an HDCPT2 correction to ZPE.
    """
    top_cm: float
    frequency_cm: float
    x_ff_cm: float
    basis_id: str

    def __post_init__(self):
        for name in ('top_cm', 'frequency_cm', 'x_ff_cm'):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isscalar(value) or not np.isfinite(value):
                raise ValueError('finite real local barrier parameters required')
        if self.frequency_cm <= 0 or self.x_ff_cm > 0 or not self.basis_id:
            raise ValueError('positive frequency, nonpositive x_ff and basis identity required')

    @property
    def lower_support_cm(self):
        if self.x_ff_cm == 0:
            return -np.inf
        return self.top_cm + self.frequency_cm**2/(4*self.x_ff_cm)

    def action(self, energy_cm):
        if not np.isfinite(energy_cm):
            raise ValueError('finite local energy required')
        if energy_cm < self.lower_support_cm:
            raise ValueError('energy outside the monotone local VPT2 branch')
        depth = self.top_cm-energy_cm
        radicand = max(0., self.frequency_cm**2+4*self.x_ff_cm*depth)
        return float(2*np.pi*depth/(self.frequency_cm+np.sqrt(radicand)))


@dataclass(frozen=True)
class NormalFormChannelAction:
    """Certified local action of a full multidimensional TRINITY QNF channel.

    Bath resonances, kinetic derivatives and quantum scalars remain in the
    channel matrix. Eigenvalues are ordered; no diagonal occupation fit is made.
    The finite bath basis and the reactive action interval are explicit.
    """
    normal_form: object
    bath_states: object
    channel: int = 0
    action_interval: tuple = (-2.,2.)

    def __post_init__(self):
        from matrix_trinity.transition_state import (
            TransitionStateNormalForm,transition_state_channel_matrix,
            transition_state_transmission)
        if not isinstance(self.normal_form,TransitionStateNormalForm):
            raise TypeError('TRINITY TransitionStateNormalForm required')
        if not self.normal_form.field.basis_id:
            raise ValueError('normal form must have an explicit coordinate basis identity')
        basis=np.asarray(self.bath_states)
        if basis.ndim!=2 or basis.dtype.kind not in 'iu':
            raise ValueError('integer finite bath occupation basis required')
        if (isinstance(self.channel,(bool,np.bool_)) or not isinstance(self.channel,(int,np.integer))
                or not 0<=self.channel<len(basis)):
            raise ValueError('included finite channel index required')
        interval=np.asarray(self.action_interval)
        if (interval.shape!=(2,) or np.iscomplexobj(interval) or not np.all(np.isfinite(interval))
                or not interval[0]<0<interval[1]):
            raise ValueError('finite action interval straddling zero required')
        basis=tuple(map(tuple,basis.tolist()))
        object.__setattr__(self,'bath_states',basis)
        object.__setattr__(self,'action_interval',tuple(map(float,interval)))
        # TRINITY certifies positive matrix slope throughout the interval.
        e=float(np.linalg.eigvalsh(transition_state_channel_matrix(
            self.normal_form,0.,np.asarray(basis,dtype=int)))[self.channel])
        transition_state_transmission(self.normal_form,e,np.asarray(basis,dtype=int),
            channels=[self.channel],action_interval=self.action_interval)

    @property
    def basis_id(self):
        return self.normal_form.field.basis_id

    def _energy(self,action):
        from matrix_trinity.transition_state import transition_state_channel_matrix
        return float(np.linalg.eigvalsh(transition_state_channel_matrix(self.normal_form,
            action,np.asarray(self.bath_states,dtype=int)))[self.channel])

    @property
    def top_cm(self):
        return self._energy(0.)

    @property
    def lower_support_cm(self):
        return self._energy(self.action_interval[0])

    @property
    def upper_support_cm(self):
        return self._energy(self.action_interval[1])

    def action(self,energy_cm):
        from matrix_trinity.transition_state import transition_state_transmission
        row=transition_state_transmission(self.normal_form,energy_cm,
            np.asarray(self.bath_states,dtype=int),channels=[self.channel],
            action_interval=self.action_interval)
        return float(-np.pi*row['reactive_actions'][0])


def sct_local_action_overlap(*, top_cm, potential_second_cm, potential_third_cm,
                             potential_fourth_cm, mass_ratio, mass_first,
                             mass_second, basis_id):
    """Classical Birkhoff overlap through V4 and V3**2 of an SCT path.

    Derivatives refer to the SAME mass-weighted IRC arc as the SCT potential.
    Transform dx=sqrt(m_eff(s))*ds before expanding the potential. This removes
    the variable mass from the classical action; its first two derivatives
    contribute to the transformed cubic and quartic. No quantum ordering scalar
    or extra transverse ZPE is subtracted as part of this classical overlap.
    """
    values=np.asarray([potential_second_cm,potential_third_cm,potential_fourth_cm,
                       mass_ratio,mass_first,mass_second])
    if np.iscomplexobj(values) or not np.all(np.isfinite(values)) or mass_ratio <= 0:
        raise ValueError('finite path derivatives and positive effective mass required')
    v2,v3,v4,m,m1,m2=map(float,values)
    if v2 >= 0:
        raise ValueError('negative potential curvature at the barrier top required')
    f2=v2/m
    f3=v3/m**1.5-1.5*v2*m1/m**2.5
    f4=v4/m**2-3*v3*m1/m**3+v2*(4.75*m1*m1/m**4-2*m2/m**3)
    K=kinetic_scale_cm()
    omega=np.sqrt(-K*f2)
    quartic=-K*K*f4/(16*omega**2)
    cubic=-5*K**3*f3*f3/(48*omega**4)
    overlap=LocalVPT2Barrier(top_cm,float(omega),float(quartic+cubic),basis_id)
    diagnostics=dict(formulation='classical_1D_Birkhoff_V4_and_V3_squared',
        constant_mass_coordinate='dx=sqrt(m_eff(s))*ds',
        transformed_potential_second_cm=f2,transformed_potential_third_cm=f3,
        transformed_potential_fourth_cm=f4,cubic_squared_x_ff_cm=float(cubic),
        quartic_x_ff_cm=float(quartic),quantum_ordering_scalar_subtracted=False,
        additional_transverse_ZPE_subtracted=False)
    return overlap,diagnostics


@dataclass(frozen=True)
class SCTSTPathCompletion:
    """C2 smooth ground-channel action matching with an optional local overlap.

    Below matching_low_cm: unmodified SCT action, including its effective mass.
    Above matching_high_cm up to the top: unmodified local VPT2 action.
    Both actions are blended only inside the declared matching interval.

    When overlap is supplied, the preferable matching rule is instead
    theta=theta_SCT+w*(theta_SCTST-theta_overlap). The complete nonlocal SCT
    action is retained and only the local residual is switched off at depth.
    Local quantum scalar shifts can then differ from the physical path top;
    the classical overlap top must equal the path top in the same energy zero.

    This avoids multiplying two tunneling corrections. A common basis, energy
    zero, top and physical asymptotes must be established by the caller.
    Sensitivity to the interval is part of validation, never a fit to exact rates.
    """
    local: LocalVPT2Barrier | NormalFormChannelAction
    path: SCTPath
    matching_low_cm: float
    matching_high_cm: float
    asymptotes_confirmed: bool = False
    overlap: LocalVPT2Barrier | None = None

    def __post_init__(self):
        if not isinstance(self.local,(LocalVPT2Barrier,NormalFormChannelAction)) or not isinstance(self.path,SCTPath):
            raise TypeError('local VPT2/QNF action and SCTPath required')
        if self.asymptotes_confirmed is not True:
            raise ValueError('physical asymptotes must be explicitly confirmed')
        if self.local.basis_id != self.path.basis_id:
            raise ValueError('same channel basis identity required')
        physical_top=float(self.path.adiabatic_potential_cm.max())
        reference=self.local if self.overlap is None else self.overlap
        if not isinstance(reference,LocalVPT2Barrier) or reference.basis_id != self.local.basis_id:
            raise ValueError('overlap must describe the same channel basis')
        if abs(reference.top_cm-physical_top) > 1.e-8:
            raise ValueError('local and path barrier tops must share the same energy origin')
        low, high = self.matching_low_cm, self.matching_high_cm
        if not np.all(np.isfinite([low, high])) or not self.threshold_cm < low < high < physical_top:
            raise ValueError('threshold < matching low < matching high < top required')
        # Keep the entire interpolation interval on the valid local branch.
        if low <= max(self.local.lower_support_cm,reference.lower_support_cm):
            raise ValueError('matching interval exceeds local VPT2 support')
        self.local.action(physical_top)
        if isinstance(self.local,NormalFormChannelAction) and self.local.channel!=0:
            raise ValueError('only the lowest transverse channel is qualified for ground SCT paths')
        if self.path.transverse_energy_model not in {
                'harmonic_transverse_ground_state',
                'unregularized_perturbative_transverse_ground_state'}:
            raise ValueError('an explicitly prepared ground transverse channel is required')

    @property
    def threshold_cm(self):
        return float(max(self.path.adiabatic_potential_cm[0], self.path.adiabatic_potential_cm[-1]))

    def action(self, energy_cm):
        physical_top=float(self.path.adiabatic_potential_cm.max())
        if not np.isfinite(energy_cm) or not self.threshold_cm < energy_cm <= physical_top:
            raise ValueError('open-channel subbarrier energy required')
        if self.overlap is None and energy_cm >= self.matching_high_cm:
            return self.local.action(energy_cm)
        logp = sct_log_transmission(self.path, energy_cm, model='sct')
        # theta=0.5*log((1-P)/P), evaluated without exponent overflow.
        path_action = .5*(np.log(-np.expm1(logp))-logp)
        if energy_cm <= self.matching_low_cm:
            return float(path_action)
        t = min(1.,(energy_cm-self.matching_low_cm)/(self.matching_high_cm-self.matching_low_cm))
        weight = t**3*(10+t*(-15+6*t))
        if self.overlap is not None:
            return float(path_action+weight*(self.local.action(energy_cm)-self.overlap.action(energy_cm)))
        return float((1-weight)*path_action+weight*self.local.action(energy_cm))

    def log_transmission(self, energy_cm):
        if not np.isfinite(energy_cm):
            raise ValueError('finite energy required')
        if energy_cm <= self.threshold_cm:
            return -np.inf
        if energy_cm > float(self.path.adiabatic_potential_cm.max()):
            raise ValueError('above-barrier continuation is not qualified for this hybrid model')
        return float(log_expit(-2*self.action(energy_cm)))

    def metadata(self):
        return dict(schema='matrix.kinetics.sctst_sct_completion.v1', experimental=True,
            channel='transverse_ground', basis_id=self.local.basis_id,
            local_model=('multidimensional_QNF4_channel' if isinstance(self.local,NormalFormChannelAction)
                         else 'VPT2'), deep_model='SCT_potential_and_effective_mass',
            matching_rule=('quintic_C2_overlap_subtraction' if self.overlap is not None
                           else 'quintic_C2_action_interpolation'),
            overlap_subtracted=self.overlap is not None,
            matching_window_cm=[self.matching_low_cm,self.matching_high_cm],
            energy_origin='shared_explicit', threshold_cm=self.threshold_cm,
            above_barrier_qualified=False, molecular_rate_qualified=False,
            local_asymptotic_matching_order_in_energy=2 if self.overlap is not None else None,
            multidimensional_coupling_equivalence_proven=False)
