"""Energy-shifted fitted-potential actions matched C1 to a local Miller channel.

Actions/logits are dimensionless, energies and scalar shifts are cm^-1.
This is a channel approximation, not an instanton or quantum propagator.
Source energies already contain transverse levels; they are not subtracted
again. Physical open-channel thresholds remain unshifted. The quantum
scalar comes from the local quartic normal form, not high derivatives of
a sparsely interpolated IRC. References: 10.1021/acs.jpca.4c00452 and
10.1063/5.0254982; the compact C1 contact is our additional prescription.
"""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import log_expit


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or np.iscomplexobj(value):
        raise ValueError(f'{name}: finite real scalar required')
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f'{name}: finite real scalar required')
    return value


@dataclass(frozen=True)
class MillerActionChannel:
    """An uncoupled/diagonal normal-form branch E=A+B*I+C*I**2.

    A contains the quantum scalar exactly once. B must be positive at I=0.
    The positive-slope branch is used; no absolute-value repair is allowed.
    """
    A_cm: float
    B_cm: float
    C_cm: float

    def __post_init__(self):
        for name in ('A_cm', 'B_cm', 'C_cm'):
            object.__setattr__(self, name, _real(getattr(self, name), name))
        if self.B_cm <= 0:
            raise ValueError('positive Miller saddle slope required')

    def logit(self, energy_cm, derivative=0):
        E = np.asarray(energy_cm, dtype=float)
        if not np.all(np.isfinite(E)) or derivative not in (0, 1):
            raise ValueError('finite energies and derivative 0/1 required')
        discriminant = self.B_cm**2+4*self.C_cm*(E-self.A_cm)
        if np.any(discriminant <= 0):
            raise ValueError('energy outside increasing Miller action branch')
        slope = np.sqrt(discriminant)
        if derivative:
            return -2*np.pi/slope
        action = 2*(E-self.A_cm)/(self.B_cm+slope)
        return -2*np.pi*action


def miller_action_decomposition(normal_form, bath_state):
    """Separate quantum scalar and classical action polynomial of the SAME NF.

    The Weyl polynomial retains potential, metric and scalar operator terms.
    Weyl(I**2)=Ihat**2-1/4, whereas Weyl(J**2)=Jhat**2+1/4.
    Cubic Moyal contractions contribute to the constant polynomial term.
    Resonant off-diagonal polyads must use the resident matrix treatment;
    this scalar adapter explicitly rejects them rather than deleting them.
    """
    from matrix_trinity.transition_state import (
        TransitionStateNormalForm, transition_state_channel_matrix)
    if not isinstance(normal_form, TransitionStateNormalForm):
        raise TypeError('TransitionStateNormalForm required')
    field = normal_form.field
    r = field.reaction_mode
    stable = [i for i in range(len(field.signed_frequencies_cm)) if i != r]
    n = np.asarray(bath_state)
    if n.shape != (len(stable),) or n.dtype.kind not in 'iu' or np.any(n < 0):
        raise ValueError('nonnegative integer bath occupations required')
    J = dict(zip(stable, n+.5))
    classical = np.array([field.barrier_energy_cm, 0., 0.])
    for key, coefficient in normal_form.polynomial.items():
        if abs(complex(coefficient).imag) > 1e-9*max(1., abs(coefficient)):
            raise ValueError('real diagonal normal form required')
        powers = np.array(key).reshape(-1, 2)
        if np.any(powers[:, 0] != powers[:, 1]):
            raise ValueError('resonant off-diagonal channel requires matrix treatment')
        degree = int(sum(key))
        if degree == 0:
            continue
        if degree not in (2, 4):
            raise ValueError('diagonal quadratic/quartic action polynomial required')
        term = float(complex(coefficient).real)
        for i in stable:
            term *= J[i]**powers[i, 0]
        classical[powers[r, 0]] += term
    quantum = np.array([transition_state_channel_matrix(normal_form, I, [n])[0, 0].real
                        for I in (-1., 0., 1.)])
    coefficients = np.array([quantum[1], (quantum[2]-quantum[0])/2,
                            (quantum[2]+quantum[0]-2*quantum[1])/2])
    if not np.allclose(coefficients[1:], classical[1:], atol=1e-7, rtol=1e-10):
        raise ValueError('quantum/classical difference is not a scalar energy shift')
    scalar = float(coefficients[0]-classical[0])
    return dict(quantum_channel=MillerActionChannel(*coefficients),
                classical_A_B_C_cm=classical, quantum_shift_cm=scalar,
                kinetic_metric_terms_included=True,
                basis_id=field.basis_id, occupation=n.tolist())


class ActionLogitCurve:
    """Frozen C1 source action, no energy extrapolation or refitting of rates."""
    def __init__(self, energies_cm, logits, *, source_id):
        E, y = np.asarray(energies_cm), np.asarray(logits)
        if (E.ndim != 1 or len(E) < 4 or E.shape != y.shape
                or np.iscomplexobj(E) or np.iscomplexobj(y)
                or not np.all(np.isfinite(E)) or not np.all(np.isfinite(y))
                or np.any(np.diff(E) <= 0) or np.any(np.diff(y) > 0)):
            raise ValueError('ordered finite energies and nonincreasing action logits required')
        if not isinstance(source_id, str) or not source_id:
            raise ValueError('source identity required')
        self.energies_cm = np.array(E, float, copy=True)
        self.logits = np.array(y, float, copy=True)
        self.energies_cm.setflags(write=False); self.logits.setflags(write=False)
        self.source_id = source_id
        self.curve = PchipInterpolator(E, y, extrapolate=False)

    @classmethod
    def from_physical_path(cls, path, energies_cm, *, epsabs=1e-9):
        """Action of the fitted potential with its physical kinetic metric.

        This is the default ZAFF-fit route: curvature-dependent SCT mass is
        deliberately not used. The resident path container also carries the
        physical mass-weighted arc needed by this quadrature.
        """
        return cls.from_sct_path(path, energies_cm, model="zct", epsabs=epsabs)

    @classmethod
    def from_sct_path(cls, path, energies_cm, *, model="sct", epsabs=1e-9):
        """Reuse resident SCT quadrature on a frozen surface-derived path.

        Energies include transverse contributions and lie strictly above the
        source endpoints and at/below the barrier. Any native ZAFF/EVB path
        can use this adapter after its geometry and channel qualification.
        """
        from .advanced_tunneling import SCTPath, sct_log_transmission
        if not isinstance(path, SCTPath):
            raise TypeError("qualified SCTPath required")
        E = np.asarray(energies_cm)
        if (np.iscomplexobj(E) or E.ndim != 1 or len(E) < 4
                or not np.all(np.isfinite(E))
                or np.any(E <= max(path.adiabatic_potential_cm[[0, -1]]))
                or np.any(E > max(path.adiabatic_potential_cm))):
            raise ValueError("subbarrier energies inside resident path support required")
        lp = np.array([sct_log_transmission(path, e, model=model, epsabs=epsabs) for e in E])
        return cls(E, np.log(-np.expm1(lp))-lp,
                   source_id=path.basis_id+":"+model+":resident-quadrature")

    def __call__(self, energies_cm, derivative=0):
        E = np.asarray(energies_cm, dtype=float)
        if (derivative not in (0, 1) or not np.all(np.isfinite(E))
                or np.any(E < self.energies_cm[0]) or np.any(E > self.energies_cm[-1])):
            raise ValueError('source action outside frozen energy support')
        return self.curve(E, nu=derivative)


class PollakC1Continuation:
    """SI compact quintic contact for an energy-shifted SCT/path action.

    Supply the VPT2 scalar AND the part already included in the source.
    No scalar is added to the local Miller channel. Contact and span are
    explicit physical-model inputs, never optimized against reference rates.
    """
    def __init__(self, source, local_channel, *, quantum_shift_cm,
                 source_included_shift_cm, contact_energy_cm, matching_span_cm,
                 physical_threshold_cm):
        if not isinstance(source, ActionLogitCurve) or not isinstance(local_channel, MillerActionChannel):
            raise TypeError('ActionLogitCurve and MillerActionChannel required')
        self.source, self.local_channel = source, local_channel
        for name, value in dict(quantum_shift_cm=quantum_shift_cm,
                source_included_shift_cm=source_included_shift_cm,
                contact_energy_cm=contact_energy_cm, matching_span_cm=matching_span_cm,
                physical_threshold_cm=physical_threshold_cm).items():
            setattr(self, name, _real(value, name))
        if self.matching_span_cm <= 0:
            raise ValueError('positive matching span required')
        self.residual_shift_cm = self.quantum_shift_cm-self.source_included_shift_cm
        self.outer_lower_cm = source.energies_cm[0]+self.residual_shift_cm
        self.outer_upper_cm = source.energies_cm[-1]+self.residual_shift_cm
        bottom = self.contact_energy_cm-self.matching_span_cm
        if (bottom < max(self.outer_lower_cm, self.physical_threshold_cm)
                or self.contact_energy_cm > min(self.outer_upper_cm, local_channel.A_cm)):
            raise ValueError('contact interval outside common subbarrier action support')
        self.d0 = float(local_channel.logit(self.contact_energy_cm)-self.outer(self.contact_energy_cm))
        self.d1 = float(local_channel.logit(self.contact_energy_cm, 1)-self.outer(self.contact_energy_cm, 1))

    def outer(self, energy_cm, derivative=0):
        return self.source(np.asarray(energy_cm)-self.residual_shift_cm, derivative)

    def logit(self, energy_cm, derivative=0):
        E = np.asarray(energy_cm, dtype=float)
        if derivative not in (0, 1) or not np.all(np.isfinite(E)):
            raise ValueError('finite energies and derivative 0/1 required')
        # Closed physical channels are handled by log_transmission, not by an
        # invented action value. No source extrapolation at a missing threshold.
        if np.any(E < self.physical_threshold_cm):
            raise ValueError('action requested below physical threshold')
        result = np.empty_like(E)
        center = E >= self.contact_energy_cm
        if np.any(center):
            result[center] = self.local_channel.logit(E[center], derivative)
        if np.any(~center):
            x = E[~center]
            t = np.clip((x-self.contact_energy_cm+self.matching_span_cm)/self.matching_span_cm, 0., 1.)
            eta = t**3*(10-15*t+6*t*t)
            linear = self.d0+self.d1*(x-self.contact_energy_cm)
            if derivative:
                deta = 30*t*t*(1-t)**2/self.matching_span_cm
                result[~center] = self.outer(x, 1)+deta*linear+eta*self.d1
            else:
                result[~center] = self.outer(x)+eta*linear
        return result

    def log_transmission(self, energies_cm):
        E = np.asarray(energies_cm, dtype=float)
        if not np.all(np.isfinite(E)):
            raise ValueError('finite energies required')
        result = np.full_like(E, -np.inf)
        active = E > self.physical_threshold_cm
        if np.any(active):
            result[active] = log_expit(-self.logit(E[active]))
        return result

    def qualification(self, maximum_energy_cm, *, samples=2001):
        """Exact polynomial-segment slope check in the join, sampled elsewhere.

        Join = cubic PCHIP plus a degree-six compact correction. Its derivative
        extrema are found from polynomial roots on every intersecting segment.
        This prevents sparse samples from hiding a nonmonotone contact.
        """
        from numpy.polynomial import Polynomial
        high = _real(maximum_energy_cm, 'maximum energy')
        if not isinstance(samples, int) or samples < 4 or high < self.contact_energy_cm:
            raise ValueError('energy range through contact and samples>=4 required')
        low = max(self.physical_threshold_cm, self.outer_lower_cm)
        E = np.linspace(low, high, samples)
        values, slopes = self.logit(E), self.logit(E, 1)
        start = self.contact_energy_cm-self.matching_span_cm
        edges = self.source.energies_cm+self.residual_shift_cm
        eta0 = Polynomial([0., 1.])/self.matching_span_cm
        candidates = [start, self.contact_energy_cm]
        for i in range(len(edges)-1):
            a, b = max(start, edges[i]), min(self.contact_energy_cm, edges[i+1])
            if a >= b:
                continue
            # Local coordinate prevents loss of significance in powers of cm^-1.
            z = Polynomial([a-edges[i], 1.])
            cubic = Polynomial(self.source.curve.c[:, i][::-1])(z)
            t = eta0(Polynomial([a-start, 1.]))
            contact = t**3*(10-15*t+6*t*t)*Polynomial([self.d0+self.d1*(a-self.contact_energy_cm), self.d1])
            second = (cubic+contact).deriv(2)
            roots = second.roots()
            candidates.extend([a, b])
            candidates.extend(a+root.real for root in roots if abs(root.imag) < 1e-8 and 0 < root.real < b-a)
        maximum_slope = max(float(np.max(slopes)), float(np.max(self.logit(candidates, 1))))
        maximum_positive = max(0., maximum_slope)
        return dict(schema='matrix.kinetics.pollak_c1.qualification.v1',
            monotonicity_passed=maximum_positive <= 1e-10,
            maximum_positive_logit_slope_per_cm=maximum_positive,
            contact_residual_logit=self.d0, contact_residual_slope_per_cm=self.d1,
            join_derivative_extrema_checked=True, sampled_energy_range_cm=[low, high],
            no_source_extrapolation=True, physical_threshold_cm=self.physical_threshold_cm,
            source_id=self.source.source_id, quantum_shift_cm=self.quantum_shift_cm,
            source_included_shift_cm=self.source_included_shift_cm,
            residual_shift_cm=self.residual_shift_cm,
            contact_energy_cm=self.contact_energy_cm, matching_span_cm=self.matching_span_cm,
            finite_actions=bool(np.all(np.isfinite(values))),
            scalar_correction_applied_to_local_again=False,
            absolute_molecular_accuracy_qualified=False)
