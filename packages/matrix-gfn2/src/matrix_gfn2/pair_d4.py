"""Element-pair overrides of existing two-body D4 strength and BJ damping.

Atomic reference polarizabilities, charge scaling and the three-body term are
preserved. The correction is the difference of two existing D4 pair factors;
its charge derivative enters the same self-consistent Fock as its energy.
"""
from dataclasses import dataclass, replace

import numpy as np

from .dispersion import D4PreparedGeometry, d4_two_body, d4_fock


@dataclass(frozen=True)
class PairD4Override:
    elements: tuple[int, int]
    strength: float = 1.0
    a2_bohr: float = 5.0

    def __post_init__(self):
        z = tuple(sorted(self.elements))
        if (len(z) != 2 or any(type(i) is not int or i < 1 for i in z)
                or z[0] == z[1] or not np.isfinite(self.strength)
                or not np.isfinite(self.a2_bohr) or self.strength <= 0
                or self.a2_bohr < 0):
            raise ValueError('Pair D4 overrides require two distinct elements and positive strength')
        object.__setattr__(self, 'elements', z)


def pair_factor_difference(kernel, atomic_numbers, overrides):
    """Return a symmetric factor change, exactly zero on unselected pairs."""
    if not isinstance(kernel.d4_prepared, D4PreparedGeometry):
        raise ValueError('Pair D4 overrides currently require a dense D4 reference')
    z = np.asarray(atomic_numbers, dtype=int)
    x = np.asarray(kernel.coordinates_bohr)
    if z.shape != (len(x),):
        raise ValueError('Atom metadata do not match the D4 geometry')
    rules = tuple(overrides)
    if len({r.elements for r in rules}) != len(rules):
        raise ValueError('Repeated element-pair D4 override')
    p = kernel.d4_parameters
    ratio = kernel.d4_prepared.ratio
    r = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    delta = np.zeros_like(kernel.d4_prepared.pair_factor)
    for rule in rules:
        a, b = rule.elements
        mask = ((z[:, None] == a) & (z[None, :] == b)) | ((z[:, None] == b) & (z[None, :] == a))
        if rule.strength == 1 and rule.a2_bohr == p.a2:
            continue
        radius = p.a1 * np.sqrt(ratio[mask]) + rule.a2_bohr
        rr = r[mask]
        if np.any(rr <= 0) or np.any(radius <= 0):
            raise ValueError('Overlapping atoms or invalid D4 damping radius')
        factor = (p.s6 / (rr**6 + radius**6)
                  + p.s8 * ratio[mask] / (rr**8 + radius**8)
                  + p.s10 * ratio[mask]**2 / (rr**10 + radius**10))
        delta[mask] = rule.strength * factor - kernel.d4_prepared.pair_factor[mask]
    return delta


class PairD4Correction:
    """Charge-self-consistent difference of selected D4 two-body pairs."""

    def __init__(self, kernel, state, overrides):
        if (not np.array_equal(state.coordinates_bohr, kernel.coordinates_bohr)
                or state.overlap.shape != kernel.overlap.shape):
            raise ValueError('Retained orbitals and D4 kernel have different geometries')
        self.kernel = kernel
        self.state = state
        occupations = state.alpha_occupations + state.beta_occupations
        self.reference_density = (state.coefficients * occupations) @ state.coefficients.T
        self.prepared = replace(kernel.d4_prepared,
            pair_factor=pair_factor_difference(kernel, state.atomic_numbers, overrides))

    def evaluate(self, density):
        k = self.kernel
        _, dm = k._observables(np.asarray(density) - self.reference_density)
        charges = k.reference_multipoles.charges + dm.charges
        result = d4_two_body(k.coordinates_bohr, charges, k.d4_coordination,
            k.d4_models, k.d4_parameters, prepared=self.prepared)
        fock = d4_fock(k.overlap, self.state.ao_atom, result.charge_derivative_hartree)
        return fock, float(result.energy_hartree)


def native_pair_d4_scf(calculator, reference_result, correction, **solver_options):
    """Relax the existing native functional with a pair-only D4 replacement.

    The caller constructs the response kernel before requalifying the native
    reference, because model construction may replace a native Hamiltonian.
    Spin polarization is unchanged; alpha/beta populations and temperature are
    those of the reference. No atom parameters or nuclear terms are modified.
    """
    from .scf_recovery import newton_spin_scf
    from .scc import electronic_entropy_energy
    state = reference_result.orbital_state
    context = getattr(calculator, '_active_native_context', None)
    if state is None or context is None or not reference_result.converged:
        raise ValueError('Pair D4 SCF requires a converged retained native reference')
    if (tuple(state.atomic_numbers) != tuple(correction.state.atomic_numbers)
            or not np.array_equal(state.coordinates_bohr, correction.state.coordinates_bohr)
            or not np.allclose(state.overlap, correction.state.overlap, atol=1e-12, rtol=0)):
        raise ValueError('D4 correction and active native reference do not match')
    occ = np.array([state.alpha_occupations, state.beta_occupations])
    density = np.array([(state.coefficients * o) @ state.coefficients.T for o in occ])
    _, base = context.scf_state_fock(density.sum(axis=0))
    constant = (reference_result.energy_hartree - base
                - electronic_entropy_energy(*occ, calculator.temperature_kelvin))
    def functional(p):
        total = np.sum(p, axis=0)
        f, e = context.scf_state_fock(total)
        df, de = correction.evaluate(total)
        return np.repeat((np.asarray(f) + df)[None, :, :], 2, axis=0), float(e + constant + de)
    counts = ((state.electron_count + state.multiplicity - 1) // 2,
              (state.electron_count - state.multiplicity + 1) // 2)
    if 'temperature_kelvin' in solver_options:
        raise ValueError('Pair D4 SCF preserves the reference temperature')
    return newton_spin_scf(state.overlap, density, counts, functional,
        temperature_kelvin=calculator.temperature_kelvin, **solver_options)
