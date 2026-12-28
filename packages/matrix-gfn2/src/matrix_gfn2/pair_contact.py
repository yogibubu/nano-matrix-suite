"""Selected unlike-pair H0/repulsion changes and elemental charge alignment.

Channel and radial modifications reuse the native H0 terms. An optional
neutral-referenced linear charge potential supplies an absolute elemental
energy alignment. The native SCC/D4 functional is relaxed for every model.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairHamiltonianScale:
    first_number: int
    second_number: int
    factor: float = 1.0
    angular_channels: tuple[tuple[str, str], ...] | None = None

    coordination_slope: float = 0.0
    coordination_reference: float | None = None
    coordination_width: float | None = None

    def __post_init__(self):
        if (type(self.first_number) is not int or type(self.second_number) is not int
                or min(self.first_number, self.second_number) < 1
                or self.first_number == self.second_number
                or not np.isfinite(self.coordination_slope)
                or not np.isfinite(self.factor) or self.factor <= 0):
            raise ValueError('Require distinct elements and a positive finite pair coupling')
        if (self.coordination_reference is not None
                and (not np.isfinite(self.coordination_reference)
                     or self.coordination_reference <= 0)):
            raise ValueError('Require a positive finite coordination reference')
        if (self.coordination_width is not None
                and (self.coordination_reference is None
                     or not np.isfinite(self.coordination_width)
                     or self.coordination_width <= 0)):
            raise ValueError('Require a positive coordination width and reference')
        if self.angular_channels is not None:
            channels = tuple(tuple(pair) for pair in self.angular_channels)
            if (not channels or len(set(channels)) != len(channels)
                    or any(len(pair) != 2 or any(label not in ('s', 'p', 'd')
                        for label in pair) for pair in channels)):
                raise ValueError('Require distinct valid first/second-element angular channels')
            object.__setattr__(self, 'angular_channels', channels)

    def effective_coordination(self, coordination):
        """Smoothly taper extrapolation beyond a qualified coordination range.

        With no reference, retain the original linear descriptor exactly.
        Otherwise C_eff = C exp[-max((C-C_ref)/width, 0)^4].  Width
        defaults to C_ref.  The descriptor
        equals C up to C_ref, is bounded, and has continuous derivatives
        through third order at C_ref.  It tends to zero at high C, recovering
        the fitted coordination-independent pair multiplier.  C_ref is a
        calibration-domain descriptor, not a change to elemental parameters.
        """
        value = np.asarray(coordination, dtype=float)
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError('Require nonnegative finite coordination')
        if self.coordination_reference is None:
            return value
        with np.errstate(over='ignore', under='ignore'):
            width = (self.coordination_reference if self.coordination_width is None
                     else self.coordination_width)
            excess = np.maximum((value - self.coordination_reference) / width, 0.)
            return value * np.exp(-excess**4)

    def correction(self, core_hamiltonian, atomic_numbers, orbital_atoms, orbital_shells=None, *, coordination=None):
        h = np.asarray(core_hamiltonian, dtype=float)
        atom = np.asarray(orbital_atoms, dtype=int)
        numbers = np.asarray(atomic_numbers, dtype=int)
        if (h.shape != (len(atom), len(atom)) or not np.isfinite(h).all()
                or not np.allclose(h, h.T, atol=1e-12, rtol=0)
                or np.any(atom < 0) or np.any(atom >= len(numbers))):
            raise ValueError('Invalid pair Hamiltonian dimensions or atom metadata')
        z = numbers[atom]
        a, b = self.first_number, self.second_number
        mask = ((z[:, None] == a) & (z[None, :] == b)) | ((z[:, None] == b) & (z[None, :] == a))
        if self.angular_channels is not None:
            if orbital_shells is None or len(orbital_shells) != len(atom):
                raise ValueError('Angular-channel selection requires all AO shell labels')
            labels = np.array([str(shell)[-1].lower() for shell in orbital_shells])
            selected = np.zeros_like(mask)
            for left, right in self.angular_channels:
                forward = ((z[:, None] == a) & (z[None, :] == b)
                    & (labels[:, None] == left) & (labels[None, :] == right))
                selected |= forward | forward.T
            mask &= selected
        scale = self.factor - 1.
        if self.coordination_slope and np.any(mask):
            cn = np.asarray(coordination, dtype=float)
            if cn.shape != numbers.shape or not np.isfinite(cn).all() or np.any(cn < 0):
                raise ValueError('Require a nonnegative coordination per atom')
            shift = np.where(z == a, self.effective_coordination(cn)[atom]
                             * self.coordination_slope, 0.)
            scale = scale + shift[:, None] + shift[None, :]
            if np.any(scale[mask] <= -1.):
                raise ValueError('Nonpositive coordination-dependent coupling')
        return np.where(mask, scale*h, 0.)


@dataclass(frozen=True)
class PairHamiltonianPolynomial:
    """Replace an existing radial H0 polynomial on one unlike pair only.

    The first element's selected angular shell uses ``1+k sqrt(R/Rcov)``
    with the replacement k. All other factors and H0 blocks are unchanged.
    """
    first_number: int
    second_number: int
    first_angular: str
    polynomial: float

    def __post_init__(self):
        PairHamiltonianScale(self.first_number, self.second_number)
        if self.first_angular not in ('s', 'p', 'd') or not np.isfinite(self.polynomial):
            raise ValueError('Require a valid angular shell and finite radial polynomial')

    def correction(self, calculator, state, core_hamiltonian):
        from .hamiltonian import _orbital_value
        h = np.asarray(core_hamiltonian, dtype=float)
        PairHamiltonianScale(self.first_number, self.second_number).correction(
            h, state.atomic_numbers, state.ao_atom)
        atom = np.asarray(state.ao_atom, dtype=int)
        numbers = np.asarray(state.atomic_numbers)
        labels = np.asarray([str(s)[-1].lower() for s in state.ao_shell])
        z = numbers[atom]
        mask = ((z[:, None] == self.first_number) & (z[None, :] == self.second_number)
                & (labels[:, None] == self.first_angular))
        rows, cols = np.nonzero(mask)
        result = np.zeros_like(h)
        for i, j in zip(rows, cols):
            ai, aj = atom[i], atom[j]
            radius = .5*(calculator._atom_parameters[numbers[ai]].d4_covalent_radius_bohr
                          + calculator._atom_parameters[numbers[aj]].d4_covalent_radius_bohr)
            distance = np.linalg.norm(state.coordinates_bohr[ai]-state.coordinates_bohr[aj])
            if radius <= 0 or distance <= 0:
                raise ValueError('Invalid pair Hamiltonian radial geometry')
            root = np.sqrt(distance/radius)
            old = _orbital_value(numbers, ai, state.ao_shell[i], calculator._orbital_parameters).polynomial
            denominator = 1.+old*root
            if abs(denominator) < 1e-12:
                raise ValueError('Singular original radial Hamiltonian prefactor')
            value = h[i, j]*(self.polynomial-old)*root/denominator
            result[i, j] = result[j, i] = value
        return result


@dataclass(frozen=True)
class ElementChargePotential:
    """Linear atomic-charge potential with a neutral-valence energy reference.

    The electronic term is V Tr(P M S), symmetrized in the AO metric. The
    neutral reference subtracts V times the selected elemental valence count.
    On a neutral single-element cluster it is a pure energy gauge: orbitals,
    excitation gaps, response kernels and structural energies are unchanged.
    """
    atomic_number: int
    shift_ev: float

    def __post_init__(self):
        if (type(self.atomic_number) is not int or not 1<=self.atomic_number<=118
                or not np.isfinite(self.shift_ev)):
            raise ValueError('Require an element and a finite charge-potential shift')

    def correction(self, calculator, state, core_hamiltonian):
        from .parameters import EV_PER_HARTREE
        selected = (np.asarray(state.atomic_numbers)[np.asarray(state.ao_atom)]
                    == self.atomic_number).astype(float)
        return (self.shift_ev/EV_PER_HARTREE*.5
                *(selected[:, None]+selected[None, :])*state.overlap)

    def neutral_reference_energy(self, calculator):
        from .parameters import EV_PER_HARTREE
        selected = np.asarray(calculator.atomic_numbers) == self.atomic_number
        return -self.shift_ev/EV_PER_HARTREE*float(np.sum(np.asarray(calculator._valence)[selected]))


@dataclass(frozen=True)
class CommonElementChargePotential:
    """One common neutral-referenced potential on a chosen set of elements.

    This is an additive population potential, not an edit of native shell
    energies or hopping parameters. For a neutral system entirely covered by
    the selected elements, its energy vanishes and its Fock is V*S. In a
    mixed system it changes relative fragment alignment self-consistently.
    """
    shift_ev: float
    atomic_numbers: tuple = (1, 6, 7)

    def __post_init__(self):
        numbers = tuple(self.atomic_numbers)
        if (not numbers or len(set(numbers)) != len(numbers)
                or any(type(z) is not int or not 1<=z<=118 for z in numbers)
                or not np.isfinite(self.shift_ev)):
            raise ValueError('Require distinct elements and a finite common potential')
        object.__setattr__(self, 'atomic_numbers', numbers)

    def correction(self, calculator, state, core_hamiltonian):
        return sum((ElementChargePotential(z, self.shift_ev).correction(
            calculator, state, core_hamiltonian) for z in self.atomic_numbers),
            np.zeros_like(core_hamiltonian, dtype=float))

    def neutral_reference_energy(self, calculator):
        return sum(ElementChargePotential(z, self.shift_ev).neutral_reference_energy(
            calculator) for z in self.atomic_numbers)


@dataclass(frozen=True)
class ElementChargeHardness:
    """Finite-fragment monopole charging term, K (N_M-N_M^0)^2 / 2.

    K is in eV per squared electron. The operator uses the same symmetric
    Mulliken population as ElementChargePotential. At fixed electron count
    in a pure-element cluster this term changes charging energies only:
    neutral orbitals, forces and charge-conserving optical response stay fixed.
    A finite-cluster fit must not be interpreted as a size-independent atomic
    hardness. In a complex it enters both the energy and its SCF derivative.
    """
    atomic_number: int
    hardness_ev: float

    def __post_init__(self):
        if (type(self.atomic_number) is not int or not 1<=self.atomic_number<=118
                or not np.isfinite(self.hardness_ev) or self.hardness_ev < 0.):
            raise ValueError('Require an element and nonnegative finite charging hardness')

    def evaluate(self, calculator, state, density):
        from .parameters import EV_PER_HARTREE
        selected = (np.asarray(state.atomic_numbers)[np.asarray(state.ao_atom)]
                    == self.atomic_number).astype(float)
        operator = .5*(selected[:, None]+selected[None, :])*state.overlap
        neutral = np.sum(np.asarray(calculator._valence)[
            np.asarray(state.atomic_numbers) == self.atomic_number])
        excess = float(np.sum(np.asarray(density)*operator)-neutral)
        factor = self.hardness_ev/EV_PER_HARTREE
        return factor*excess*operator, .5*factor*excess**2


def combined_scale_correction(scales, core, numbers, atoms, shells=None, *, coordination=None):
    """Sum disjoint H0 changes, checking shell order even for zero matrix elements."""
    if not scales:
        raise ValueError('Provide at least one pair scale')
    seen = set()
    delta = np.zeros_like(core, dtype=float)
    for rule in scales:
        if not isinstance(rule, PairHamiltonianScale):
            raise TypeError('Expected independent pair scales')
        a, b = rule.first_number, rule.second_number
        channels = rule.angular_channels or [(i, j) for i in 'spd' for j in 'spd']
        keys = {(a, b, i, j) if a < b else (b, a, j, i) for i, j in channels}
        if seen.intersection(keys):
            raise ValueError('Overlapping pair Hamiltonian channels')
        seen.update(keys)
        delta += rule.correction(core, numbers, atoms, shells, coordination=coordination)
    return delta


def combined_pair_correction(rules, calculator, state, core, *, coordination=None):
    """Compose existing channel multipliers and radial polynomials.

    Apply disjoint channel multipliers first, then replace the existing radial
    polynomial on the resulting block.  This preserves their multiplicative
    meaning in H0. Repeated radial replacements of the same block are rejected.
    """
    scales = tuple(rule for rule in rules if isinstance(rule, PairHamiltonianScale))
    polynomials = tuple(rule for rule in rules if isinstance(rule, PairHamiltonianPolynomial))
    potentials = tuple(rule for rule in rules if isinstance(rule, (ElementChargePotential, CommonElementChargePotential)))
    hardnesses = tuple(rule for rule in rules if isinstance(rule, ElementChargeHardness))
    if len({rule.atomic_number for rule in hardnesses}) != len(hardnesses):
        raise ValueError('Repeated elemental charging hardness')
    if not rules or len(scales)+len(polynomials)+len(potentials)+len(hardnesses) != len(rules):
        raise TypeError('Expected channel scales, radial polynomials or elemental charge potentials')
    selected_elements = [z for rule in potentials for z in
                         ((rule.atomic_number,) if isinstance(rule, ElementChargePotential) else rule.atomic_numbers)]
    if len(set(selected_elements)) != len(selected_elements):
        raise ValueError('Overlapping elemental charge potentials')
    keys = [(rule.first_number, rule.second_number, rule.first_angular) for rule in polynomials]
    if len(set(keys)) != len(keys):
        raise ValueError('Repeated radial pair replacement')
    scaled = np.asarray(core, dtype=float).copy()
    if scales:
        scaled += combined_scale_correction(scales, core, state.atomic_numbers,
            state.ao_atom, getattr(state, 'ao_shell', None), coordination=coordination)
    radial = sum((rule.correction(calculator, state, scaled) for rule in polynomials),
                 np.zeros_like(scaled))
    potential = sum((rule.correction(calculator, state, core) for rule in potentials),
                    np.zeros_like(scaled))
    return scaled-core+radial+potential


def native_pair_contact_scf(calculator, reference_result, core_hamiltonian,
                            pair_scaling, *, repulsion_override=None,
                            pair_d4_correction=None, initial_spin_density=None,
                            geometry_energy_hartree=None, orbital_guess_cycles=0, **solver_options):
    """Relax native charges with selected H0 and existing nuclear pair terms.

    Construct ``core_hamiltonian`` before requalifying the retained reference;
    no model rebuild occurs here. Geometry-only nuclear corrections enter the
    energy offset and never the electronic Fock. Temperature and spin counts
    remain those of the native reference.  An explicit geometry-only energy
    (native nuclear repulsion, neutral ATM and structural terms) permits a
    retained nonstationary density to seed the modified functional.  The
    final contact SCF retains all original convergence tests.
    """
    from .scf_recovery import newton_spin_scf
    from .scc import electronic_entropy_energy
    from .pair_repulsion_mixing import PairRepulsionOverride
    from .pair_d4 import PairD4Correction
    state = reference_result.orbital_state
    context = getattr(calculator, '_active_native_context', None)
    if (state is None or context is None
            or (not reference_result.converged and geometry_energy_hartree is None)):
        raise ValueError('Pair contact SCF requires a converged reference or explicit geometry energy')
    if geometry_energy_hartree is not None and not np.isfinite(geometry_energy_hartree):
        raise ValueError('Require a finite geometry energy')
    if isinstance(pair_scaling, (PairHamiltonianScale, ElementChargePotential, CommonElementChargePotential, ElementChargeHardness, tuple)):
        scales = pair_scaling if isinstance(pair_scaling, tuple) else (pair_scaling,)
        cn = None
        if any(isinstance(rule, PairHamiltonianScale) and rule.coordination_slope
               for rule in scales):
            from .hamiltonian import coordination_numbers
            numbers = np.asarray(state.atomic_numbers)
            cn = np.zeros(len(numbers))
            # Only same-element neighbours contribute to the first centre's CN.
            for element in {rule.first_number for rule in scales
                            if isinstance(rule, PairHamiltonianScale) and rule.coordination_slope}:
                selected = numbers == element
                if selected.sum() > 1:
                    cn[selected] = coordination_numbers(
                        numbers[selected], np.asarray(state.coordinates_bohr)[selected],
                        calculator._atom_parameters)
        dh = combined_pair_correction(scales, calculator, state, core_hamiltonian,
                                      coordination=cn)
    elif isinstance(pair_scaling, PairHamiltonianPolynomial):
        dh = pair_scaling.correction(calculator, state, core_hamiltonian)
    else:
        raise TypeError('Expected a pair Hamiltonian scale or radial polynomial')
    if pair_d4_correction is not None:
        if not isinstance(pair_d4_correction, PairD4Correction):
            raise TypeError('Expected a charge-self-consistent pair D4 correction')
        other = pair_d4_correction.state
        if (not np.array_equal(state.atomic_numbers, other.atomic_numbers)
                or not np.array_equal(state.coordinates_bohr, other.coordinates_bohr)
                or not np.allclose(state.overlap, other.overlap, atol=1e-12, rtol=0)):
            raise ValueError('Pair D4 and contact reference geometries do not match')
    repulsion = 0.
    if repulsion_override is not None:
        rules = (repulsion_override if isinstance(repulsion_override, tuple)
                 else (repulsion_override,))
        seen = set()
        for rule in rules:
            if not isinstance(rule, PairRepulsionOverride):
                raise TypeError('Expected an existing pair-repulsion override')
            key = tuple(sorted((rule.first_number, rule.second_number)))
            if key in seen:
                raise ValueError('Repeated nuclear repulsion pair')
            seen.add(key)
            repulsion += rule.correction(
                state.atomic_numbers, state.coordinates_bohr,
                calculator._repulsion_alpha, calculator._effective_nuclear_charges,
                radii_bohr=getattr(calculator,'_coordination_radii',None))[0]
    occ = np.array([state.alpha_occupations, state.beta_occupations])
    density = np.array([(state.coefficients*o)@state.coefficients.T for o in occ])
    if geometry_energy_hartree is None:
        _, base = context.scf_state_fock(density.sum(axis=0))
        constant = (reference_result.energy_hartree-base
                    - electronic_entropy_energy(*occ, calculator.temperature_kelvin))
    else:
        constant = float(geometry_energy_hartree)
    potential_rules = pair_scaling if isinstance(pair_scaling, tuple) else (pair_scaling,)
    constant += sum(rule.neutral_reference_energy(calculator) for rule in potential_rules
                    if isinstance(rule, (ElementChargePotential, CommonElementChargePotential)))
    def functional(p):
        total = np.sum(p, axis=0)
        f, e = context.scf_state_fock(total)
        for rule in potential_rules:
            if isinstance(rule, ElementChargeHardness):
                df, de = rule.evaluate(calculator, state, total)
                f = np.asarray(f)+df
                e += de
        if pair_d4_correction is not None:
            df, de = pair_d4_correction.evaluate(total)
            f = np.asarray(f)+df
            e += de
        return np.repeat((np.asarray(f)+dh)[None, :, :], 2, axis=0), float(
            e+constant+np.sum(total*dh)+repulsion)
    counts = ((state.electron_count+state.multiplicity-1)//2,
              (state.electron_count-state.multiplicity+1)//2)
    if 'temperature_kelvin' in solver_options:
        raise ValueError('Pair contact SCF preserves the reference temperature')
    initial = density if initial_spin_density is None else np.asarray(initial_spin_density)
    if orbital_guess_cycles:
        from scipy.linalg import eigh
        from .scc import spin_fermi_occupations
        from .scf_recovery import augmented_hessian_spin_density_guess
        # A qualified restart already has thermal occupations. Avoid replacing
        # it with an integer-occupation guess before the final native checks.
        fock = functional(initial)[0]
        mapped = []
        for channel in range(2):
            energies, coeff = eigh(fock[channel], state.overlap, check_finite=False)
            occ, _ = spin_fermi_occupations(energies, 2*int(counts[channel]),
                multiplicity=1, temperature_kelvin=calculator.temperature_kelvin)
            mapped.append((coeff*occ)@coeff.T)
        if np.max(np.abs(np.asarray(mapped)-initial)) >= solver_options.get('density_tolerance', 1e-7):
            # Integer-occupation orbital optimization is a guess only. The
            # final native solver still applies all finite-temperature tests.
            guess = augmented_hessian_spin_density_guess(state.overlap, initial,
                counts, functional, maximum_cycles=int(orbital_guess_cycles),
                maximum_step=.03, gradient_tolerance=1e-6)
            initial = guess.density
    return newton_spin_scf(state.overlap, initial, counts, functional,
        temperature_kelvin=calculator.temperature_kelvin, **solver_options)
