from __future__ import annotations

import math
from bisect import bisect_right

from matrix_chem import Phy, get_physical_constants

from .models import CollisionRateResult, GorinCaptureResult, NonadiabaticTSTResult, RRKMPoint


C_CM_S = 2.99792458e10
HC_OVER_KB_CM_K = 1.438776877


def hard_sphere_collision_rate(
    mass_a_amu: float,
    mass_b_amu: float,
    radius_a_angstrom: float,
    radius_b_angstrom: float,
    temperature_K: float,
    *,
    convention: str = "matrix-reference",
) -> CollisionRateResult:
    """Bimolecular hard-sphere collision rate in cm3 molecule-1 s-1.

    The MATRIX reference convention uses an SI velocity with the stored
    square-centimetre cross section and retains an ``exp(1/2)`` multiplier.
    ``convention='standard'`` returns the textbook mean-relative-speed result.
    """
    values = (mass_a_amu, mass_b_amu, radius_a_angstrom, radius_b_angstrom, temperature_K)
    if any(float(value) <= 0.0 for value in values):
        raise ValueError("collision masses, radii and temperature must be positive")
    normalized = convention.strip().lower()
    if normalized not in {"matrix-reference", "standard"}:
        raise ValueError("collision convention must be 'matrix-reference' or 'standard'")
    constants = get_physical_constants()
    reduced_amu = float(mass_a_amu) * float(mass_b_amu) / (mass_a_amu + mass_b_amu)
    reduced_kg = reduced_amu * constants[Phy.TO_KG]
    cross_section_cm2 = math.pi * ((radius_a_angstrom + radius_b_angstrom) * 1.0e-8) ** 2
    mean_speed_m_s = math.sqrt(
        8.0 * constants[Phy.BOLTZMANN] * float(temperature_K) / (math.pi * reduced_kg)
    )
    # The reference expression multiplies a cm2 cross section by an SI m/s
    # velocity and retains exp(1/2). Both factors are explicit in its tag.
    speed = mean_speed_m_s if normalized != "standard" else 100.0 * mean_speed_m_s
    legacy_factor = math.exp(0.5) if normalized != "standard" else 1.0
    return CollisionRateResult(
        temperature_K=float(temperature_K),
        reduced_mass_amu=reduced_amu,
        collision_radius_angstrom=float(radius_a_angstrom + radius_b_angstrom),
        rate_cm3_molecule_s=cross_section_cm2 * speed * legacy_factor,
        convention="standard" if normalized == "standard" else "matrix-reference",
    )


def gorin_capture_rate(
    mass_a_amu: float,
    mass_b_amu: float,
    c6: float,
    temperature_K: float,
) -> GorinCaptureResult:
    """Evaluate the stored ``-C6/r6`` Gorin capture expression.

    ``c6`` uses the internal unit convention of ``rates.f``.  The explicit
    convention tag prevents this compatibility result from being mixed with a
    future SI/atomic-unit capture model without conversion metadata.
    """
    if min(float(mass_a_amu), float(mass_b_amu), float(c6), float(temperature_K)) <= 0.0:
        raise ValueError("Gorin masses, C6 and temperature must be positive")
    reduced = mass_a_amu * mass_b_amu / (mass_a_amu + mass_b_amu)
    boltzmann = get_physical_constants()[Phy.BOLTZMANN]
    rate = (
        2.0 ** (11.0 / 6.0)
        * math.exp(2.0 / 3.0)
        * float(c6) ** (1.0 / 3.0)
        * math.sqrt(math.pi / reduced)
        * (boltzmann * float(temperature_K)) ** (1.0 / 6.0)
    )
    return GorinCaptureResult(float(temperature_K), float(reduced), float(c6), rate)


def nonadiabatic_tst_rate(
    reduced_mass_amu: float,
    spin_orbit_coupling_cm1: float,
    gradient_difference_hartree_per_angstrom: float,
    crossing_energy_cm1: float,
    q_mecp_complex: float,
    q_reactants_product: float,
    temperature_K: float,
) -> NonadiabaticTSTResult:
    """Spin-forbidden bimolecular TST with Landau-Zener transmission."""
    values = (
        reduced_mass_amu, abs(spin_orbit_coupling_cm1),
        abs(gradient_difference_hartree_per_angstrom), q_mecp_complex,
        q_reactants_product, temperature_K,
    )
    if any(float(value) <= 0.0 for value in values) or crossing_energy_cm1 < 0.0:
        raise ValueError("nonadiabatic TST inputs must be positive and crossing energy non-negative")
    constants = get_physical_constants()
    mass_kg = reduced_mass_amu * constants[Phy.TO_KG]
    velocity_m_s = math.sqrt(3.0 * constants[Phy.BOLTZMANN] * temperature_K / mass_kg)
    hso_j = abs(spin_orbit_coupling_cm1) * constants[Phy.PLANCK] * constants[Phy.C_LIGHT]
    gradient_j_m = abs(gradient_difference_hartree_per_angstrom) * constants[Phy.HARTREE] / 1.0e-10
    exponent = (2.0 * math.pi * hso_j / math.sqrt(constants[Phy.PLANCK])) ** 2 / (
        velocity_m_s * gradient_j_m
    )
    probability = -math.expm1(-exponent)
    crossing_j = crossing_energy_cm1 * constants[Phy.PLANCK] * constants[Phy.C_LIGHT]
    tst = (
        constants[Phy.BOLTZMANN]
        * temperature_K
        * q_mecp_complex
        / (constants[Phy.PLANCK] * q_reactants_product)
        * math.exp(-crossing_j / (constants[Phy.BOLTZMANN] * temperature_K))
    )
    # rates.f converts a first-order TST frequency to cm3 molecule-1 s-1 via kBT/p.
    rate = probability * tst * constants[Phy.BOLTZMANN] * 1.0e6 / 101325.0
    return NonadiabaticTSTResult(
        float(temperature_K), float(crossing_energy_cm1), probability, rate
    )


def partition_function_from_binned_dos(
    bins_logg: dict[int, float],
    *,
    emin_cm1: float,
    bin_cm1: float,
    temperature_K: float,
) -> float:
    if temperature_K <= 0.0:
        raise ValueError("partition function requires temperature_K > 0")
    terms = [
        logg
        - HC_OVER_KB_CM_K
        * (emin_cm1 + (index + 0.5) * bin_cm1)
        / temperature_K
        for index, logg in bins_logg.items()
    ]
    return 0.0 if not terms else math.exp(_logsumexp_many(terms))


def wigner_tunneling_factor(imaginary_frequency_cm1: float, temperature_K: float) -> float:
    if temperature_K <= 0.0:
        raise ValueError("Wigner tunneling requires temperature_K > 0")
    theta = HC_OVER_KB_CM_K * abs(float(imaginary_frequency_cm1))
    return 1.0 + (theta / temperature_K) ** 2 / 24.0


def canonical_tst_rate(
    q_reactant: float,
    q_transition_state: float,
    barrier_cm1: float,
    temperature_K: float,
    *,
    path_degeneracy: float = 1.0,
    tunneling_factor: float = 1.0,
) -> float:
    if q_reactant <= 0.0 or q_transition_state < 0.0:
        raise ValueError("TST requires positive reactant and non-negative TS partition functions")
    if temperature_K <= 0.0 or path_degeneracy <= 0.0 or tunneling_factor <= 0.0:
        raise ValueError("TST temperature, degeneracy and tunneling factor must be positive")
    constants = get_physical_constants()
    prefactor = constants[Phy.BOLTZMANN] * temperature_K / constants[Phy.PLANCK]
    boltzmann = math.exp(-HC_OVER_KB_CM_K * float(barrier_cm1) / temperature_K)
    return (
        float(path_degeneracy)
        * float(tunneling_factor)
        * prefactor
        * q_transition_state
        / q_reactant
        * boltzmann
    )


def microcanonical_log_rate_from_bin_counts(
    log_state_count, log_reaction_probability, log_bin_width, *, log_path_degeneracy=0.0
):
    """Shared log k = log[c DeltaE N/g] for classical RRKM and quantum CRPs.

    Scalar and array arithmetic use the same bin-count convention. The caller
    owns shape, domain and overflow policy; log N=-inf denotes a closed grain.
    """
    return (log_path_degeneracy + math.log(C_CM_S) + log_bin_width
            + log_reaction_probability - log_state_count)


def rrkm_microcanonical_rates(
    reactant_bins_logg: dict[int, float],
    ts_bins_logg: dict[int, float],
    *,
    reactant_emin_cm1: float,
    reactant_bin_cm1: float,
    ts_emin_cm1: float,
    ts_bin_cm1: float,
    barrier_cm1: float,
    path_degeneracy: float = 1.0,
) -> tuple[RRKMPoint, ...]:
    if reactant_bin_cm1 <= 0.0 or ts_bin_cm1 <= 0.0:
        raise ValueError("RRKM DOS bin widths must be positive")
    if barrier_cm1 < 0.0:
        raise ValueError("RRKM barrier must be non-negative")
    if path_degeneracy <= 0.0:
        raise ValueError("RRKM path degeneracy must be positive")
    cumulative_ts = _cumulative_log_states(ts_bins_logg)
    cumulative_indices = tuple(sorted(cumulative_ts))
    points = []
    for index in sorted(reactant_bins_logg):
        energy = reactant_emin_cm1 + (index + 0.5) * reactant_bin_cm1
        available = energy - float(barrier_cm1)
        log_n = _step_log_number(
            cumulative_ts,
            available,
            emin_cm1=ts_emin_cm1,
            bin_cm1=ts_bin_cm1,
            indices=cumulative_indices,
        )
        log_g = reactant_bins_logg[index]
        log_rho = log_g - math.log(reactant_bin_cm1)
        if log_n is None:
            rate = 0.0
        else:
            log_rate = microcanonical_log_rate_from_bin_counts(
                log_g, log_n, math.log(reactant_bin_cm1),
                log_path_degeneracy=math.log(float(path_degeneracy)),
            )
            rate = math.exp(log_rate) if log_rate < 709.0 else math.inf
        points.append(
            RRKMPoint(
                energy_cm1=energy,
                available_ts_energy_cm1=available,
                log_rho_reactant_per_cm1=log_rho,
                log_number_ts=log_n,
                rate_s1=rate,
            )
        )
    return tuple(points)


def canonical_rate_from_rrkm(
    points: tuple[RRKMPoint, ...],
    reactant_bins_logg: dict[int, float],
    *,
    reactant_emin_cm1: float,
    reactant_bin_cm1: float,
    temperature_K: float,
) -> float:
    """Boltzmann-average k(E), useful for TST/RRKM consistency and future ME solvers."""
    if len(points) != len(reactant_bins_logg):
        raise ValueError("RRKM points must correspond to every reactant DOS bin")
    if temperature_K <= 0.0:
        raise ValueError("canonical RRKM averaging requires temperature_K > 0")
    log_weights = []
    log_rate_weights = []
    for point, index in zip(points, sorted(reactant_bins_logg)):
        energy = reactant_emin_cm1 + (index + 0.5) * reactant_bin_cm1
        log_weight = (
            reactant_bins_logg[index]
            - HC_OVER_KB_CM_K * energy / temperature_K
        )
        log_weights.append(log_weight)
        if point.rate_s1 > 0.0:
            log_rate_weights.append(log_weight + math.log(point.rate_s1))
    if not log_rate_weights:
        return 0.0
    return math.exp(_logsumexp_many(log_rate_weights) - _logsumexp_many(log_weights))


def _cumulative_log_states(bins_logg: dict[int, float]) -> dict[int, float]:
    out: dict[int, float] = {}
    accumulator = None
    for index in sorted(bins_logg):
        accumulator = _logaddexp(accumulator, bins_logg[index])
        out[index] = accumulator
    return out


def _step_log_number(
    cumulative: dict[int, float],
    energy_cm1: float,
    *,
    emin_cm1: float,
    bin_cm1: float,
    indices: tuple[int, ...],
) -> float | None:
    if not indices:
        return None
    index = math.floor((energy_cm1 - emin_cm1) / bin_cm1 - 0.5)
    position = bisect_right(indices, index) - 1
    return None if position < 0 else cumulative[indices[position]]


def _logaddexp(a: float | None, b: float) -> float:
    if a is None:
        return b
    maximum = max(a, b)
    return maximum + math.log(math.exp(a - maximum) + math.exp(b - maximum))


def _logsumexp_many(values: list[float]) -> float:
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))
