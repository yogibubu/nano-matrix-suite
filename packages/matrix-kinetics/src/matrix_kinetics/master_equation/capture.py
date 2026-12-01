"""Capture fluxes on qualified analytic surfaces, using explicit SI units.

The radial canonical surface is a restricted spherical dividing surface,
with supplied normalized angular quadrature. It is not a general multifaceted
VRC-TST optimization. Resolved angular adiabatic eigenchannels can instead be
passed to variational_channel_crp, retaining J before the ME calculation.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.constants import Boltzmann, atomic_mass, c as light_speed, h as planck, k as boltzmann
from scipy.optimize import minimize_scalar
from scipy.special import gamma, logsumexp, roots_genlaguerre


@dataclass(frozen=True)
class CaptureRate:
    rate_cm3_molecule_s: float
    radius_angstrom: float | None
    model: str
    source: str


def _parameters(temperature_K, reduced_mass_amu, bounds_angstrom):
    if (
        not np.isfinite(temperature_K)
        or temperature_K <= 0
        or not np.isfinite(reduced_mass_amu)
        or reduced_mass_amu <= 0
        or len(bounds_angstrom) != 2
        or not 0 < bounds_angstrom[0] < bounds_angstrom[1]
        or not np.all(np.isfinite(bounds_angstrom))
    ):
        raise ValueError("positive T, reduced mass and increasing finite radial bounds required")


def _analytic_minimum(objective, bounds):
    """Search all resolved radial basins on a fixed analytic-only logarithmic mesh."""
    grid = np.linspace(*bounds, 65)
    values = np.array([objective(x) for x in grid])
    if not np.all(np.isfinite(values)):
        raise ValueError("nonfinite analytic capture surface")
    candidates = []
    for i in range(1, len(grid) - 1):
        if values[i] <= values[i - 1] and values[i] <= values[i + 1]:
            fit = minimize_scalar(
                objective,
                bounds=(grid[i - 1], grid[i + 1]),
                method="bounded",
                options={"xatol": 1e-11},
            )
            if fit.success:
                candidates.append(fit)
    if not candidates:
        raise ValueError("capture dividing surface is outside the analytic radial domain")
    fit = min(candidates, key=lambda v: v.fun)
    if min(values[0], values[-1]) < fit.fun:
        raise ValueError("capture dividing surface is not bracketed by the analytic radial domain")
    return fit


def radial_variational_capture(
    temperature_K, reduced_mass_amu, potential_joule, angular_weights, bounds_angstrom, *, source
):
    """Minimize 4 pi R^2 sqrt(kT/(2 pi mu)) <exp(-V/kT)> over R.

    ``potential_joule(R_angstrom)`` evaluates only an already fitted analytic
    function and returns one energy per angular quadrature node. The function
    must tend to separated-fragment zero and include the relevant anisotropy.
    Angular weights are normalized here; rovibronic populations must be
    supplied through the angular/fragment-state measure, counted once.
    """
    _parameters(temperature_K, reduced_mass_amu, bounds_angstrom)
    weights = np.asarray(angular_weights, float)
    if (
        weights.ndim != 1
        or not weights.size
        or np.any(weights <= 0)
        or not np.all(np.isfinite(weights))
        or not source
    ):
        raise ValueError("positive angular weights and surface provenance required")
    log_weights = np.log(weights) - logsumexp(np.log(weights))

    def objective(log_radius):
        radius = math.exp(log_radius)
        potential = np.asarray(potential_joule(radius), float)
        if potential.shape != weights.shape or not np.all(np.isfinite(potential)):
            raise ValueError("analytic potential must return one finite energy per angular node")
        return 2 * log_radius + logsumexp(log_weights - potential / (Boltzmann * temperature_K))

    bounds = np.log(bounds_angstrom)
    fit = _analytic_minimum(objective, bounds)
    if not fit.success or min(fit.x - bounds[0], bounds[1] - fit.x) < 1e-5:
        raise ValueError(
            "capture dividing surface is not bracketed by the approved analytic domain"
        )
    prefactor = (
        4
        * math.pi
        * math.sqrt(Boltzmann * temperature_K / (2 * math.pi * reduced_mass_amu * atomic_mass))
    )
    rate = math.exp(fit.fun) * 1e-20 * prefactor * 1e6
    return CaptureRate(rate, math.exp(fit.x), "canonical radial variational capture", source)


def isotropic_capture(
    temperature_K, reduced_mass_amu, potential_joule, bounds_angstrom, *, source, energy_nodes=48
):
    """Classical isotropic capture with energy-dependent centrifugal barriers.

    sigma(E) = pi min_R R^2 [1-V(R)/E]. Energy integration uses a generalized
    Gauss-Laguerre quadrature; radial values come exclusively from the analytic
    evaluator. A minimum outside the supplied domain fails explicitly.
    """
    _parameters(temperature_K, reduced_mass_amu, bounds_angstrom)
    if not isinstance(energy_nodes, int) or energy_nodes < 8 or not source:
        raise ValueError("at least eight energy nodes and explicit surface provenance required")
    energies, weights = roots_genlaguerre(energy_nodes, 1)
    bounds = np.log(bounds_angstrom)
    cross_sections = []
    for value in energies:
        energy = value * Boltzmann * temperature_K

        def objective(log_radius):
            radius = math.exp(log_radius)
            potential = float(potential_joule(radius))
            if not np.isfinite(potential):
                raise ValueError("finite analytic potential required")
            return radius**2 * (1 - potential / energy)

        fit = _analytic_minimum(objective, bounds)
        if not fit.success or min(fit.x - bounds[0], bounds[1] - fit.x) < 1e-5:
            raise ValueError("centrifugal capture surface is outside the analytic radial domain")
        cross_sections.append(math.pi * max(0.0, fit.fun) * 1e-20)
    rate = math.sqrt(
        8 * Boltzmann * temperature_K / (math.pi * reduced_mass_amu * atomic_mass)
    ) * np.dot(weights, cross_sections)
    return CaptureRate(
        float(rate * 1e6), None, "energy-resolved isotropic classical capture", source
    )




def fit_inverse_power_tail(radius_angstrom, potential_cm, *, powers=(4, 6), include_offset=True):
    """Fit an asymptotic radial tail ``offset - sum(Cn/R**n)``.

    The offset is returned separately so an inconsistent fragment asymptote is
    never absorbed into a physical long-range coefficient.  Coefficients are
    in cm^-1 Angstrom^n for the supplied cm^-1 potential.
    """
    radius = np.asarray(radius_angstrom, float)
    potential = np.asarray(potential_cm, float)
    powers = tuple(int(n) for n in powers)
    if (radius.ndim != 1 or potential.shape != radius.shape or radius.size < len(powers) + int(include_offset)
            or np.any(~np.isfinite(radius)) or np.any(~np.isfinite(potential))
            or np.any(radius <= 0) or np.any(np.diff(radius) <= 0)
            or any(n <= 2 for n in powers)):
        raise ValueError("ordered finite radial data and powers greater than two required")
    columns = ([np.ones(radius.size)] if include_offset else []) + [-radius**(-n) for n in powers]
    design = np.column_stack(columns)
    coefficients, *_ = np.linalg.lstsq(design, potential, rcond=None)
    fit = design @ coefficients
    return {"offset_cm": float(coefficients[0]) if include_offset else 0.0,
            "coefficients_cm_angstrom_n": [float(x) for x in (coefficients[1:] if include_offset else coefficients)],
            "powers": list(powers), "rmsd_cm": float(np.sqrt(np.mean((fit-potential)**2))),
            "max_abs_error_cm": float(np.max(np.abs(fit-potential)))}


def evaluate_inverse_power_tail(radius_angstrom, fit):
    """Evaluate a tail returned by :func:`fit_inverse_power_tail`."""
    radius = np.asarray(radius_angstrom, float)
    if np.any(radius <= 0) or not np.all(np.isfinite(radius)):
        raise ValueError("positive finite radii required")
    value = np.full(radius.shape, float(fit.get("offset_cm", 0.0)))
    for coefficient, power in zip(fit["coefficients_cm_angstrom_n"], fit["powers"], strict=True):
        value -= float(coefficient) * radius**(-int(power))
    return value

def microvariational_channel_capture(
    temperature_K,
    reduced_mass_amu,
    energy_cm,
    radius_angstrom,
    thresholds_cm,
    channel_weights,
    *,
    source,
    state_energies_cm=None,
    state_weights=None,
    state_partition_ratio=1.0,
):
    """Evaluate a micro-variational TS0 capture surface from resolved channels.

    ``thresholds_cm[r, channel]`` contains the threshold of each angular,
    rovibrational, or partial-wave channel at a radial dividing surface.  The
    channel weights are included exactly once.  At every energy the routine
    minimizes the open-channel count over the supplied radial surfaces and
    integrates the resulting cumulative reaction probability canonically.
    The returned radius is ``None`` because the variational surface can move
    with energy.
    """
    _parameters(temperature_K, reduced_mass_amu, (1.0, 2.0))
    energy = np.asarray(energy_cm, float)
    radius = np.asarray(radius_angstrom, float)
    thresholds = np.asarray(thresholds_cm, float)
    weights = np.asarray(channel_weights, float)
    if (energy.ndim != 1 or radius.ndim != 1 or thresholds.ndim != 2
            or thresholds.shape[0] != radius.size or thresholds.shape[1] != weights.size
            or energy.size < 2 or radius.size < 2 or np.any(np.diff(energy) <= 0)
            or np.any(np.diff(radius) <= 0) or not np.all(np.isfinite(energy))
            or not np.all(np.isfinite(radius)) or not np.all(np.isfinite(thresholds))
            or np.any(weights < 0) or not np.any(weights > 0)
            or not np.all(np.isfinite(weights)) or np.any(energy < 0)):
        raise ValueError("finite ordered energy/radius grids and nonnegative channel weights required")
    if not np.isfinite(state_partition_ratio) or state_partition_ratio <= 0:
        raise ValueError("state_partition_ratio must be positive and finite")
    if state_energies_cm is None:
        state_energy = np.zeros(1)
        state_weight = np.ones(1)
    else:
        state_energy = np.asarray(state_energies_cm, float)
        state_weight = np.ones(state_energy.size) if state_weights is None else np.asarray(state_weights, float)
        if (state_energy.ndim != 1 or state_weight.shape != state_energy.shape
                or not state_energy.size or not np.all(np.isfinite(state_energy))
                or np.any(state_energy < 0) or not np.all(np.isfinite(state_weight))
                or np.any(state_weight < 0) or not np.any(state_weight > 0)):
            raise ValueError("finite nonnegative internal-state energies and weights required")
    base_weight = weights / np.sum(weights)
    expanded_thresholds = (thresholds[:, :, None] + state_energy[None, None, :]).reshape(thresholds.shape[0], -1)
    expanded_weights = np.concatenate([base_weight[i] * state_weight for i in range(weights.size)])
    expanded_weights /= np.sum(expanded_weights)
    counts = np.stack([
        np.sum((energy[:, None] >= values[None, :]) * expanded_weights, axis=1)
        for values in expanded_thresholds
    ])
    selected = np.argmin(counts, axis=0)
    crp = counts[selected, np.arange(energy.size)]
    beta = 1.4387768775039338 / float(temperature_K)
    mu = float(reduced_mass_amu) * atomic_mass
    log_v = 1.5 * np.log(planck * planck / (2 * np.pi * mu * boltzmann * temperature_K)) + np.log(1e6)
    rate = state_partition_ratio * light_speed * 100 * np.exp(log_v) * np.trapezoid(crp * np.exp(-beta * energy), energy)
    return CaptureRate(float(rate), None, "micro-variational TS0 channel capture", source)

def inverse_power_capture(temperature_K, reduced_mass_amu, coefficient_joule_angstrom_n, power):
    """Exact classical -C_n/R^n capture; a dimensional independent baseline."""
    _parameters(temperature_K, reduced_mass_amu, (1.0, 2.0))
    if (
        not np.isfinite(power)
        or power <= 2
        or not np.isfinite(coefficient_joule_angstrom_n)
        or coefficient_joule_angstrom_n <= 0
    ):
        raise ValueError("positive attractive coefficient and power greater than two required")
    area_factor = (
        math.pi
        * power
        / (power - 2)
        * ((power - 2) * coefficient_joule_angstrom_n / 2) ** (2 / power)
        * 1e-20
    )
    rate = (
        math.sqrt(8 / (math.pi * reduced_mass_amu * atomic_mass))
        * area_factor
        * gamma(2 - 2 / power)
        * (Boltzmann * temperature_K) ** (0.5 - 2 / power)
    )
    return float(rate * 1e6)


def variational_channel_crp(energy_cm, thresholds_cm, channel_weights, *, radius_angstrom):
    """Minimize open angular-adiabatic channel count on supplied surfaces.

    thresholds[surface, channel] must contain the same conserved J and fragment
    state convention at each radius, with centrifugal and angular eigenvalues
    included. Call independently per J. Degeneracy/symmetry factors belong in
    channel_weights exactly once. This routine does not infer missing spectra.
    """
    energy = np.asarray(energy_cm, float)
    threshold = np.asarray(thresholds_cm, float)
    weight = np.asarray(channel_weights, float)
    radius = np.asarray(radius_angstrom, float)
    if (
        energy.ndim != 1
        or threshold.ndim != 2
        or threshold.shape[1:] != weight.shape
        or threshold.shape[0] != radius.size
        or radius.size < 3
        or not all(np.all(np.isfinite(v)) for v in (energy, threshold, weight, radius))
        or np.any(weight < 0)
        or np.any(np.diff(radius) <= 0)
        or np.any(radius <= 0)
    ):
        raise ValueError(
            "finite surface/channel thresholds, nonnegative weights and ordered radii required"
        )
    counts = np.stack(
        [np.sum((energy[:, None] >= values) * weight, axis=1) for values in threshold]
    )
    minimum, selected = minimize_supplied_microcanonical_flux(radius, counts)
    return minimum, radius[selected]


def minimize_supplied_microcanonical_flux(coordinate, flux_rows):
    """Shared minimum over supplied one-coordinate dividing surfaces.

    Closed zero-flux channels and an endpoint tied with an interior surface
    remain valid; a strictly lower positive endpoint is not bracketed.
    """
    arc = np.asarray(coordinate, float)
    counts = np.asarray(flux_rows, float)
    if (
        arc.ndim != 1
        or len(arc) < 3
        or counts.ndim != 2
        or counts.shape[0] != len(arc)
        or not counts.shape[1]
        or not np.all(np.isfinite(arc))
        or np.any(np.diff(arc) <= 0)
        or not np.all(np.isfinite(counts))
        or np.any(counts < 0)
    ):
        raise ValueError("ordered path and compatible finite nonnegative surface fluxes required")
    selected = np.argmin(counts, axis=0)
    minimum = np.min(counts, axis=0)
    interior = np.min(counts[1:-1], axis=0)
    if np.any((minimum > 0) & (interior > minimum)):
        raise ValueError("microcanonical minimum at a path endpoint is not bracketed")
    return minimum, selected
