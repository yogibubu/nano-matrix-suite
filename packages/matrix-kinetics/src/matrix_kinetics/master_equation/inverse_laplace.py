"""Positive inverse Laplace construction for declared Arrhenius assumptions.

For k(T)=A(T/Tref)^n exp(-hc Ea/kT), a piecewise constant DOS gives
F(E)=A(hc/kTref)^n I^n rho(E-Ea). Fractional integration is performed over
whole bins, including the integrable endpoint for 0<n<1. No numerical
canonical inversion or negative-flux clipping is used.
"""

from dataclasses import dataclass
import numpy as np
from scipy.signal import fftconvolve
from scipy.special import gammaln, logsumexp
from .states import HC_OVER_KB_CM_K, C_CM_S


@dataclass(frozen=True)
class InverseLaplaceFlux:
    rates_s1: np.ndarray
    crp: np.ndarray | None
    log_flux_per_cm: np.ndarray
    effective_exponent: float
    method: str
    recomputed_fft_bins: int
    log_crp: np.ndarray | None = None


def arrhenius_flux(
    states,
    *,
    A,
    exponent,
    activation_cm,
    reference_temperature_K=300.0,
    partition_temperature_power=0.0,
    partition_prefactor=1.0,
    maximum_grid_bins=1000000,
    maximum_direct_terms=10000000,
):
    """Invert a single positive term on a uniform finite-bin DOS (holes allowed).

    A separate qualified factor C*T^p in the input canonical measure is
    represented by partition_prefactor=C and partition_temperature_power=p.
    Units of the returned rate follow A*C; bimolecular translational measures
    therefore require explicit units and normalization from thermochemistry.
    Negative effective exponents are not positive fractional integrals of a
    generic grained DOS and require an independently justified analytic model.
    """
    if states.kind != "grains" or states.j is not None:
        raise ValueError("an energy-only finite-bin DOS is required; resolve J channels separately")
    parameters = np.array(
        [
            A,
            exponent,
            activation_cm,
            reference_temperature_K,
            partition_temperature_power,
            partition_prefactor,
        ],
        float,
    )
    if (
        not np.all(np.isfinite(parameters))
        or A <= 0
        or reference_temperature_K <= 0
        or partition_prefactor <= 0
        or activation_cm < 0
    ):
        raise ValueError("positive prefactors/Tref and nonnegative activation threshold required")
    power = exponent + partition_temperature_power
    if power < 0:
        raise ValueError("negative effective exponent needs a qualified analytic DOS inversion")
    width = float(states.width_cm[0])
    if not np.allclose(states.width_cm, width, rtol=1e-12, atol=0):
        raise ValueError("uniform DOS bins required for the FFT fractional integral")
    origin = float(min(states.energy_cm) - width / 2)
    indices = np.rint((states.energy_cm - origin) / width - 0.5).astype(np.int64)
    if (
        not np.allclose(
            states.energy_cm, origin + (indices + 0.5) * width, rtol=0, atol=width * 1e-8
        )
        or len(set(indices)) != states.size
        or min(indices) < 0
    ):
        raise ValueError("nonoverlapping aligned energy bins required")
    size = int(max(indices)) + 1
    if size > maximum_grid_bins:
        raise ValueError("inverse Laplace grid exceeds the declared memory budget")
    log_density = states.log_counts - np.log(states.width_cm)
    grid_log_density = np.full(size, -np.inf)
    grid_log_density[indices] = log_density
    repaired_logs = {}
    scale = float(max(log_density))
    density = np.zeros(size)
    density[indices] = np.exp(log_density - scale)
    energy = origin + (np.arange(size) + 0.5) * width
    if power == 0:
        source_index = np.floor((energy - activation_cm - origin) / width).astype(np.int64)
        flux = np.zeros(size)
        active = (source_index >= 0) & (source_index < size)
        flux[active] = density[source_index[active]]
        recomputed = 0
    else:
        d = np.arange(size, dtype=float)
        high = np.maximum((d + 0.5) * width - activation_cm, 0)
        low = np.maximum((d - 0.5) * width - activation_cm, 0)
        # high^n-low^n evaluated without subtracting two close powers.
        kernel = np.zeros(size)
        active = high > 0
        if not np.any(active):
            zeros = np.zeros(states.size)
            return InverseLaplaceFlux(
                zeros,
                zeros.copy(),
                np.full(states.size, -np.inf),
                float(power),
                "positive bin-integrated fractional convolution",
                0,
                np.full(states.size, -np.inf),
            )
        log_high = np.log(high[active])
        ratio = np.divide(low[active], high[active])
        delta = np.ones(sum(active))
        positive = ratio > 0
        delta[positive] = -np.expm1(power * np.log(ratio[positive]))
        logs = power * log_high - gammaln(power + 1) + np.log(delta)
        kernel_logs = np.full(size, -np.inf)
        kernel_logs[active] = logs
        kernel_scale = float(max(logs))
        kernel[active] = np.exp(logs - kernel_scale)
        flux = fftconvolve(density, kernel)[:size]
        support_start = int(min(indices)) + int(np.flatnonzero(active)[0])
        flux[:support_start] = 0  # analytic convolution support, not clipping
        error_bound = (
            100 * np.finfo(float).eps * max(1.0, np.log2(size)) * density.sum() * kernel.max()
        )
        uncertain = np.flatnonzero((np.arange(size) >= support_start) & (flux <= error_bound))
        if sum(uncertain + 1) > maximum_direct_terms:
            raise FloatingPointError(
                "positive reconstruction exceeds the declared direct-sum budget"
            )
        for j in uncertain:
            flux[j] = density[: j + 1] @ kernel[j::-1]
            repaired_logs[int(j)] = float(logsumexp(grid_log_density[: j + 1] + kernel_logs[j::-1]))
        recomputed = len(uncertain)
        scale += kernel_scale
    log_flux = np.full(size, -np.inf)
    positive = flux > 0
    log_prefactor = (
        np.log(A)
        + np.log(partition_prefactor)
        + power * np.log(HC_OVER_KB_CM_K)
        - exponent * np.log(reference_temperature_K)
    )
    log_flux[positive] = np.log(flux[positive]) + scale + log_prefactor
    if power == 0:
        log_flux[active] = grid_log_density[source_index[active]] + log_prefactor
    else:
        for index, value in repaired_logs.items():
            log_flux[index] = value + log_prefactor
    selected = log_flux[indices]
    rates = np.zeros(states.size)
    crp = np.zeros(states.size)
    active = np.isfinite(selected)
    with np.errstate(over="raise", under="raise", invalid="raise"):
        rates[active] = np.exp(selected[active] - log_density[active])
    log_crp = selected - np.log(C_CM_S)
    if np.any(
        (log_crp[active] < np.log(np.finfo(float).tiny))
        | (log_crp[active] > np.log(np.finfo(float).max))
    ):
        crp = None  # Preserve log CRP; never export a rounded zero as a closed channel.
    else:
        crp[active] = np.exp(log_crp[active])
    return InverseLaplaceFlux(
        rates,
        crp,
        selected,
        float(power),
        "positive bin-integrated fractional convolution",
        recomputed,
        log_crp,
    )


def power_law_arrhenius_flux(
    states,
    *,
    density_power,
    density_origin_cm,
    A,
    exponent,
    activation_cm,
    reference_temperature_K=300.0,
    log_density_coefficient=None,
):
    """Analytic positive inversion for rho(E)=C*(E-origin)^s.

    This supports negative Arrhenius powers when s+n>-1. The supplied grain
    counts must match the independently declared power-law DOS, including its
    normalization. Flux and DOS are integrated over each actual grain. No
    generic fractional derivative of a histogram is asserted to be positive.
    """
    if states.kind != "grains" or states.j is not None:
        raise ValueError("energy-only grain counts required")
    parameters = np.array(
        [density_power, density_origin_cm, A, exponent, activation_cm, reference_temperature_K],
        float,
    )
    if (
        not np.all(np.isfinite(parameters))
        or density_power <= -1
        or density_power + exponent <= -1
        or A <= 0
        or activation_cm < 0
        or reference_temperature_K <= 0
    ):
        raise ValueError(
            "integrable DOS and flux powers, positive A/Tref and nonnegative threshold required"
        )
    lower = states.energy_cm - states.width_cm / 2 - density_origin_cm
    upper = states.energy_cm + states.width_cm / 2 - density_origin_cm

    def log_integral(lo, hi, power):
        p = power + 1
        out = np.full(len(hi), -np.inf)
        active = hi > 0
        left = np.maximum(lo[active], 0)
        right = hi[active]
        ratio = left / right
        factor = np.ones(len(right))
        positive = ratio > 0
        factor[positive] = -np.expm1(p * np.log(ratio[positive]))
        out[active] = p * np.log(right) + np.log(factor) - np.log(p)
        return out

    integrated = log_integral(lower, upper, density_power)
    coefficient = (
        float(states.log_counts[0] - integrated[0])
        if log_density_coefficient is None
        else float(log_density_coefficient)
    )
    if (
        not np.isfinite(coefficient)
        or not np.all(np.isfinite(integrated))
        or not np.allclose(states.log_counts, coefficient + integrated, rtol=0, atol=1e-9)
    ):
        raise ValueError("grain counts do not match the declared analytic power-law DOS")
    flux_integral = log_integral(
        lower - activation_cm, upper - activation_cm, density_power + exponent
    )
    prefactor = (
        np.log(A)
        + exponent * np.log(HC_OVER_KB_CM_K / reference_temperature_K)
        + coefficient
        + gammaln(density_power + 1)
        - gammaln(density_power + exponent + 1)
    )
    log_flux = flux_integral + prefactor - np.log(states.width_cm)
    active = np.isfinite(log_flux)
    rates = np.zeros(states.size)
    crp = np.zeros(states.size)
    with np.errstate(over="raise", under="raise", invalid="raise"):
        rates[active] = np.exp(
            log_flux[active] - (states.log_counts[active] - np.log(states.width_cm[active]))
        )
    log_crp = log_flux - np.log(C_CM_S)
    if np.any(
        (log_crp[active] < np.log(np.finfo(float).tiny))
        | (log_crp[active] > np.log(np.finfo(float).max))
    ):
        crp = None
    else:
        crp[active] = np.exp(log_crp[active])
    return InverseLaplaceFlux(
        rates, crp, log_flux, float(exponent), "exact analytic power-law DOS inversion", 0, log_crp
    )
