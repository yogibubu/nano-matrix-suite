"""Qualified positive-rate interpolation and mechanism export.

Fits summarize supplied kinetics over a finite T,p domain. They never repair
unqualified microscopic inputs, replace exact zeros or extrapolate silently.
Rate units are cm^(3(order-1)) molecule^(-(order-1)) s^-1.
"""

from dataclasses import dataclass
import math
import numpy as np
from numpy.polynomial.chebyshev import chebvander2d, chebval2d
from .states import HC_OVER_KB_CM_K

AVOGADRO = 6.02214076e23
CM_TO_CAL_MOL = HC_OVER_KB_CM_K * 1.380649e-23 * AVOGADRO / 4.184


def _positive(values, name):
    values = np.asarray(values, float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(
            "finite strictly positive " + name + " required; zero channels must remain explicit"
        )
    return values


def _order(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("positive integer reaction order required")
    return value


@dataclass(frozen=True)
class FitQuality:
    maximum_log_error: float
    maximum_relative_error: float
    rms_log_error: float
    independent_validation: bool
    qualified: bool
    tolerance: float


def _quality(calculated, reference, tolerance, independent):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("positive finite fit tolerance required")
    delta = np.log(_positive(calculated, "calculated rates")) - np.log(
        _positive(reference, "reference rates")
    )
    maximum = float(np.max(abs(delta)))
    relative = float(np.max(abs(np.expm1(delta))))
    return FitQuality(
        maximum,
        relative,
        float(np.sqrt(np.mean(delta**2))),
        independent,
        relative <= tolerance,
        float(tolerance),
    )


def _bounds(values, limits, extrapolate):
    if not extrapolate and np.any((values < limits[0]) | (values > limits[1])):
        raise ValueError("requested condition outside the fitted domain")


@dataclass(frozen=True)
class ArrheniusFit:
    log_A: float
    exponent: float
    activation_cm: float
    reference_temperature_K: float
    temperature_range_K: tuple
    reaction_order: int
    quality: FitQuality

    def evaluate(self, temperature_K, *, extrapolate=False):
        t = _positive(temperature_K, "temperatures")
        _bounds(t, self.temperature_range_K, extrapolate)
        with np.errstate(over="raise", under="raise", invalid="raise"):
            return np.exp(
                self.log_A
                + self.exponent * np.log(t / self.reference_temperature_K)
                - HC_OVER_KB_CM_K * self.activation_cm / t
            )

    def chemkin_parameters(self):
        if not self.quality.qualified:
            raise ValueError("unqualified rate fit cannot be exported")
        logA = (
            self.log_A
            - self.exponent * np.log(self.reference_temperature_K)
            + (self.reaction_order - 1) * np.log(AVOGADRO)
        )
        return math.exp(logA), self.exponent, self.activation_cm * CM_TO_CAL_MOL


def fit_arrhenius(
    temperatures_K,
    rates,
    *,
    reaction_order=1,
    reference_temperature_K=300.0,
    validation=None,
    relative_tolerance=0.05,
):
    t = _positive(temperatures_K, "temperatures")
    k = _positive(rates, "rates")
    if t.ndim != 1 or k.shape != t.shape or len(t) < 3 or len(np.unique(t)) != len(t):
        raise ValueError("at least three distinct matched T,k observations required")
    _order(reaction_order)
    _positive(reference_temperature_K, "reference temperature")
    x = np.column_stack(
        (np.ones(t.size), np.log(t / reference_temperature_K), -reference_temperature_K / t)
    )
    coefficients, _, rank, _ = np.linalg.lstsq(x, np.log(k), rcond=None)
    if rank != 3:
        raise ValueError("Arrhenius design is rank deficient")
    coefficients[2] *= reference_temperature_K / HC_OVER_KB_CM_K
    provisional = ArrheniusFit(
        *map(float, coefficients),
        float(reference_temperature_K),
        (float(min(t)), float(max(t))),
        reaction_order,
        None,
    )
    vt, vk = (t, k) if validation is None else validation
    q = _quality(provisional.evaluate(vt), vk, relative_tolerance, validation is not None)
    return ArrheniusFit(
        provisional.log_A,
        provisional.exponent,
        provisional.activation_cm,
        provisional.reference_temperature_K,
        provisional.temperature_range_K,
        reaction_order,
        q,
    )


@dataclass(frozen=True)
class PlogFit:
    pressures_Pa: np.ndarray
    fits: tuple
    quality: FitQuality

    def evaluate(self, temperature_K, pressure_Pa, *, extrapolate=False):
        t, p = np.broadcast_arrays(
            _positive(temperature_K, "temperatures"), _positive(pressure_Pa, "pressures")
        )
        _bounds(p, (self.pressures_Pa[0], self.pressures_Pa[-1]), extrapolate)
        # PLOG uses the closest pressure limit outside the pressure domain only
        # when the caller explicitly permits it; temperature extrapolation also explicit.
        hi = np.clip(np.searchsorted(self.pressures_Pa, p, side="right"), 1, len(self.fits) - 1)
        lo = hi - 1
        fraction = (np.log(p) - np.log(self.pressures_Pa[lo])) / np.log(
            self.pressures_Pa[hi] / self.pressures_Pa[lo]
        )
        fraction = np.clip(fraction, 0, 1)
        values = np.stack([np.log(f.evaluate(t, extrapolate=extrapolate)) for f in self.fits])
        left = np.take_along_axis(values, lo[None, ...], axis=0)[0]
        right = np.take_along_axis(values, hi[None, ...], axis=0)[0]
        return np.exp(left + (right - left) * fraction)

    def chemkin(self, reaction):
        if not self.quality.qualified:
            raise ValueError("unqualified pressure fit cannot be exported")
        if not reaction or "\n" in reaction:
            raise ValueError("single reaction expression required")
        lines = [reaction + "  1.0 0.0 0.0"]
        for p, fit in zip(self.pressures_Pa, self.fits):
            a, b, e = fit.chemkin_parameters()
            lines.append(f"    PLOG / {p / 101325:.12g} {a:.12g} {b:.12g} {e:.12g} /")
        return "\n".join(lines) + "\n"


def fit_plog(
    temperatures_K,
    pressures_Pa,
    rates,
    *,
    reaction_order=1,
    validation=None,
    relative_tolerance=0.05,
):
    t = _positive(temperatures_K, "temperatures")
    p = _positive(pressures_Pa, "pressures")
    k = _positive(rates, "rates")
    if p.ndim != 1 or len(p) < 2 or np.any(np.diff(p) <= 0) or k.shape != (len(t), len(p)):
        raise ValueError("ordered pressures and rate table shaped (T,p) required")
    fits = tuple(
        fit_arrhenius(
            t, k[:, i], reaction_order=reaction_order, relative_tolerance=relative_tolerance
        )
        for i in range(len(p))
    )
    provisional = PlogFit(p.copy(), fits, None)
    vt, vp, vk = (t[:, None], p[None, :], k) if validation is None else validation
    quality = _quality(provisional.evaluate(vt, vp), vk, relative_tolerance, validation is not None)
    return PlogFit(p.copy(), fits, quality)


def _reduced(t, p, t_range, p_range):
    x = (2 / t - 1 / t_range[0] - 1 / t_range[1]) / (1 / t_range[1] - 1 / t_range[0])
    y = (2 * np.log10(p) - np.log10(p_range[0]) - np.log10(p_range[1])) / np.log10(
        p_range[1] / p_range[0]
    )
    return x, y


@dataclass(frozen=True)
class ChebyshevFit:
    coefficients: np.ndarray
    temperature_range_K: tuple
    pressure_range_Pa: tuple
    reaction_order: int
    quality: FitQuality

    def evaluate(self, temperature_K, pressure_Pa, *, extrapolate=False):
        t, p = np.broadcast_arrays(
            _positive(temperature_K, "temperatures"), _positive(pressure_Pa, "pressures")
        )
        _bounds(t, self.temperature_range_K, extrapolate)
        _bounds(p, self.pressure_range_Pa, extrapolate)
        x, y = _reduced(t, p, self.temperature_range_K, self.pressure_range_Pa)
        with np.errstate(over="raise", under="raise", invalid="raise"):
            return 10 ** chebval2d(x, y, self.coefficients)

    def chemkin(self, reaction):
        if not self.quality.qualified:
            raise ValueError("unqualified rate fit cannot be exported")
        if not reaction or "\n" in reaction:
            raise ValueError("single reaction expression required")
        coefficients = self.coefficients.copy()
        coefficients[0, 0] += (self.reaction_order - 1) * np.log10(AVOGADRO)
        lines = [
            reaction + "  1.0 0.0 0.0",
            f"    TCHEB / {self.temperature_range_K[0]:.12g} {self.temperature_range_K[1]:.12g} /",
            f"    PCHEB / {self.pressure_range_Pa[0] / 101325:.12g} {self.pressure_range_Pa[1] / 101325:.12g} /",
            f"    CHEB / {coefficients.shape[0]} {coefficients.shape[1]} /",
        ]
        lines.extend(
            "    CHEB / " + " ".join(f"{v:.12g}" for v in row) + " /" for row in coefficients
        )
        return "\n".join(lines) + "\n"


def fit_chebyshev(
    temperatures_K,
    pressures_Pa,
    rates,
    *,
    degrees=(3, 2),
    reaction_order=1,
    validation=None,
    relative_tolerance=0.05,
):
    t = _positive(temperatures_K, "temperatures")
    p = _positive(pressures_Pa, "pressures")
    k = _positive(rates, "rates")
    _order(reaction_order)
    if (
        t.ndim != 1
        or p.ndim != 1
        or len(t) < 2
        or len(p) < 2
        or len(np.unique(t)) != len(t)
        or len(np.unique(p)) != len(p)
        or k.shape != (len(t), len(p))
    ):
        raise ValueError("distinct T,p grids and matching positive rate table required")
    if len(degrees) != 2 or any(
        isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in degrees
    ):
        raise ValueError("two nonnegative integer polynomial degrees required")
    tr = (float(min(t)), float(max(t)))
    pr = (float(min(p)), float(max(p)))
    tt, pp = np.meshgrid(t, p, indexing="ij")
    x, y = _reduced(tt, pp, tr, pr)
    design = chebvander2d(x.ravel(), y.ravel(), degrees)
    solution, _, rank, _ = np.linalg.lstsq(design, np.log10(k).ravel(), rcond=None)
    if rank != np.prod(np.array(degrees) + 1):
        raise ValueError("Chebyshev design is rank deficient; reduce the declared degree")
    coefficients = solution.reshape(tuple(d + 1 for d in degrees))
    provisional = ChebyshevFit(coefficients, tr, pr, reaction_order, None)
    vt, vp, vk = (tt, pp, k) if validation is None else validation
    quality = _quality(provisional.evaluate(vt, vp), vk, relative_tolerance, validation is not None)
    return ChebyshevFit(coefficients, tr, pr, reaction_order, quality)
