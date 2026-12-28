"""Short-range angular/environment correction to a homogeneous Gupta cluster.

Coordinates are in angstrom, energies in eV. Gradients and Hessian products
are analytic, including both derivatives of the C2 radial switch.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

GUPTA_THREE_BODY_SCHEMA = "matrix.zaff.gupta_three_body.v1"


@dataclass(frozen=True)
class GuptaThreeBodyParameters:
    weights_eV: tuple[float, float, float, float]
    # Signed shape coefficient: positive for the Ag off-fcc penalty.
    penalty_eV: float
    r_on_ratio: float = 1.15
    r_off_ratio: float = 1.33
    # Optional smooth corrections P_4, P_5, ... for metal-specific angular fits.
    legendre_correction_eV: tuple[float, ...] = ()
    coordination_correction_eV: tuple[float, ...] = ()

    def __post_init__(self):
        weights = tuple(self.weights_eV)
        correction = tuple(self.legendre_correction_eV)
        coordination = tuple(self.coordination_correction_eV)
        values = (*weights, self.penalty_eV, self.r_on_ratio, self.r_off_ratio,
                  *correction, *coordination)
        if (len(weights) != 4 or not np.isfinite(values).all()
                or not 0 < self.r_on_ratio < self.r_off_ratio):
            raise ValueError("Invalid three-body angular weights, penalty or switch")
        object.__setattr__(self, "weights_eV", weights)
        object.__setattr__(self, "legendre_correction_eV", correction)
        object.__setattr__(self, "coordination_correction_eV", coordination)

    def to_dict(self):
        result = dict(weights_eV=list(self.weights_eV), penalty_eV=self.penalty_eV,
                      r_on_ratio=self.r_on_ratio, r_off_ratio=self.r_off_ratio)
        if self.legendre_correction_eV:
            result["legendre_correction_eV"] = list(self.legendre_correction_eV)
        if self.coordination_correction_eV:
            result["coordination_correction_eV"] = list(self.coordination_correction_eV)
        return result


AG20_ANGULAR_THREE_BODY = GuptaThreeBodyParameters(
    (-.00536, .01975, -.00369, -.20182), 3.523)


AG20_38_ANGULAR_THREE_BODY = GuptaThreeBodyParameters(**{'weights_eV': [0.034093158070639396, 0.0017823266666716112, -0.04853909124962642, 0.07526625689322552], 'penalty_eV': 0.0, 'r_on_ratio': 1.0890736357383488, 'r_off_ratio': 1.5690374318010867, 'legendre_correction_eV': [0.01610702993732246, -0.025961126172828947, -0.021527811641018673, -0.011764229382015568, -0.00801815748837244], 'coordination_correction_eV': [-0.003897444985210143, -0.10802637046346894, 0.0034668351625333623, -0.2232444001482577, 0.1589948992392179]})

@lru_cache(maxsize=128)
def _legendre_terms(correction):
    coefficients = np.array((0., 0., 0., 0., *correction))
    return (coefficients, np.polynomial.legendre.legder(coefficients),
            np.polynomial.legendre.legder(coefficients, 2))


@lru_cache(maxsize=128)
def _coordination_terms(correction):
    coefficients = np.array(correction)
    return (coefficients, np.polynomial.legendre.legder(coefficients),
            np.polynomial.legendre.legder(coefficients, 2))


def gupta_angular_function(cosine, parameters=AG20_ANGULAR_THREE_BODY):
    """Return h0(c) and two derivatives; its cubic part interpolates four angles."""
    c = np.asarray(cosine, dtype=float)
    w60, w90, w120, w180 = parameters.weights_eV
    a0 = w90
    a2 = 2 * (w60 + w120 - 2 * w90)
    a3 = (w90 - w60 + w120 + a2 - w180) / .75
    a1 = w60 - w120 - .25 * a3
    penalty = parameters.penalty_eV
    h = a0 + c * (a1 + c * (a2 + c * a3)) + penalty * (
        c**7 + c**6 - .5*c**5 - .5*c**4 + .0625*c**3 + .0625*c**2)
    dh = a1 + c * (2*a2 + 3*a3*c) + penalty * (
        7*c**6 + 6*c**5 - 2.5*c**4 - 2*c**3 + .1875*c**2 + .125*c)
    ddh = 2*a2 + 6*a3*c + penalty * (
        42*c**5 + 30*c**4 - 10*c**3 - 6*c**2 + .375*c + .125)
    if parameters.legendre_correction_eV:
        coefficients, first, second = _legendre_terms(parameters.legendre_correction_eV)
        h = h + np.polynomial.legendre.legval(c, coefficients)
        dh = dh + np.polynomial.legendre.legval(c, first)
        ddh = ddh + np.polynomial.legendre.legval(c, second)
    return h, dh, ddh


def _switch(r, r0, parameters):
    length = r0 * (parameters.r_off_ratio - parameters.r_on_ratio)
    t = np.clip((r - r0*parameters.r_on_ratio) / length, 0., 1.)
    f = 1 - t**3 * (10 - 15*t + 6*t*t)
    df = -30*t*t*(1-t)**2 / length
    ddf = -60*t*(1-t)*(1-2*t) / length**2
    return f, df, ddf


def _evaluate(coordinates, r0, parameters, vector=None):
    x = np.asarray(coordinates, dtype=float)
    if (x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all()
            or not np.isfinite(r0) or r0 <= 0):
        raise ValueError("Three-body coordinates must be finite (n,3), with positive r0")
    if not isinstance(parameters, GuptaThreeBodyParameters):
        raise TypeError("Three-body parameters must be GuptaThreeBodyParameters")
    v = None if vector is None else np.asarray(vector, dtype=float)
    if v is not None and (v.shape != x.shape or not np.isfinite(v).all()):
        raise ValueError("Three-body vector must be finite and match coordinates")
    energy, derivative = 0., np.zeros_like(x)
    for i in range(len(x)):
        d = x - x[i]
        r = np.linalg.norm(d, axis=1)
        if np.any((r <= 1e-10) & (np.arange(len(x)) != i)):
            raise ValueError("Three-body atoms must not coincide")
        nb = np.flatnonzero((r < r0*parameters.r_off_ratio) & (np.arange(len(x)) != i))
        if len(nb) < 2:
            continue
        r = r[nb]
        u = d[nb] / r[:, None]
        f, df, ddf = _switch(r, r0, parameters)
        c = u @ u.T
        h, dh, ddh = gupta_angular_function(c, parameters)
        has_coordination = bool(parameters.coordination_correction_eV)
        if has_coordination:
            hc, hdc, hddc = _coordination_terms(parameters.coordination_correction_eV)
            h1 = np.polynomial.legendre.legval(c, hc)
            dh1 = np.polynomial.legendre.legval(c, hdc)
            ddh1 = np.polynomial.legendre.legval(c, hddc)
            z = (f.sum() - 12.) / 12.
            h, dh, ddh = h + z*h1, dh + z*dh1, ddh + z*ddh1
        ff = np.outer(f, f)
        np.fill_diagonal(ff, 0.)
        energy += .5 * np.sum(ff*h)
        if has_coordination:
            slope_energy = .5 * np.sum(ff*h1)
        radial = np.outer(df, f)*h
        np.fill_diagonal(radial, 0.)
        radial = radial.sum(1)
        angular = ff*dh/r[:, None]
        projection = (angular*c).sum(1)
        if v is None:
            pairs = radial[:, None]*u + angular @ u - projection[:, None]*u
            if has_coordination:
                pairs += (slope_energy/12.)*df[:, None]*u
        else:
            dv = v[nb] - v[i]
            dr = (u*dv).sum(1)
            du = (dv - u*dr[:, None])/r[:, None]
            dc = du @ u.T + u @ du.T
            df_direction = df*dr
            dff = np.outer(df_direction, f) + np.outer(f, df_direction)
            np.fill_diagonal(dff, 0.)
            h_direction, dh_direction = dh*dc, ddh*dc
            if has_coordination:
                z_direction = df_direction.sum()/12.
                h_direction += z_direction*h1
                dh_direction += z_direction*dh1
                slope_direction = .5*np.sum(dff*h1 + ff*dh1*dc)
            dradial = (np.outer(ddf*dr, f)*h + np.outer(df, df_direction)*h
                       + np.outer(df, f)*h_direction)
            np.fill_diagonal(dradial, 0.)
            dradial = dradial.sum(1)
            dangular = (dff*dh + ff*dh_direction)/r[:, None] - angular*(dr/r)[:, None]
            dprojection = (dangular*c + angular*dc).sum(1)
            pairs = (dradial[:, None]*u + radial[:, None]*du
                     + dangular @ u + angular @ du
                     - dprojection[:, None]*u - projection[:, None]*du)
            if has_coordination:
                pairs += (slope_direction*df[:, None]*u + slope_energy*(
                    (ddf*dr)[:, None]*u + df[:, None]*du))/12.
        derivative[nb] += pairs
        derivative[i] -= pairs.sum(0)
    return float(energy), derivative


def gupta_three_body_energy_gradient(coordinates_angstrom, r0,
                                     parameters=AG20_ANGULAR_THREE_BODY):
    """Return the additional angular/environment energy and gradient."""
    return _evaluate(coordinates_angstrom, r0, parameters)


def gupta_three_body_hessian_vector_product(coordinates_angstrom, vector_angstrom,
                                           r0, parameters=AG20_ANGULAR_THREE_BODY):
    """Return the analytic angular Hessian times a Cartesian displacement."""
    return _evaluate(coordinates_angstrom, r0, parameters, vector_angstrom)[1]
