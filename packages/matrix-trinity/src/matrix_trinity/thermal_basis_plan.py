"""Basis priorities for SATI's complete quadratic FC/HT thermal operator.

This extends the existing three-logarithm LVC priority to the retained
quadratic and optical operators. It removes no coordinate or matrix element;
the independently checked spectral convergence remains the acceptance test.
"""
import numpy as np
from .quadratic_thermofield import quadratic_thermofield_parameters


def quadratic_thermal_basis_plan(initial, final, optical, temperature_K, *,
                                 weight_factor=3.0, maximum_weight=32):
    """Return positive weights for every physical and auxiliary oscillator.

    Electronic origins do not influence basis priorities. In the FC/LVC
    limit this is the existing ||g_k||^2/omega_k^2 priority. The complete
    quadratic residual and HT source supply additional nonnegative priorities.
    These dimensionless priorities guide truncation, not molecular parameters.
    """
    if (not np.isfinite(weight_factor) or weight_factor <= 0
            or isinstance(maximum_weight, bool) or not isinstance(maximum_weight, int)
            or maximum_weight < 1):
        raise ValueError('positive basis-priority controls required')
    frequency = np.asarray(initial['frequencies_cm'], float)
    nm = len(frequency)
    g = np.asarray(final['linear_couplings_cm'], float)
    if g.ndim != 3 or g.shape[0] != nm or g.shape[1] != g.shape[2]:
        raise ValueError('one complete electronic coupling matrix per SAM mode required')
    ne = g.shape[1]
    ft, _, gt, q, p, occupation = quadratic_thermofield_parameters(
        frequency, np.zeros((ne, ne)), g, final['potential_cm'],
        final['kinetic_cm'], initial['linear_cm'], temperature_K)
    derivative = np.asarray(optical['sam_derivatives_au'], float)
    dipoles = np.asarray(optical['dvr_dipoles_au'], float)
    if (derivative.shape != (nm, ne, 3) or dipoles.ndim != 4
            or dipoles.shape[:2] != (ne, 3)
            or dipoles.shape[2] != dipoles.shape[3]
            or not np.isfinite(derivative).all() or not np.isfinite(dipoles).all()):
        raise ValueError('complete finite FC/HT optical fields required')
    if nm == 0:
        return dict(weights=[], importance=[], physical_modes=0,
                    auxiliary_modes=0, coordinates_removed=0)
    absolute = np.abs(ft)
    linear = np.sum(gt*gt, axis=(1, 2)) / absolute**2
    denominator = (absolute[:, None] + absolute[None, :])**2
    quadratic = np.sum((q*q + p*p) / denominator[None, :, :], axis=(0, 2))
    thermal_derivative = np.concatenate((
        derivative*np.sqrt(occupation+1)[:, None, None],
        derivative*np.sqrt(occupation)[:, None, None]), axis=0)
    optical_norm = np.sum(dipoles*dipoles)/dipoles.shape[2]
    ht = np.sum(thermal_derivative**2, axis=(1, 2))
    ht /= max(float(optical_norm + .5*np.sum(ht)), 1.e-30)
    importance = linear + quadratic + ht
    weights = np.maximum(1, np.minimum(maximum_weight,
        np.rint(1-weight_factor*np.log10(np.maximum(importance, 1.e-30))).astype(int)))
    return dict(weights=weights.tolist(), importance=importance.tolist(),
                linear_importance=linear.tolist(), quadratic_importance=quadratic.tolist(),
                ht_importance=ht.tolist(), weight_factor=float(weight_factor),
                maximum_weight=maximum_weight, physical_modes=nm,
                auxiliary_modes=nm, coordinates_removed=0,
                spectral_convergence_required=True)
