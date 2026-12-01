"""Incoherent two-transition-state entrance flux on an exact common E,J grid.

Eliminating a short-lived unthermalized pre-reaction complex at steady state
replaces two serial fluxes A and B by A*B/(A+B). The scales are declared
statistical conversions (e.g. a symmetry divisor), never rate-fit parameters.
This owner does not model collisional stabilization of that eliminated well
or coherent propagation between the dividing surfaces.
"""
import numpy as np
from .molecular_inputs import ResolvedMicrocanonicalFlux


def effective_two_transition_flux(outer, inner, *, outer_statistical_scale=1.,
                                  inner_statistical_scale=1., source):
    """Return the product/return competition used by a two-TS entrance model.

    Both supplied fluxes must use the same physical energy/J labels and common
    state-counting convention after the explicit statistical scales. A caller
    must retain the pre-complex as a well instead if its collisions matter.
    Multiplicities already present in the source arrays are not inserted here.
    """
    if not isinstance(outer, ResolvedMicrocanonicalFlux) or not isinstance(inner, ResolvedMicrocanonicalFlux):
        raise TypeError('two resolved microcanonical fluxes required')
    if (outer.reference != inner.reference or set(outer.included_sectors) != set(inner.included_sectors)
            or not np.array_equal(outer.energy_cm, inner.energy_cm)
            or not np.array_equal(outer.j, inner.j)):
        raise ValueError('two-TS sources require identical absolute E,J grids and sectors')
    if not isinstance(source, str) or not source.strip():
        raise ValueError('physical two-TS source and statistical conventions required')
    scales = np.asarray([outer_statistical_scale, inner_statistical_scale], float)
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError('finite positive statistical scales required')
    a, b = outer.crp*scales[0], inner.crp*scales[1]
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise FloatingPointError('scaled flux exceeds finite representation')
    lower, upper = np.minimum(a,b), np.maximum(a,b)
    ratio = np.divide(lower, upper, out=np.zeros_like(lower), where=upper>0)
    effective = lower/(1+ratio)
    return ResolvedMicrocanonicalFlux(outer.energy_cm,outer.j,effective,outer.reference,
        outer.included_sectors,dict(owner='matrix_kinetics.master_equation.serial_bottleneck',
            source=source,model='steady-state elimination of an unthermalized pre-complex',
            formula='A*B/(A+B)',outer_statistical_scale=float(scales[0]),
            inner_statistical_scale=float(scales[1]),outer_provenance=outer.provenance,
            inner_provenance=inner.provenance,coherent_scattering=False,
            eliminated_well_collisions=False,reference_rate_fitted=False))


def resolved_microvariational_flux(energy_cm, j, radius_angstrom, thresholds_cm,
                                  channel_weights, *, reference, included_sectors, source):
    """Minimize supplied physical state counts over radial surfaces per E,J.

    thresholds[J,R,channel] already contain electronic, transverse and
    centrifugal energies on the same absolute origin. weights[J,channel]
    contain the physical state weights (including any declared angular
    quadrature). They are never normalized to unity: a CRP is a state sum.
    Cumulative sorted thresholds avoid allocating an energy-by-channel matrix.
    """
    energy=np.asarray(energy_cm,float);angular=np.asarray(j,float);radius=np.asarray(radius_angstrom,float)
    thresholds=np.asarray(thresholds_cm,float);weights=np.asarray(channel_weights,float)
    if (energy.ndim!=1 or len(energy)<2 or np.any(np.diff(energy)<=0)
            or angular.ndim!=1 or not len(angular) or len(np.unique(angular))!=len(angular)
            or radius.ndim!=1 or len(radius)<2 or np.any(np.diff(radius)<=0) or np.any(radius<=0)
            or thresholds.ndim!=3 or thresholds.shape[:2]!=(len(angular),len(radius))
            or weights.shape!=(len(angular),thresholds.shape[2]) or not thresholds.shape[2]
            or np.any(weights<0) or np.any(weights.sum(axis=1)<=0)
            or not all(np.all(np.isfinite(a)) for a in (energy,angular,radius,thresholds,weights))):
        raise ValueError('ordered E/R, unique J and finite weighted J,R,channel thresholds required')
    if not isinstance(source,str) or not source.strip():raise ValueError('physical threshold source required')
    rows=[];selected=[]
    for index in range(len(angular)):
        best=np.full(len(energy),np.inf);argmin=np.zeros(len(energy),dtype=int)
        for surface in range(len(radius)):
            order=np.argsort(thresholds[index,surface],kind='stable')
            counts=np.r_[0.,np.cumsum(weights[index,order])]
            candidate=counts[np.searchsorted(thresholds[index,surface,order],energy,side='right')]
            take=candidate<best;best[take]=candidate[take];argmin[take]=surface
        rows.append(best);selected.append(argmin.tolist())
    return ResolvedMicrocanonicalFlux(np.tile(energy,len(angular)),np.repeat(angular,len(energy)),
        np.concatenate(rows),reference,tuple(included_sectors),
        dict(owner='matrix_kinetics.master_equation.serial_bottleneck.resolved_microvariational_flux',
            source=source,radial_nodes_angstrom=radius.tolist(),minimizing_surface_indices=selected,
            physical_channel_weights_normalized=False,implicit_state_or_J_factors=False))
