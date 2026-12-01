"""Adiabatic angular-momentum projection of the rigid BANE-B flux."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import atomic_mass, h, hbar
from scipy.special import gamma
from scipy.stats import qmc

from .vrc_resolved import CM_J, _rotational_measure
from .vrc_tst import HARTREE_J


@dataclass(frozen=True)
class ProjectedSurfaceFlux:
    """Flux density per unit J and folded |K|, both in units of hbar."""

    replicate_crp: np.ndarray

    @property
    def crp(self):
        return self.replicate_crp.mean(axis=0)


def projected_surface_flux(engine, facets, energy_cm, j_hbar, k_hbar, *,
                           seed=0, power=10, replicates=4):
    """Integrate at specified E, J and |K| on a rigid dividing surface.

    The projection axis is the least-inertia principal axis of the locked
    fragment-plus-orbital tensor. The azimuth of J around it is integrated.
    The two signs of K are combined by time reversal. This returns a
    differential semiclassical measure, so integrating K from 0 to J and J
    over an angular shell restores the usual BANE-B E,J count.
    """
    energy, j, k = map(lambda x: np.asarray(x, float), (energy_cm, j_hbar, k_hbar))
    facets = tuple(facets)
    if (energy.ndim != 1 or energy.shape != j.shape or energy.shape != k.shape
            or not len(energy) or not all(np.all(np.isfinite(x)) for x in (energy, j, k))
            or np.any(j <= 0) or np.any(k < 0) or np.any(k > j) or not facets
            or engine.relaxation is not None or engine.normalization is not None
            or not 1 <= power <= 20 or replicates < 2):
        raise ValueError("rigid unnormalized surface and finite E, J > 0, 0 <= |K| <= J required")
    ma, mb = sum(engine.a.masses_amu), sum(engine.b.masses_amu)
    mu = atomic_mass*ma*mb/(ma+mb)
    da, qa = _rotational_measure(engine.a)
    db, qb = _rotational_measure(engine.b)
    exponent = (da+db-1)/2
    if exponent <= 0:
        raise ValueError("at least one rotating fragment is required for the projected flux")
    coefficient = h*(2*np.pi*mu/h**2)**1.5*qa*qb*CM_J**exponent/(
        (2*np.pi)**2*gamma(exponent+1))
    ia = np.linalg.pinv(engine.a.inverse_inertia, rcond=1e-12, hermitian=True)
    ib = np.linalg.pinv(engine.b.inverse_inertia, rcond=1e-12, hermitian=True)
    streams = np.random.SeedSequence(seed).spawn(replicates)
    results = np.zeros((replicates, len(energy)))
    for replica, stream in enumerate(streams):
        u = qmc.Sobol(7, scramble=True, seed=int(stream.generate_state(1)[0])).random_base2(power)
        cos2 = np.cos(2*np.pi*u[:, 6])**2
        for index, _ in enumerate(facets):
            center, rotation, inverse_mass, exposed, radius, *_ = engine.surface_geometry(
                facets, index, u[:, :5], kinematics=True)
            if not exposed.any():
                continue
            center, rotation = center[exposed], rotation[exposed]
            r = center*1e-10
            locked = ia + np.einsum("nij,jk,nlk->nil", rotation, ib, rotation)
            locked += mu*(np.sum(r*r, axis=1)[:, None, None]*np.eye(3)
                          - np.einsum("ni,nj->nij", r, r))
            moments = np.linalg.eigvalsh(locked)
            if np.any(moments <= 0):
                raise ValueError("singular locked inertia on the projected surface")
            xyz_a = np.broadcast_to(engine.a.coordinates_angstrom,
                                    (len(center), *engine.a.coordinates_angstrom.shape))
            xyz_b = np.einsum("nij,aj->nai", rotation, engine.b.coordinates_angstrom) + center[:, None]
            xyz = np.concatenate((xyz_a, xyz_b), axis=1)
            potential = np.concatenate([np.asarray(engine.energy(xyz[start:start+engine.batch_size]))
                                        for start in range(0, len(xyz), engine.batch_size)])*HARTREE_J/CM_J
            if potential.shape != (len(xyz),) or not np.all(np.isfinite(potential)):
                raise ValueError("finite interaction energies required")
            axial = .5*hbar**2/CM_J/moments[:, 0]
            transverse = .5*hbar**2/CM_J*(cos2[exposed]/moments[:, 1]
                                          + (1-cos2[exposed])/moments[:, 2])
            base = coefficient*4*np.pi*(radius[exposed]*1e-10)**2*np.sqrt(
                inverse_mass[exposed]/np.prod(moments, axis=1))/len(u)
            for start in range(0, len(energy), 64):
                part = slice(start, start+64)
                available = (energy[part, None] - potential
                             - k[part, None]**2*axial
                             - (j[part, None]**2-k[part, None]**2)*transverse)
                results[replica, part] += (np.maximum(available, 0)**exponent @ base)
    # The full shell has 4 pi J² hbar³. Folding the signs gives d|K|/J.
    results *= 4*np.pi*hbar**3*j
    return ProjectedSurfaceFlux(results)
