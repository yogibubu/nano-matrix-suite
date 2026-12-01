"""Classical harmonic internal configurations for flexible flux-side launches."""
from dataclasses import dataclass

import numpy as np
from scipy.constants import atomic_mass, electron_mass, physical_constants

from .vrc_relaxed import _angular_axes, _rigid_tangent, fragment_internal_basis

_BOHR_A = physical_constants['Bohr radius'][0]*1.e10
_AMU_ELECTRON = atomic_mass/electron_mass


def aligned_fragment_pose(xyz, fragment):
    """Mass-weighted proper alignment, with a physical-axis gauge for linear rotors."""
    center = np.average(xyz, axis=0, weights=fragment.masses_amu)
    cov = fragment.coordinates_angstrom.T @ (fragment.masses_amu[:, None]*(xyz-center))
    u, _, v = np.linalg.svd(cov)
    u[:, -1] *= np.linalg.det(u@v)
    return center, (u@v).T


@dataclass(frozen=True)
class _FragmentModes:
    fragment: object
    axes: np.ndarray
    vectors: np.ndarray
    force_constants: np.ndarray

    @classmethod
    def from_hessian(cls, fragment, hessian):
        n = len(fragment.masses_amu)
        axes = _angular_axes(fragment)
        if n > 2 and len(axes) != 3:
            raise ValueError('polyatomic linear-fragment bending requires a degenerate body-frame treatment')
        hessian = np.asarray(hessian, dtype=float)
        if hessian.shape != (3*n, 3*n) or not np.all(np.isfinite(hessian)):
            raise ValueError('each isolated fragment Hessian must be a finite Cartesian matrix in Hartree/bohr^2')
        internal = fragment_internal_basis(fragment).reshape(3*n, -1)/np.sqrt(_AMU_ELECTRON)
        k, mixing = np.linalg.eigh(internal.T @ ((hessian+hessian.T)/2) @ internal)
        if np.any(k <= 0.):
            raise ValueError('isolated fragment internal Hessian must be positive definite')
        vectors = (internal @ mixing).reshape(n, 3, -1)
        return cls(fragment, axes, vectors, k)

    def sample(self, kt, rng):
        q = rng.normal(size=len(self.force_constants))*np.sqrt(kt/self.force_constants)
        xyz = self.fragment.coordinates_angstrom/_BOHR_A + self.vectors @ q
        return xyz, float(.5*np.dot(self.force_constants, q*q))


class ThermalInternalLaunch:
    """Harmonic positional ensemble on rigid poses with conditional Maxwell momenta.

    The rigid external flux weights are retained. This factorized launch
    diagnoses the effect of thermal internal preparation. It is not the
    partition measure of a fully flexible canonical dividing surface.
    """
    def __init__(self, a, b, hessians):
        if len(hessians) != 2:
            raise ValueError('two isolated-fragment Hessians required in BANE fragment order')
        self.a, self.b = (_FragmentModes.from_hessian(f, h) for f, h in zip((a, b), hessians, strict=True))
        self.mass = _AMU_ELECTRON*np.r_[a.masses_amu, b.masses_amu]
        self.ma, self.mb = sum(a.masses_amu), sum(b.masses_amu)

    @property
    def mode_counts(self):
        return len(self.a.force_constants), len(self.b.force_constants)

    def sample(self, center, rotation, normal, torque_a, torque_b, kt, rng):
        xa, ea = self.a.sample(kt, rng)
        xb, eb = self.b.sample(kt, rng)
        for x, model in ((xa, self.a), (xb, self.b)):
            # A Gaussian draw can leave the reference alignment branch.
            # Refuse that draw rather than treating it as lying on the surface.
            _, recovered = aligned_fragment_pose(x, model.fragment)
            if not np.allclose(recovered @ model.fragment.coordinates_angstrom.T,
                               model.fragment.coordinates_angstrom.T, atol=1.e-8, rtol=0.):
                raise ValueError('thermal launch leaves the reference fragment alignment branch')
        xb = xb @ rotation.T
        na = len(xa)
        xyz = np.concatenate((xa, xb+center/_BOHR_A))
        axes_a = self.a.axes
        axes_b = self.b.axes @ rotation.T
        rigid = _rigid_tangent(xa, xb, self.ma, self.mb, axes_a, axes_b)
        internal = np.zeros((len(xyz), 3, sum(self.mode_counts)))
        internal[:na, :, :self.mode_counts[0]] = self.a.vectors
        internal[na:, :, self.mode_counts[0]:] = np.einsum('ij,njk->nik', rotation, self.b.vectors)
        tangent = np.concatenate((rigid, internal), axis=2).reshape(3*len(xyz), -1)
        mass_root = np.sqrt(np.repeat(self.mass, 3))
        weighted = tangent * mass_root[:, None]
        # QR spans relative translation, physical rotation and all retained
        # internal directions without introducing center-of-mass velocity.
        q, r = np.linalg.qr(weighted, mode='reduced')
        if np.any(abs(np.diag(r)) < 1.e-12):
            raise ValueError('singular thermal launch tangent')
        ds = np.r_[normal, axes_a@torque_a/_BOHR_A, axes_b@torque_b/_BOHR_A,
                   np.zeros(sum(self.mode_counts))]
        direction = np.linalg.solve(r.T, ds)
        direction /= np.linalg.norm(direction)
        gaussian = rng.normal(size=len(ds))
        y = gaussian - (gaussian@direction + np.sqrt(2*rng.exponential()))*direction
        velocity = (q@y*np.sqrt(kt)/mass_root).reshape(xyz.shape)
        return xyz, velocity, ea+eb
