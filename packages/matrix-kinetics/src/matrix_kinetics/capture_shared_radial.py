"""Shared acquired radial corrections with the native Gaussian partition.

Distances are between attachment pivots. Angular descriptors and their frozen
metric belong to FragmentAngularGramChart; every product-rule term is retained.
"""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from .capture_pes import BOHR_ANGSTROM, FragmentAngularGramChart, LocalHermiteSurface
from .capture_pair_field import PairResidualInteraction
from .capture_scan_patch import ScanCurve, ScanPatch, quintic_c2_boundary


class QuinticC2RadialWindow:
    """Keep the acquired curve and join its boundary jets to zero outside."""

    def __init__(self, curve, transition_width):
        self.electronic = curve
        self.transition_width = transition_width
        self.lo, self.hi = curve.record['radii'][0], curve.record['radii'][-1]
        self.ends = []
        for r in (self.lo, self.hi):
            t = 1/r if curve.coordinate == 'inverse' else r
            dt = -1/r**2 if curve.coordinate == 'inverse' else 1.
            ddt = 2/r**3 if curve.coordinate == 'inverse' else 0.
            e = float(curve.energy(t)); et = float(curve.energy.derivative()(t))
            ett = float(curve.energy.derivative(2)(t))
            self.ends.append([e, et*dt, ett*dt**2+et*ddt])
        self.left = quintic_c2_boundary(self.lo, transition_width, self.ends[0], inner=True)
        self.right = quintic_c2_boundary(self.hi, transition_width, self.ends[1], inner=False)

    def correction(self, q):
        r = q[:, 0]; value = np.zeros(len(r)); grad = np.zeros_like(q)
        core = (r >= self.lo)&(r <= self.hi)
        value[core], grad[core] = self.electronic.jets(q[core])
        for mask, polynomial in (
                ((r > self.lo-self.transition_width)&(r < self.lo), self.left),
                ((r > self.hi)&(r < self.hi+self.transition_width), self.right)):
            value[mask] = polynomial(r[mask])
            grad[mask, 0] = polynomial.derivative()(r[mask])
        return value, grad


@dataclass
class SharedRadialInteraction:
    parent: PairResidualInteraction
    chart: FragmentAngularGramChart
    angular_lengths: np.ndarray
    references: tuple
    radial_continuation: str = 'native-taper'

    def __post_init__(self):
        if self.radial_continuation not in ('native-taper', 'quintic-c2'):
            raise ValueError('unsupported shared radial continuation')
        self.angular_lengths = np.asarray(self.angular_lengths, float)
        if (not self.references or self.angular_lengths.ndim != 1 or not self.angular_lengths.size
                or np.any(self.angular_lengths <= 0)
                or not np.isfinite(self.angular_lengths).all()):
            raise ValueError('finite positive frozen angular metric and references required')
        centers = np.asarray([r['center'] for r in self.references], float)
        if (centers.shape != (len(self.references), len(self.angular_lengths))
                or not np.isfinite(centers).all()):
            raise ValueError('reference centers must match the angular metric')
        self.partition = LocalHermiteSurface((), centers/self.angular_lengths,
                                            np.ones(len(centers)), 'gaussian')
        self.windows = []
        for ref in self.references:
            a, b = ref['pivot_atoms']
            if a not in self.chart.fragment_atoms[0] or b not in self.chart.fragment_atoms[1]:
                raise ValueError('attachment pivots must belong to their declared fragments')
            curve = ScanCurve.from_dict(ref['curve'])
            r = np.asarray(curve.record['radii'])
            if self.radial_continuation == 'quintic-c2':
                if np.any(np.asarray(curve.record['angular']) != 0):
                    raise ValueError('shared radial continuation requires scalar radial curves')
                self.windows.append(QuinticC2RadialWindow(curve, float(np.ptp(r))/4))
                continue
            zero = ScanCurve(r, np.zeros(len(r)), np.zeros(len(r)), np.zeros((len(r), 1)),
                             coordinate=curve.coordinate)
            self.windows.append(ScanPatch(None, curve, zero, 1., float(np.ptp(r))/4, ()))

    def correction(self, xyz):
        # Native chart complex-step displacements require a contiguous layout.
        xyz = np.ascontiguousarray(xyz, dtype=float)
        q, jac = self.chart.jets(xyz)
        # partition accepts directions as (sample, direction, feature).
        weights, dw = self.partition.partition(q[:, 1:]/self.angular_lengths,
                                               jac[:, :, 1:]/self.angular_lengths)
        e = np.zeros(len(xyz)); g = np.zeros(xyz.shape, dtype=float)
        flat = g.reshape(len(xyz), -1)
        for i, (ref, window) in enumerate(zip(self.references, self.windows)):
            a, b = ref['pivot_atoms']
            delta = xyz[:, b]-xyz[:, a]
            radius = np.linalg.norm(delta, axis=1)
            if np.any(radius <= 0):
                raise ValueError('coincident attachment pivots')
            value, radial = window.correction(np.c_[radius, np.zeros(len(xyz))])
            e += weights[:, i]*value
            flat += dw[:, i]*value[:, None]
            vector = (weights[:, i]*radial[:, 0]*BOHR_ANGSTROM/radius)[:, None]*delta
            g[:, a] -= vector; g[:, b] += vector
        return e, g

    def __call__(self, xyz):
        return self.parent(xyz)+self.correction(xyz)[0]

    def cartesian_energy_gradient(self, xyz):
        e, g = self.parent.cartesian_energy_gradient(xyz)
        de, dg = self.correction(np.asarray(xyz)[None])
        return float(e+de[0]), g+dg[0]

    def predict_jets(self, xyz, frames):
        value = self.parent.predict_jets(xyz, frames)
        de, dg = self.correction(xyz)
        return value+np.column_stack((de, np.einsum('nka,na->nk', frames, dg.reshape(len(xyz), -1))))

    def to_dict(self):
        record = dict(schema='matrix.bane.shared_radial.v1', parent=self.parent.to_dict(),
                    fragment_atoms=[list(g) for g in self.chart.fragment_atoms],
                    angular_lengths=self.angular_lengths.tolist(), references=list(self.references))
        if self.radial_continuation != 'native-taper':
            record['radial_continuation'] = self.radial_continuation
        return record

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.bane.shared_radial.v1':
            raise ValueError('unsupported shared radial interaction')
        return cls(PairResidualInteraction.from_dict(record['parent']),
                   FragmentAngularGramChart(tuple(tuple(g) for g in record['fragment_atoms'])),
                   np.asarray(record['angular_lengths']), tuple(record['references']),
                   record.get('radial_continuation', 'native-taper'))

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()
