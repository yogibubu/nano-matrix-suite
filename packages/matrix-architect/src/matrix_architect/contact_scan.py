"""Conservative local radial/angular response from retained contact scans.

Electronic-state coherence chooses derivative stencils only. It does not split
the potential into electronic states or introduce discontinuities. Angular
coefficients enter a scalar energy, so radial/angular mixed derivatives agree.
The coordinate maps and the global support are supplied by their owners.
"""
import numpy as np
from scipy.interpolate import BPoly, PchipInterpolator


def contact_patch_angular_radius(retained_poses, retained_radii, center, outer_radius,
                                 *, fraction=.45, tolerance=1.e-7):
    """Protect retained observations where the radial correction is active.

    A point on the outer boundary already has zero radial weight. Its nearby
    orientation must not collapse the angular support of an inner correction.
    Inputs contain retained geometries only, without excluded targets.
    """
    z,r,c=map(lambda v:np.asarray(v,float),(retained_poses,retained_radii,center))
    if (z.ndim!=2 or r.shape!=(len(z),) or c.shape!=(z.shape[1],)
            or not len(z) or not all(np.all(np.isfinite(v))for v in (z,r,c))
            or not np.isfinite(outer_radius) or outer_radius<=0
            or not 0<fraction<1 or not np.isfinite(tolerance) or tolerance<=0):
        raise ValueError('finite retained poses, radii and outer support required')
    distance=np.linalg.norm(z-c,axis=1)
    separated=distance>tolerance
    active=(r<outer_radius-tolerance)&separated
    if np.any(active):
        return fraction*float(min(distance[active]))
    if np.any(separated):
        return fraction*float(np.median(distance[separated]))
    raise ValueError('no retained angular scale for contact reconstruction')


class ContactScanResponse:
    """C2 scalar response on a declared radial interval and tangent coordinates."""

    def __init__(self, radii, energies, radial_derivatives, angular_derivatives,
                 stencil_regions, *, coordinate='R'):
        r, e, d, c = map(lambda a: np.asarray(a, float),
                         (radii, energies, radial_derivatives, angular_derivatives))
        labels = np.asarray(stencil_regions)
        if (r.ndim != 1 or len(r) < 2 or np.any(np.diff(r) <= 0)
                or np.any(r <= 0) or e.shape != r.shape or d.shape != r.shape
                or c.ndim != 2 or c.shape[0] != len(r) or not c.shape[1]
                or labels.shape != r.shape or labels.dtype.kind not in 'iu'
                or not all(np.all(np.isfinite(a)) for a in (r, e, d, c))
                or coordinate not in ('R', 'inverse')):
            raise ValueError('ordered finite retained radial jets and integer stencil regions required')
        self.record = dict(schema='matrix.architect.contact_scan_response.v1',
            radii=r.tolist(), energies=e.tolist(), radial_derivatives=d.tolist(),
            angular_derivatives=c.tolist(), stencil_regions=labels.tolist(), coordinate=coordinate)
        self.coordinate = coordinate
        self.interval = (r[0], r[-1])
        axis = r if coordinate == 'R' else 1/r
        derivative = d if coordinate == 'R' else -r*r*d
        order = np.argsort(axis)
        axis, e, derivative, c, labels = (v[order] for v in (axis, e, derivative, c, labels))
        second = PchipInterpolator(axis, derivative).derivative()(axis)
        self.energy_curve = BPoly.from_derivatives(axis,
            [[v, g, h] for v, g, h in zip(e, derivative, second)])
        terms = []
        for k in range(len(axis)):
            members = np.flatnonzero(labels == labels[k])
            near = members[np.argsort(abs(axis[members]-axis[k]), kind='stable')[:3]]
            degree = min(2, len(near)-1)
            dx = axis[near]-axis[k]
            fit = np.linalg.lstsq(np.stack([dx**p for p in range(degree+1)], axis=1),
                                  c[near], rcond=1.e-12)[0]
            zero = np.zeros(c.shape[1])
            terms.append([c[k], fit[1] if degree >= 1 else zero,
                          2*fit[2] if degree >= 2 else zero])
        self.angular_curve = BPoly.from_derivatives(axis, terms)

    def _coordinates(self, radii, angular_coordinates):
        r, q = np.asarray(radii, float), np.asarray(angular_coordinates, float)
        dimension = self.angular_curve.c.shape[-1]
        if (r.ndim != 1 or q.shape != (len(r), dimension)
                or not np.all(np.isfinite(r)) or not np.all(np.isfinite(q))
                or np.any(r < self.interval[0]-1.e-10)
                or np.any(r > self.interval[1]+1.e-10)):
            raise ValueError('finite compatible coordinates inside the declared radial interval required')
        return r, q, dimension

    def energy_values(self, radii, angular_coordinates):
        """Batched scalar values without constructing derivative arrays."""
        r, q, _ = self._coordinates(radii, angular_coordinates)
        x = r if self.coordinate == 'R' else 1/r
        return self.energy_curve(x)+np.sum(self.angular_curve(x)*q, axis=1)

    def jets(self, radii, angular_coordinates):
        """Value, gradient and Hessian in (R, angular coordinates).

        R is measured in angstrom. No Cartesian derivative or unit conversion
        is implicit. Extrapolation beyond the observed interval is rejected.
        """
        r, q, dimension = self._coordinates(radii, angular_coordinates)
        x = r if self.coordinate == 'R' else 1/r
        dx = np.ones_like(r) if self.coordinate == 'R' else -1/r**2
        ddx = np.zeros_like(r) if self.coordinate == 'R' else 2/r**3
        f, c = self.energy_curve(x), self.angular_curve(x)
        fx, cx = self.energy_curve.derivative()(x), self.angular_curve.derivative()(x)
        fxx, cxx = self.energy_curve.derivative(2)(x), self.angular_curve.derivative(2)(x)
        first = fx+np.sum(cx*q, axis=1)
        energy = f+np.sum(c*q, axis=1)
        gradient = np.column_stack((dx*first, c))
        hessian = np.zeros((len(r), dimension+1, dimension+1))
        hessian[:, 0, 0] = dx*dx*(fxx+np.sum(cxx*q, axis=1))+ddx*first
        hessian[:, 0, 1:] = hessian[:, 1:, 0] = dx[:, None]*cx
        return energy, gradient, hessian

    def to_dict(self):
        return dict(self.record)

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.architect.contact_scan_response.v1':
            raise ValueError('unsupported contact scan response')
        keys = ('radii', 'energies', 'radial_derivatives', 'angular_derivatives', 'stencil_regions')
        return cls(*(record[k] for k in keys), coordinate=record['coordinate'])
