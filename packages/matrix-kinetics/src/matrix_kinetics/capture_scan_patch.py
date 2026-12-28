"""Conservative compact completion of acquired rigid-fragment radial scans.

The electronic scan and the restriction of the parent field use the same local
coordinates. Their difference is a scalar correction, with derivatives of both
support functions included. No excluded electronic observation enters a patch.
"""
from dataclasses import dataclass, replace
from functools import cached_property
import hashlib
import json
import numpy as np
from scipy.interpolate import BPoly, PchipInterpolator
from .capture_pes import BOHR_ANGSTROM
from .capture_pair_field import PairResidualInteraction


def acquired_knot_radial_grid(lo, hi, transition_width, acquired_radii):
    """Retain the 257 analytic samples and impose acquired restriction knots.

    Numerically coincident samples use the acquired radius exactly, avoiding
    singular spline intervals while preserving each acquired constraint.
    """
    acquired = np.asarray(acquired_radii, float)
    if (not np.isfinite([lo, hi, transition_width]).all() or hi <= lo
            or transition_width <= 0 or acquired.ndim != 1 or not acquired.size
            or not np.isfinite(acquired).all() or np.any(acquired <= 0)):
        raise ValueError('finite ordered radial interval and acquired knots required')
    tol = 32*np.finfo(float).eps*max(1., abs(lo), abs(hi))
    if np.any(acquired < lo-tol) or np.any(acquired > hi+tol):
        raise ValueError('acquired knots must lie in the acquired interval')
    base = np.linspace(lo-transition_width, hi+transition_width, 257)
    keep = np.min(abs(base[:, None]-acquired[None]), axis=1) > tol
    return np.unique(np.r_[base[keep], acquired])


def body_pose(x, frame_atoms, partner_atoms):
    x = np.asarray(x)
    o, a, p = frame_atoms
    def unit(v):
        return v/np.sqrt(np.sum(v*v, axis=1))[:, None]
    u = unit(x[:, a]-x[:, o]); v = x[:, p]-x[:, o]
    v = unit(v-u*np.sum(v*u, axis=1)[:, None])
    axes = np.stack((u, v, np.cross(u, v)), axis=1)
    position = np.einsum('nki,ni->nk', axes, x[:, partner_atoms[0]]-x[:, o])
    if len(partner_atoms) == 1:
        return position
    direction = unit(x[:, partner_atoms[1]]-x[:, partner_atoms[0]])
    return np.c_[position, np.einsum('nki,ni->nk', axes, direction)]


def chart_jets(chart, xyz):
    x = np.asarray(xyz, float); value = chart.features(x)
    jac = np.empty((len(x), x.shape[1]*3, value.shape[1]))
    for i in range(x.shape[1]*3):
        moved = x.astype(complex); moved.reshape(len(x), -1)[:, i] += 1e-25j
        jac[:, i] = chart.features(moved).imag/1e-25*BOHR_ANGSTROM
    return value, jac


@dataclass
class ScanChart:
    frame_atoms: tuple
    partner_atoms: tuple
    origin: np.ndarray
    position_axes: np.ndarray
    direction: np.ndarray
    direction_axes: np.ndarray
    reflection: tuple = (1., 1., 1.)

    def features(self, xyz):
        pose = body_pose(xyz, self.frame_atoms, self.partner_atoms)
        signs = np.asarray(self.reflection)
        r = pose[:, :3]*signs-self.origin
        radius = np.sqrt(np.sum(r*r, axis=1))
        translation = (r/radius[:, None]-self.position_axes[:, 0])@self.position_axes[:, 1:]
        if len(self.partner_atoms) == 1:
            return np.c_[radius, translation]
        orientation = (pose[:, 3:]*signs-self.direction)@self.direction_axes
        return np.c_[radius, translation, orientation]

    def jets(self, xyz):
        return chart_jets(self, xyz)

    def to_dict(self):
        return dict(frame_atoms=list(self.frame_atoms), partner_atoms=list(self.partner_atoms),
            origin=np.asarray(self.origin).tolist(), position_axes=np.asarray(self.position_axes).tolist(),
            direction=np.asarray(self.direction).tolist(), direction_axes=np.asarray(self.direction_axes).tolist(),
            reflection=list(self.reflection))

    @classmethod
    def from_dict(cls, record):
        return cls(tuple(record['frame_atoms']), tuple(record['partner_atoms']),
            *(np.asarray(record[k], float) for k in ('origin', 'position_axes', 'direction', 'direction_axes')),
            tuple(record['reflection']))


class ScanCurve:
    """C2 inverse-radius Hermite energy with a linear angular response."""
    def __init__(self, radii, energies, radial, angular, *, coordinate='inverse', curvature='pchip', angular_interpolation='monotone-c2'):
        r, e, g, c = (np.asarray(v, float) for v in (radii, energies, radial, angular))
        if (r.ndim != 1 or len(r) < 3 or np.any(r <= 0) or np.any(np.diff(r) <= 0)
                or e.shape != r.shape or g.shape != r.shape or c.ndim != 2 or len(c) != len(r)
                or coordinate not in ('inverse', 'R') or curvature not in ('pchip', 'minimum-jerk')
                or angular_interpolation not in ('quadratic', 'monotone-c2')
                or not all(np.isfinite(v).all() for v in (r, e, g, c))):
            raise ValueError('ordered finite acquired radial jets required')
        self.record = dict(radii=r.tolist(), energies=e.tolist(), radial=g.tolist(), angular=c.tolist(),
            coordinate=coordinate, curvature=curvature, angular_interpolation=angular_interpolation)
        self.coordinate = coordinate
        order = np.arange(len(r)-1, -1, -1) if coordinate == 'inverse' else np.arange(len(r))
        t = (1/r if coordinate == 'inverse' else r)[order]
        e, g, c = e[order], (-r*r*g if coordinate == 'inverse' else g)[order], c[order]
        h = PchipInterpolator(t, g).derivative()(t)
        if curvature == 'minimum-jerk':
            # Natural C2 quintic Hermite spline: minimize the integral of the
            # squared third derivative while preserving every E and E'.
            nodes, weights = np.polynomial.legendre.leggauss(5)
            widths = np.diff(t)
            query = ((t[:-1]+t[1:])[:, None]/2+widths[:, None]*nodes/2).ravel()
            quadrature = (widths[:, None]*weights/2).ravel()
            base = BPoly.from_derivatives(t, [[v, d, 0.] for v, d in zip(e, g)]).derivative(3)(query)
            columns = []
            for i in range(len(t)):
                unit = np.eye(len(t))[i]
                columns.append(BPoly.from_derivatives(t, [[0., 0., v] for v in unit]).derivative(3)(query))
            matrix = np.column_stack(columns)
            gram = matrix.T@(quadrature[:, None]*matrix)
            h = np.linalg.solve(gram, -matrix.T@(quadrature*base))
        self.energy = BPoly.from_derivatives(t, [[v, d, dd] for v, d, dd in zip(e, g, h)])
        if angular_interpolation == 'quadratic':
            terms = []
            for i in range(len(t)):
                near = np.argsort(abs(t-t[i]), kind='stable')[:3]; delta = t[near]-t[i]
                fit = np.linalg.lstsq(np.c_[np.ones(3), delta, delta**2], c[near], rcond=1e-12)[0]
                terms.append([c[i], fit[1], 2*fit[2]])
        else:
            # Component-wise monotone C2 quintic response. Its Bezier control
            # points stay ordered within every monotone interval, preventing a
            # remote angular-response change from overshooting a nearby interval.
            slopes = PchipInterpolator(t, c).derivative()(t)
            secants = np.diff(c, axis=0)/np.diff(t)[:, None]
            cap = np.empty_like(c)
            cap[0] = 1.25*abs(secants[0]); cap[-1] = 1.25*abs(secants[-1])
            cap[1:-1] = 1.25*np.minimum(abs(secants[:-1]), abs(secants[1:]))
            slopes = np.sign(slopes)*np.minimum(abs(slopes), cap)
            terms = [[value, slope, np.zeros_like(value)] for value, slope in zip(c, slopes)]
        self.angular = BPoly.from_derivatives(t, terms)

    def jets(self, q):
        r, z = q[:, 0], q[:, 1:]; t = 1/r if self.coordinate == 'inverse' else r
        c = self.angular(t); dc = self.angular.derivative()(t)
        value = self.energy(t)+np.sum(c*z, axis=1)
        radial = (self.energy.derivative()(t)+np.sum(dc*z, axis=1))
        if self.coordinate == 'inverse': radial = -radial/r**2
        return value, np.c_[radial, c]

    def to_dict(self):
        return self.record.copy()

    @classmethod
    def from_dict(cls, record):
        return cls(*(record[k] for k in ('radii', 'energies', 'radial', 'angular')),
            coordinate=record.get('coordinate', 'inverse'), curvature=record.get('curvature', 'pchip'),
            angular_interpolation=record.get('angular_interpolation', 'quadratic'))


def quintic_c2_boundary(radius, width, derivatives, *, inner):
    """Continue a boundary jet to zero through the existing radial window."""
    zero = np.zeros_like(derivatives)
    if inner:
        return BPoly.from_derivatives([radius-width, radius], [zero, derivatives])
    return BPoly.from_derivatives([radius, radius+width], [derivatives, zero])


def _curve_coefficients_at_radius(curve, radius):
    """Return value and two radial derivatives of the scalar and angular coefficients."""
    inverse = curve.coordinate == 'inverse'
    coordinate = 1/radius if inverse else radius
    first = -1/radius**2 if inverse else 1.
    second = 2/radius**3 if inverse else 0.
    value, slope, curvature = (
        np.r_[curve.energy.derivative(order)(coordinate), curve.angular.derivative(order)(coordinate)]
        for order in range(3)
    )
    return np.stack((value, first*slope, first**2*curvature+second*slope))


@dataclass
class ScanPatch:
    chart: ScanChart
    electronic: ScanCurve
    parent: ScanCurve
    support: float
    transition_width: float
    training_indices: tuple
    multiplicity_weight: float = 1.
    radial_continuation: str = 'native-taper'

    def __post_init__(self):
        if self.radial_continuation not in ('native-taper', 'quintic-c2'):
            raise ValueError('unsupported compact scan radial continuation')
        if (not np.isfinite(self.support) or not np.isfinite(self.transition_width)
                or min(self.support, self.transition_width, self.multiplicity_weight) <= 0):
            raise ValueError('finite positive compact support required')

    @cached_property
    def exterior_residual_polynomials(self):
        lo, hi = self.electronic.record['radii'][0], self.electronic.record['radii'][-1]
        return tuple(quintic_c2_boundary(radius, self.transition_width,
                    _curve_coefficients_at_radius(self.electronic, radius)
                    - _curve_coefficients_at_radius(self.parent, radius), inner=inner)
                     for radius, inner in ((lo, True), (hi, False)))

    def correction(self, q):
        n, d = q.shape; value = np.zeros(n); grad = np.zeros((n, d))
        lo, hi = self.electronic.record['radii'][0], self.electronic.record['radii'][-1]
        r, z = q[:, 0], q[:, 1:]
        t = np.linalg.norm(z, axis=1)/self.support
        active = (r > lo-self.transition_width)&(r < hi+self.transition_width)&(t < 1)
        if not active.any():
            return value, grad
        rr, zz, tt = r[active], z[active], t[active]
        wa = (1-tt)**4*(1+4*tt)
        dwa = -20*(1-tt[:, None])**3*zz/self.support**2
        if self.radial_continuation == 'quintic-c2':
            delta = np.empty(len(rr)); derivatives = np.empty((len(rr), d))
            core = (rr >= lo) & (rr <= hi)
            e, g = self.electronic.jets(q[active][core])
            pe, pg = self.parent.jets(q[active][core])
            delta[core], derivatives[core] = e-pe, g-pg
            for mask, polynomial in zip((rr < lo, rr > hi), self.exterior_residual_polynomials, strict=True):
                coefficients = polynomial(rr[mask])
                radial = polynomial.derivative()(rr[mask])
                delta[mask] = coefficients[:, 0]+np.sum(coefficients[:, 1:]*zz[mask], axis=1)
                derivatives[mask, 0] = radial[:, 0]+np.sum(radial[:, 1:]*zz[mask], axis=1)
                derivatives[mask, 1:] = coefficients[:, 1:]
            value[active] = self.multiplicity_weight*wa*delta
            grad[active] = self.multiplicity_weight*wa[:, None]*derivatives
            grad[active, 1:] += self.multiplicity_weight*delta[:, None]*dwa
            return value, grad
        outside = np.maximum(lo-rr, rr-hi); s = np.maximum(outside, 0)/self.transition_width
        wr = 1-10*s**3+15*s**4-6*s**5
        dwr = (-30*s**2+60*s**3-30*s**4)*np.where(rr < lo, -1., 1.)/self.transition_width
        e, g = self.electronic.jets(q[active]); pe, pg = self.parent.jets(q[active])
        delta = e-pe; w = wa*wr*self.multiplicity_weight
        dw = np.c_[wa*dwr, wr[:, None]*dwa]*self.multiplicity_weight
        value[active] = w*delta
        grad[active] = w[:, None]*(g-pg)+delta[:, None]*dw
        return value, grad

    def to_dict(self):
        record = dict(chart=self.chart.to_dict(), electronic=self.electronic.to_dict(), parent=self.parent.to_dict(),
            support=self.support, transition_width=self.transition_width,
            training_indices=list(self.training_indices), multiplicity_weight=self.multiplicity_weight)
        if self.radial_continuation != 'native-taper':
            record['radial_continuation'] = self.radial_continuation
        return record

    @classmethod
    def from_dict(cls, record):
        return cls(ScanChart.from_dict(record['chart']), ScanCurve.from_dict(record['electronic']),
            ScanCurve.from_dict(record['parent']), record['support'], record['transition_width'],
            tuple(record['training_indices']), record.get('multiplicity_weight', 1.),
            record.get('radial_continuation', 'native-taper'))


@dataclass(frozen=True)
class OverlapRepulsion:
    """Positive pair wall with a zero second-order jet at the overlap limit."""

    cutoff_angstrom: float
    width_angstrom: float
    scale_hartree: float

    def __post_init__(self):
        values = (self.cutoff_angstrom, self.width_angstrom, self.scale_hartree)
        if not np.all(np.isfinite(values)) or min(values) <= 0.:
            raise ValueError('positive finite overlap-wall parameters required')

    def penetrations(self, xyz, pairs):
        left, right = np.asarray(pairs).T
        delta = xyz[:, left]-xyz[:, right]
        squared = np.sum(delta**2, axis=-1)
        denominator = self.cutoff_angstrom*self.width_angstrom
        penetration = np.maximum(0., .5*(self.cutoff_angstrom**2-squared)/denominator)
        return left, right, delta, penetration

    def values(self, xyz, pairs):
        _, _, _, penetration = self.penetrations(xyz, pairs)
        return self.scale_hartree*np.sum(penetration**3, axis=1)

    def jets(self, xyz, pairs):
        left, right, delta, penetration = self.penetrations(xyz, pairs)
        value = self.scale_hartree*np.sum(penetration**3, axis=1)
        derivative = -3*self.scale_hartree*BOHR_ANGSTROM/(self.cutoff_angstrom*self.width_angstrom)
        pair_gradient = derivative*penetration[..., None]**2*delta
        gradient = np.zeros_like(xyz)
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            gradient[:, a] += pair_gradient[:, i]
            gradient[:, b] -= pair_gradient[:, i]
        return value, gradient


@dataclass
class ScanCompletedPairInteraction:
    parent: PairResidualInteraction
    patches: tuple
    overlap_repulsion: OverlapRepulsion | None = None

    def __call__(self, xyz):
        xyz = np.asarray(xyz, float); value = self.parent(xyz)
        for patch in self.patches:
            value += patch.correction(patch.chart.features(xyz))[0]
        if self.overlap_repulsion is not None:
            value += self.overlap_repulsion.values(xyz, self.parent.chart.pairs)
        return value

    def cartesian_energy_gradient(self, xyz):
        xyz = np.asarray(xyz, float); e, g = self.parent.cartesian_energy_gradient(xyz)
        for patch in self.patches:
            q, jac = patch.chart.jets(xyz[None]); de, dg = patch.correction(q)
            e += de[0]; g += (jac[0]@dg[0]).reshape(xyz.shape)
        if self.overlap_repulsion is not None:
            de, dg = self.overlap_repulsion.jets(xyz[None], self.parent.chart.pairs)
            e += de[0]
            g += dg[0]
        return float(e), g

    def predict_jets(self, xyz, frames):
        xyz = np.asarray(xyz, float); prediction = self.parent.predict_jets(xyz, frames)
        for patch in self.patches:
            q, jac = patch.chart.jets(xyz); e, g = patch.correction(q)
            prediction[:, 0] += e
            prediction[:, 1:] += np.einsum('nka,nap,np->nk', frames, jac, g)
        if self.overlap_repulsion is not None:
            energy, gradient = self.overlap_repulsion.jets(xyz, self.parent.chart.pairs)
            prediction[:, 0] += energy
            prediction[:, 1:] += np.einsum('nka,na->nk', frames, gradient.reshape(len(xyz), -1))
        return prediction

    def to_dict(self):
        record = dict(schema='matrix.bane.scan_completed_pair.v1', parent=self.parent.to_dict(),
                      patches=[p.to_dict() for p in self.patches])
        if self.overlap_repulsion is not None:
            record['overlap_repulsion'] = dict(cutoff_angstrom=self.overlap_repulsion.cutoff_angstrom,
                                              width_angstrom=self.overlap_repulsion.width_angstrom,
                                              scale_hartree=self.overlap_repulsion.scale_hartree)
        return record

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.bane.scan_completed_pair.v1':
            raise ValueError('unsupported scan-completed interaction')
        guard = record.get('overlap_repulsion')
        return cls(PairResidualInteraction.from_dict(record['parent']),
                   tuple(ScanPatch.from_dict(p) for p in record['patches']),
                   OverlapRepulsion(**guard) if guard is not None else None)

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()


def extend_scan_patch_supports(field, geometries_angstrom):
    """Cover given geometries with the existing compact scan patches.

    Use the established half-support geometric covering rule. One common
    factor enlarges angular supports and radial transition widths, putting
    every geometry inside at least one patch at normalized distance <= 1/2
    in both coordinates. No energy, force, coefficient or curve is changed.
    Covering a geometry does not qualify the potential there.
    """
    xyz = np.asarray(geometries_angstrom, float)
    if (xyz.ndim != 3 or xyz.shape[2] != 3 or not len(xyz)
            or not np.isfinite(xyz).all() or not field.patches):
        raise ValueError('finite nonempty geometries and scan patches required')
    angular, radial = [], []
    for patch in field.patches:
        q = patch.chart.features(xyz)
        if not np.isfinite(q).all() or np.any(q[:, 0] <= 0):
            raise ValueError('finite positive scan radii required')
        lo, hi = patch.electronic.record['radii'][0], patch.electronic.record['radii'][-1]
        angular.append(np.linalg.norm(q[:, 1:], axis=1)/patch.support)
        radial.append(np.maximum(np.maximum(lo-q[:, 0], q[:, 0]-hi), 0.)/patch.transition_width)
    joint = np.maximum(np.asarray(angular).T, np.asarray(radial).T)
    nearest = joint.min(1)
    factor = max(1., 2*float(nearest.max()))
    result = ScanCompletedPairInteraction(field.parent, tuple(
        replace(patch, support=patch.support*factor,
                transition_width=patch.transition_width*factor)
        for patch in field.patches))
    report = dict(width_factor=factor, previous_nearest_joint_ratio=nearest.tolist(),
        extended_nearest_joint_ratio=(nearest/factor).tolist(),
        previous_active_patch_count=(joint < 1).sum(1).tolist(),
        extended_active_patch_count=(joint/factor < 1).sum(1).tolist(),
        geometry_only=True, parent_changed=False, curves_changed=False,
        coefficients_changed=False, partition_changed=False)
    return result, report
