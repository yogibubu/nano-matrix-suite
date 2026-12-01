"""Positive, compact angular repulsion from explicit shape inequalities.

Constraint geometries are evaluations of a fitted field, never electronic
observations. Compact supports avoid the retained descriptor set, preserving
its values and derivatives exactly. No evaluated energy is clipped.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


class ProtectedGapCompletion:
    """One positive coefficient on a product of reference-preserving gaps.

    Each block has supplied invariant coordinates and protected centers. The
    product is positive away from their union, with at least fourth-order zeros on it.
    A nonnegative amplitude, supplied by the geometry owner, sets radial
    support. This avoids leaving angular holes between compact basis centers.
    """

    def __init__(self, groups, coefficient, *, aggregation='harmonic-2', gap_power=2):
        if not groups or not np.isfinite(coefficient) or coefficient < 0:
            raise ValueError('protected coordinate blocks and nonnegative coefficient required')
        if aggregation not in ('product','harmonic-2'):
            raise ValueError('unsupported protected-gap aggregation')
        self.aggregation = aggregation
        if not isinstance(gap_power,int) or gap_power<2:
            raise ValueError('reference-preserving gap power must be an integer at least two')
        self.gap_power=gap_power
        self.groups = []
        for block in groups:
            ids = np.asarray(block['indices'])
            centers = np.asarray(block['centers'], float)
            length = np.broadcast_to(np.asarray(block['length'], float), (len(ids),)).copy()
            if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids)
                    or len(set(ids)) != len(ids) or np.any(ids < 0)
                    or centers.ndim != 2 or not len(centers) or centers.shape[1] != len(ids)
                    or np.any(length <= 0) or not np.all(np.isfinite(length))
                    or not np.all(np.isfinite(centers))):
                raise ValueError('finite protected centers, distinct indices and positive block metric required')
            self.groups.append((ids.copy(),centers.copy(),length))
        self.coefficient = float(coefficient)

    def basis_values(self, descriptors, protection_amplitudes=None):
        z = np.asarray(descriptors, float)
        if (z.ndim != 2 or not np.all(np.isfinite(z))
                or any(max(ids) >= z.shape[1] for ids,_,_ in self.groups)):
            raise ValueError('finite compatible invariant descriptors required')
        if protection_amplitudes is None:
            protection_amplitudes = np.ones((len(z),len(self.groups)))
        protection_amplitudes = np.asarray(protection_amplitudes,float)
        if (protection_amplitudes.shape != (len(z),len(self.groups))
                or not np.all(np.isfinite(protection_amplitudes))
                or np.any(protection_amplitudes<0) or np.any(protection_amplitudes>1)):
            raise ValueError('one probability of reference protection per coordinate block required')
        value = np.ones(len(z))
        for block,(ids,centers,length) in enumerate(self.groups):
            squared = np.sum(((z[:, None, ids]-centers[None])/length)**2, axis=2)
            gaps=(-np.expm1(-squared))**self.gap_power
            if self.aggregation == 'product':
                combined=np.prod(gaps,axis=1)
            else:
                # Normalized harmonic mean: all distant gaps tend to one.
                # Scaling by the smallest gap avoids inverse singularities.
                # The minimum cancels algebraically; it introduces no corner.
                minimum=np.min(gaps,axis=1)
                ratio=np.divide(minimum[:,None],gaps,out=np.zeros_like(gaps),where=gaps>0)
                denominator=np.sqrt(np.mean(ratio**2,axis=1))
                combined=np.divide(minimum,denominator,out=np.zeros_like(minimum),where=denominator>0)
            probability=protection_amplitudes[:,block]
            value *= 1-probability+probability*combined
        return value

    def energy_values(self, descriptors, amplitude, protection_amplitudes=None):
        a = np.asarray(amplitude, float)
        basis = self.basis_values(descriptors, protection_amplitudes)
        if a.shape != basis.shape or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError('finite matching nonnegative amplitudes required')
        return self.coefficient*a*basis

    def to_dict(self):
        return dict(schema='matrix.architect.protected_gap_completion.v3', aggregation=self.aggregation, gap_power=self.gap_power,
            groups=[dict(indices=i.tolist(),centers=c.tolist(),length=l.tolist())
                    for i,c,l in self.groups], coefficient=self.coefficient)

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') not in ('matrix.architect.protected_gap_completion.v1','matrix.architect.protected_gap_completion.v2','matrix.architect.protected_gap_completion.v3'):
            raise ValueError('unsupported protected gap completion')
        aggregation='product' if record['schema'].endswith('.v1') else record['aggregation']
        return cls(record['groups'], record['coefficient'],aggregation=aggregation,gap_power=record.get('gap_power',2))


class ProtectedContactWall:
    """Positive short-range repulsion with fourth-order zeros at retained poses.

    Unlike compact angular bumps, the product is positive at every other pose.
    A supplied C4 radial support makes it exactly zero in the outer field.
    Its coefficient is fitted to explicit shape inequalities, never to an
    excluded electronic observation. The scalar energy is not clipped.
    """

    def __init__(self, centers, width, coefficient, inner_radius, outer_radius):
        centers = np.array(centers, float, copy=True)
        if (centers.ndim != 2 or not len(centers) or not centers.shape[1]
                or not np.all(np.isfinite(centers))
                or not all(np.isfinite(v) for v in (width, coefficient, inner_radius, outer_radius))
                or width <= 0 or coefficient < 0 or not 0 < inner_radius < outer_radius):
            raise ValueError('finite retained poses, positive width, nonnegative coefficient and radial support required')
        self.centers = centers
        self.centers.flags.writeable = False
        self.width, self.coefficient = float(width), float(coefficient)
        self.inner_radius, self.outer_radius = float(inner_radius), float(outer_radius)

    def basis_values(self, poses, radii):
        z, r = np.asarray(poses, float), np.asarray(radii, float)
        if (z.ndim != 2 or z.shape[1] != self.centers.shape[1] or r.shape != (len(z),)
                or not np.all(np.isfinite(z)) or not np.all(np.isfinite(r)) or np.any(r <= 0)):
            raise ValueError('finite matching poses and positive contact distances required')
        squared = np.sum((z[:, None]-self.centers[None])**2, axis=2)/self.width**2
        gap = np.prod((-np.expm1(-squared))**2, axis=1)
        t = np.clip((r-self.inner_radius)/(self.outer_radius-self.inner_radius), 0., 1.)
        radial = ((1-t)**5*(1+t*(5+t*(15+t*(35+70*t))))).clip(0.,1.)
        return radial*gap

    def energy_values(self, poses, radii):
        return self.coefficient*self.basis_values(poses, radii)

    def to_dict(self):
        return dict(schema='matrix.architect.protected_contact_wall.v1',
            centers=self.centers.tolist(), width=self.width, coefficient=self.coefficient,
            inner_radius=self.inner_radius, outer_radius=self.outer_radius)

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != 'matrix.architect.protected_contact_wall.v1':
            raise ValueError('unsupported protected contact wall')
        return cls(*(record[k] for k in ('centers','width','coefficient','inner_radius','outer_radius')))


class CompactPositiveCompletion:
    """Nonnegative C2 angular basis with an externally supplied radial factor.

    A nonnegative amplitude decaying as R**-12 preserves a preceding C6 tail.
    Symmetry and rigid-motion invariance follow from the supplied descriptors;
    this owner does not infer chemical frames or attachment sites.
    """

    def __init__(self, centers, radii, coefficients, *, length):
        z, r, c = (np.array(a, float, copy=True) for a in (centers, radii, coefficients))
        if (z.ndim != 2 or not z.shape[1] or r.shape != (len(z),)
                or c.shape != r.shape or np.any(r <= 0) or np.any(c < 0)
                or not all(np.all(np.isfinite(a)) for a in (z, r, c))):
            raise ValueError("finite centers, positive radii and nonnegative coefficients required")
        ell = np.broadcast_to(np.asarray(length, float), (z.shape[1],)).copy()
        if not np.all(np.isfinite(ell)) or np.any(ell <= 0):
            raise ValueError("positive finite descriptor metric required")
        self.centers, self.radii, self.coefficients, self.length = z, r, c, ell
        self._normalized = z / ell
        for a in (z, r, c, ell, self._normalized):
            a.flags.writeable = False

    def _edges(self, descriptors):
        z = np.asarray(descriptors, float)
        if z.ndim != 2 or z.shape[1] != self.centers.shape[1] or not np.all(np.isfinite(z)):
            raise ValueError("finite matching descriptors required")
        row, col = [], []
        tree = cKDTree(z / self.length)
        for j, (center, radius) in enumerate(zip(self._normalized, self.radii)):
            ids = tree.query_ball_point(center, radius)
            row.extend(ids)
            col.extend([j] * len(ids))
        row, col = np.asarray(row, int), np.asarray(col, int)
        delta = z[row] - self.centers[col]
        radius = np.linalg.norm(delta / self.length, axis=1) / self.radii[col]
        keep = radius < 1.
        return z, row[keep], col[keep], delta[keep], radius[keep]

    def design(self, descriptors):
        z, row, col, _, radius = self._edges(descriptors)
        value = (1-radius)**4 * (1+4*radius)
        return csr_matrix((value, (row, col)), shape=(len(z), len(self.centers)))

    def energy_values(self, descriptors, amplitude):
        a = np.asarray(amplitude, float)
        matrix = self.design(descriptors)
        if a.shape != (matrix.shape[0],) or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError("finite nonnegative radial amplitudes required")
        return a * (matrix @ self.coefficients)

    def directional_jets(self, descriptors, derivatives, amplitude, amplitude_derivatives):
        z, row, col, delta, radius = self._edges(descriptors)
        dz, a, da = map(np.asarray, (derivatives, amplitude, amplitude_derivatives))
        if (dz.ndim != 3 or dz.shape[0] != len(z) or dz.shape[2] != z.shape[1]
                or a.shape != (len(z),) or da.shape != dz.shape[:2]
                or np.any(a < 0) or not all(np.all(np.isfinite(v)) for v in (dz, a, da))):
            raise ValueError("matching finite descriptor and nonnegative-amplitude jets required")
        weight = self.coefficients[col] * (1-radius)**4 * (1+4*radius)
        gradient = (-20*self.coefficients[col]*(1-radius)**3)[:, None] * delta
        gradient /= (self.length[None]**2 * self.radii[col, None]**2)
        e, g = np.zeros(len(z)), np.zeros(dz.shape[:2])
        np.add.at(e, row, weight)
        np.add.at(g, row, np.einsum("np,nkp->nk", gradient, dz[row]))
        return np.c_[a*e, a[:, None]*g + da*e[:, None]]

    def to_dict(self):
        return dict(schema="matrix.architect.compact_positive_completion.v1",
            centers=self.centers.tolist(), radii=self.radii.tolist(),
            coefficients=self.coefficients.tolist(), length=self.length.tolist())

    @classmethod
    def from_dict(cls, record):
        if record.get("schema") != "matrix.architect.compact_positive_completion.v1":
            raise ValueError("unsupported positive completion")
        return cls(record["centers"], record["radii"], record["coefficients"], length=record["length"])


def fit_positive_completion(descriptors, amplitude, base_energy, lower_bounds, *,
        protected_descriptors, length, previous=None, radius_fraction=.9,
        maximum_added=128, time_limit_seconds=60.):
    """Extend a positive angular basis using field-shape constraints only.

    All bounds are explicit priors. No excluded electronic value, derivative,
    or rate is accepted by this API. A separate independent field assessment
    is required: finite constraint satisfaction is not global qualification.
    """
    z, a, e, lower, protected = map(np.asarray,
        (descriptors, amplitude, base_energy, lower_bounds, protected_descriptors))
    if z.ndim != 2 or not len(z) or not z.shape[1]:
        raise ValueError("finite compatible shape descriptors required")
    ell = np.broadcast_to(np.asarray(length, float), (z.shape[1],))
    if (z.ndim != 2 or not z.shape[1] or a.shape != (len(z),)
            or e.shape != a.shape or lower.shape != a.shape or np.any(a < 0)
            or protected.ndim != 2 or protected.shape[1] != z.shape[1] or not len(protected)
            or not 0 < radius_fraction < 1 or not isinstance(maximum_added, int)
            or maximum_added < 1 or not np.isfinite(time_limit_seconds) or time_limit_seconds <= 0
            or np.any(ell <= 0) or not all(np.all(np.isfinite(v)) for v in (z, a, e, lower, protected, ell))):
        raise ValueError("finite compatible shape constraints, protected descriptors and bounds required")
    if previous is not None and (previous.centers.shape[1] != z.shape[1]
            or not np.array_equal(previous.length, ell)):
        raise ValueError("cannot change the descriptor metric during completion")
    if previous is not None and np.any(previous.energy_values(protected,np.ones(len(protected)))>0):
        raise ValueError("previous repulsion conflicts with a protected descriptor")
    centers = [] if previous is None else list(previous.centers)
    radii = [] if previous is None else list(previous.radii)
    current = e if previous is None else e + previous.energy_values(z, a)
    bad = np.flatnonzero(current < lower)
    if np.any(a[bad] == 0):
        raise ValueError("a zero radial amplitude cannot satisfy a positive completion bound")
    protected_tree = cKDTree(protected / ell)
    covered = np.zeros(len(bad), bool)
    for j in np.argsort(current[bad]-lower[bad]):
        if covered[j]:
            continue
        center = z[bad[j]]
        radius = radius_fraction * protected_tree.query(center / ell)[0]
        if radius <= np.finfo(float).eps:
            raise ValueError("shape constraint conflicts with a protected descriptor")
        centers.append(center.copy())
        radii.append(radius)
        covered |= np.linalg.norm((z[bad]-center)/ell, axis=1) < .55*radius
        if len(centers) - (0 if previous is None else len(previous.centers)) >= maximum_added:
            break
    blank = CompactPositiveCompletion(np.asarray(centers).reshape(-1,z.shape[1]),
        radii, np.zeros(len(centers)), length=ell)
    if not len(centers):
        return blank, dict(constraint_pass=True, minimum_margin=float(np.min(e-lower)),
                           electronic_observations_added=0)
    matrix = blank.design(z).multiply(a[:, None]).tocsr()
    target = np.maximum(lower-e, 0.)
    # Positivity proves all other rows already satisfy their lower bound.
    # Retain only the nontrivial inequalities in the sparse LP.
    needed = target > 0
    # Refinement must not undo repulsion already established between sampled
    # geometries. Keeping previous coefficients as lower bounds makes every
    # extension pointwise nondecreasing, including outside the constraint set.
    coefficient_floor = np.zeros(len(centers))
    if previous is not None:
        coefficient_floor[:len(previous.centers)] = previous.coefficients
    solution = linprog(np.ones(len(centers)), A_ub=-matrix[needed], b_ub=-target[needed],
        bounds=list(zip(coefficient_floor, np.full(len(centers),np.inf))),
        method="highs", options=dict(time_limit=time_limit_seconds,
            primal_feasibility_tolerance=1e-9))
    if not solution.success:
        raise RuntimeError("positive completion constraints are not solved: " + solution.message)
    model = CompactPositiveCompletion(blank.centers, blank.radii, solution.x, length=ell)
    margin = e + matrix @ solution.x - lower
    return model, dict(constraint_pass=bool(np.min(margin) >= -1e-9),
        minimum_margin=float(np.min(margin)), active_terms=int(np.sum(solution.x > 0)),
        protected_values_unchanged=bool(model.design(protected).nnz == 0),
        previous_repulsion_preserved=True,
        electronic_observations_added=0, physical_field_qualified=False)


class ForceCompatibleLowerEnvelope:
    """Local relaxation allowance for an explicit extrapolation-energy prior.

    This is a numerical regularizer, not an ab initio lower bound. A retained
    attractive observation with a nonzero force must allow a first-order energy
    decrease in its immediate neighborhood. A local neighborhood contains at least one more distinct retained
    configuration than the number of observed tangent directions; half its
    radius restricts that allowance to observed local chemistry. Excluded configurations and their values are never inputs.
    """
    def __init__(self, centers, energies, covectors, lengths, radii, floor, tolerance):
        self.centers=np.asarray(centers,float)
        self.energies=np.asarray(energies,float)
        self.covectors=np.asarray(covectors,float)
        self.lengths=np.asarray(lengths,float)
        self.radii=np.asarray(radii,float)
        self.floor=float(floor)
        self.tolerance=float(tolerance)
        self.smoothing_width=None
        n,p=self.centers.shape
        if (self.energies.shape!=(n,) or self.covectors.shape!=(n,p)
                or self.lengths.shape!=(p,) or self.radii.shape!=(n,)
                or np.any(self.lengths<=0) or np.any(self.radii<=0)
                or not all(np.all(np.isfinite(v))for v in (self.centers,self.energies,self.covectors,self.lengths,self.radii,self.floor,self.tolerance))
                or self.tolerance<=0):
            raise ValueError('finite retained jets, positive scales and tolerance required')

    @classmethod
    def from_retained_jets(cls, descriptors, derivatives, observations, length, *, tolerance=1e-4):
        z,dz,y=map(lambda a:np.asarray(a,float),(descriptors,derivatives,observations))
        ell=np.asarray(length,float)
        if ell.shape!=(z.shape[1],) or dz.shape!=(len(z),y.shape[1]-1,z.shape[1]):
            raise ValueError('one shared invariant metric and compatible retained jets required')
        distance=np.linalg.norm((z[:,None]-z[None])/ell,axis=-1)
        distance[distance<1e-7]=np.inf
        neighbor_count=min(dz.shape[1]+1,len(z)-1)
        radius=.5*np.sort(distance,axis=1)[:,neighbor_count-1]
        covectors=np.stack([np.linalg.lstsq(j/ell,g,rcond=1e-10)[0]for j,g in zip(dz,y[:,1:])])
        attractive=y[:,0]<0
        return cls(z[attractive],y[attractive,0],covectors[attractive],ell,radius[attractive],y[:,0].min()-tolerance,tolerance)

    def values(self, descriptors):
        if self.smoothing_width is not None:
            return self.smooth_values(descriptors,self.smoothing_width)
        z=np.asarray(descriptors,float)
        if not len(self.centers):return np.full(len(z),self.floor)
        delta=(z[:,None]-self.centers[None])/self.lengths
        t=np.sum(delta**2,axis=-1)/self.radii**2
        t=t.clip(0.,1.)
        weight=(1-t)**5*(1+t*(5+t*(15+t*(35+70*t))))
        tangent=self.energies[None]-self.tolerance+np.einsum('nip,ip->ni',delta,self.covectors)
        allowance=weight*np.minimum(tangent-self.floor,0.)
        return self.floor+np.min(allowance,axis=1)

    def smooth_values(self, descriptors, width):
        """C4 conservative reference for a scalar deficit correction.

        Summing smooth negative allowances is no higher than the original
        minimum envelope. This is an extrapolation prior, not electronic data.
        """
        if not np.isfinite(width) or width <= 0:
            raise ValueError('positive finite deficit smoothing width required')
        z = np.asarray(descriptors, float)
        if not len(self.centers):
            return np.full(len(z), self.floor)
        delta = (z[:, None] - self.centers[None]) / self.lengths
        t = np.clip(np.sum(delta**2, axis=-1) / self.radii**2, 0., 1.)
        weight = (1-t)**5 * (1+t*(5+t*(15+t*(35+70*t))))
        tangent = self.energies[None] - self.tolerance + np.einsum('nip,ip->ni', delta, self.covectors)
        allowance = width * np.logaddexp(0., (self.floor-tangent)/width)
        return self.floor - np.sum(weight * allowance, axis=1)

    def to_dict(self):
        return dict(schema='matrix.architect.force_compatible_shape_reference.v1',
                    centers=self.centers.tolist(),energies=self.energies.tolist(),
                    covectors=self.covectors.tolist(),lengths=self.lengths.tolist(),
                    radii=self.radii.tolist(),floor=self.floor,tolerance=self.tolerance,
                    smoothing_width=self.smoothing_width)

    @classmethod
    def from_dict(cls, record):
        if record.get('schema')!='matrix.architect.force_compatible_shape_reference.v1':
            raise ValueError('unsupported shape-reference model')
        result=cls(*(record[k]for k in ('centers','energies','covectors','lengths','radii','floor','tolerance')))
        width=record.get('smoothing_width')
        if width is not None and (not np.isfinite(width) or width<=0):
            raise ValueError('positive finite smoothing width required')
        result.smoothing_width=width
        return result
