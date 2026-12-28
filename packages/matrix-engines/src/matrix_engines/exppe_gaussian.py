"""Independent Exp-PE and variational Gaussian-charge interaction backend.

Exp-PE: Yang, Sun and Deng, JPCA (2020), doi:10.1021/acs.jpca.9b11222.
Widths are Cartesian Gaussian standard deviations in angstrom. All returned
energies/gradients use hartree and hartree/bohr. No force-field package,
parameter table, training surface or fitted charge model is imported.

This is an intermolecular model. Its charge-flow response conserves each
fragment charge; it is not a full induced-dipole polarizability model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import erf
from collections.abc import Mapping
import hashlib
import json

import numpy as np

from .potential import DerivativeOrder, PotentialCapabilities, PotentialEvaluation, PotentialSystem

BOHR_ANGSTROM = 0.529177210903
SCHEMA = 'matrix.engines.exppe_gaussian.v1'
try:
    from scipy.special import erf as _array_erf
except ImportError:
    _array_erf = np.vectorize(erf, otypes=[float])


def exppe_value_derivative(distance, epsilon, r_min, alpha):
    """Published undamped Exp-PE and its radial derivative, in input units."""
    r, eps, rm, a = np.broadcast_arrays(*map(np.asarray, (distance, epsilon, r_min, alpha)))
    if (not all(np.all(np.isfinite(v)) for v in (r, eps, rm, a))
            or np.any(r <= 0) or np.any(eps < 0) or np.any(rm <= 0) or np.any(a <= 4)):
        raise ValueError('finite positive distances/scales, epsilon >= 0 and alpha > 4 required')
    x = r / rm
    full = np.exp(a * (1-x)); half = np.exp(.5*a*(1-x))
    p = x**4 - 2*x**2 + 3
    value = eps*(full-p*half)
    derivative = eps/rm*(-a*full-(4*x**3-4*x-.5*a*p)*half)
    if not np.all(np.isfinite(value)) or not np.all(np.isfinite(derivative)):
        raise FloatingPointError('Exp-PE overflow')
    return value, derivative


def double_exponential_value_derivative(distance, epsilon, r_min, alpha, beta):
    """DEGAUSS double exponential; Huang et al., doi:10.1021/acs.jctc.6c01678."""
    r, eps, rm, a, b = np.broadcast_arrays(*map(np.asarray, (distance, epsilon, r_min, alpha, beta)))
    if (not all(np.all(np.isfinite(v)) for v in (r, eps, rm, a, b))
            or np.any(r <= 0) or np.any(eps < 0) or np.any(rm <= 0)
            or np.any(b <= 0) or np.any(a <= b)):
        raise ValueError('finite positive distances/scales and alpha > beta > 0 required')
    x = r/rm; first = np.exp(a*(1-x)); second = np.exp(b*(1-x))
    value = eps*(b*first-a*second)/(a-b)
    derivative = eps*a*b*(second-first)/((a-b)*rm)
    if not np.all(np.isfinite(value)) or not np.all(np.isfinite(derivative)):
        raise FloatingPointError('double-exponential overflow')
    return value, derivative


def gaussian_coulomb(distance_angstrom, sigma_left, sigma_right, *, derivative=True):
    """Return G(r) and, when requested, G'(r)/r in hartree/e**2 and hartree/(e**2 A**2).

    G = a0 erf(beta r)/r, beta = [2(sigma_i**2+sigma_j**2)]**(-1/2).
    The Taylor branch includes the coincident-centre limit without cancellation.
    """
    r, left, right = np.broadcast_arrays(*map(np.asarray, (distance_angstrom, sigma_left, sigma_right)))
    if (not all(np.all(np.isfinite(v)) for v in (r, left, right))
            or np.any(r < 0) or np.any(left <= 0) or np.any(right <= 0)):
        raise ValueError('finite nonnegative distance and positive Gaussian widths required')
    beta = 1/np.sqrt(2*(left**2+right**2)); t = beta*r
    value = np.empty(t.shape); derivative_over_r = np.empty(t.shape) if derivative else None
    small = t < 1e-3; z = t[small]**2
    prefactor = 2/np.sqrt(np.pi)*BOHR_ANGSTROM
    value[small] = prefactor*beta[small]*(1-z/3+z*z/10-z**3/42+z**4/216)
    if derivative:
        derivative_over_r[small] = prefactor*beta[small]**3*(-2/3+2*z/5-z*z/7+z**3/27)
    rr = r[~small]; tt = t[~small]; bb = beta[~small]
    # NumPy/stdlib only; optional SciPy is not required by the backend.
    error_function = _array_erf(tt)
    value[~small] = BOHR_ANGSTROM*error_function/rr
    if derivative:
        derivative_over_r[~small] = BOHR_ANGSTROM*(2/np.sqrt(np.pi)*bb*np.exp(-tt**2)-error_function/rr)/rr**2
    return value, derivative_over_r


def fragment_charge_basis(fragment_ids):
    """Orthonormal basis for charge changes with zero sum in every fragment."""
    ids = np.asarray(fragment_ids, int)
    constraint = np.array([ids == f for f in np.unique(ids)], float)
    _, singular, vh = np.linalg.svd(constraint, full_matrices=True)
    return vh[len(singular):].T.copy()


def site_weights_from_rigid_pivots(reference_angstrom, fragment_ids, pivots_angstrom, pivot_fragments):
    """Pull shared rigid-body pivots back to atoms, including off-plane sites.

    Pivots and Gaussian sites have one position, not independently fitted
    offsets. Changing this map changes the model identity and requires a new
    fit/qualification. A linear fragment cannot define an off-axis pivot.
    """
    x = np.asarray(reference_angstrom, float); ids = np.asarray(fragment_ids, int)
    points = np.asarray(pivots_angstrom, float); owners = np.asarray(pivot_fragments, int)
    if (x.ndim != 2 or x.shape[1] != 3 or ids.shape != (len(x),)
            or points.shape != (len(owners), 3) or not np.all(np.isfinite(x))
            or not np.all(np.isfinite(points))):
        raise ValueError('finite reference geometry and owned pivot positions required')
    weights = np.zeros((len(points), len(x)))
    for k, (point, owner) in enumerate(zip(points, owners, strict=True)):
        indices = np.flatnonzero(ids == owner)
        if not len(indices): raise ValueError('pivot fragment is unavailable')
        matrix = np.vstack((np.ones(len(indices)), x[indices].T))
        target = np.r_[1., point]
        row = np.linalg.lstsq(matrix, target, rcond=1e-12)[0]
        if not np.allclose(matrix@row, target, atol=1e-10, rtol=0):
            raise ValueError('pivot is outside the rigid fragment affine span')
        weights[k, indices] = row
    return weights


@dataclass
class ExpPEGaussianModel:
    atoms: tuple[str, ...]
    fragment_ids: np.ndarray
    charges_e: np.ndarray
    gaussian_sigma_angstrom: np.ndarray
    exppe_pairs: np.ndarray
    epsilon_hartree: np.ndarray
    r_min_angstrom: np.ndarray
    alpha: np.ndarray
    hardness_hartree: np.ndarray | None = None
    site_atom_weights: np.ndarray | None = None
    radial_form: str = 'exppe'
    beta: np.ndarray | None = None
    multiplicity: int = 1
    metadata: dict = field(default_factory=dict)
    radial_site_weights: np.ndarray | None = None
    attraction4_hartree: np.ndarray | None = None
    attraction6_hartree: np.ndarray | None = None
    attraction8_hartree: np.ndarray | None = None
    gaussian_attraction_beta_per_angstrom: float | None = None
    repulsion_reference_scale: float | None = None

    def __post_init__(self):
        self.atoms = tuple(self.atoms); n = len(self.atoms)
        raw_ids = np.asarray(self.fragment_ids)
        self.fragment_ids = np.asarray(raw_ids, int).copy()
        if (n < 2 or self.fragment_ids.shape != (n,) or not np.array_equal(raw_ids, self.fragment_ids)
                or set(self.fragment_ids.tolist()) != set(range(len(np.unique(self.fragment_ids))))
                or len(np.unique(self.fragment_ids)) < 2):
            raise ValueError('at least two contiguous molecular fragment identities required')
        if self.site_atom_weights is None:
            self.site_atom_weights = np.eye(n)
        else:
            self.site_atom_weights = np.asarray(self.site_atom_weights, float).copy()
        weights = self.site_atom_weights
        if (weights.ndim != 2 or weights.shape[1] != n or not len(weights)
                or not np.all(np.isfinite(weights)) or not np.allclose(weights.sum(1), 1., atol=1e-12, rtol=0)):
            raise ValueError('finite affine site weights summing to one required')
        site_ids = []
        for row in weights:
            owners = np.unique(self.fragment_ids[np.abs(row) > 0])
            if len(owners) != 1: raise ValueError('every charge site must belong to one fragment')
            site_ids.append(owners[0])
        self._site_fragment_ids = np.asarray(site_ids, int)
        if set(site_ids) != set(self.fragment_ids): raise ValueError('charge sites must cover every fragment')
        ns = len(weights)
        for name in ('charges_e', 'gaussian_sigma_angstrom'):
            v = np.asarray(getattr(self, name), float).copy()
            if v.shape != (ns,) or not np.all(np.isfinite(v)):
                raise ValueError('one finite charge and Gaussian width per site required')
            setattr(self, name, v)
        if np.any(self.gaussian_sigma_angstrom <= 0):
            raise ValueError('positive Gaussian widths required')
        original_pairs = np.asarray(self.exppe_pairs)
        self.exppe_pairs = np.asarray(original_pairs, int).reshape(-1, 3).copy()
        if original_pairs.size and not np.array_equal(original_pairs, self.exppe_pairs):
            raise ValueError('integer atom and group indices required')
        for name in ('epsilon_hartree', 'r_min_angstrom', 'alpha'):
            v = np.asarray(getattr(self, name), float).copy()
            if v.ndim != 1 or not np.all(np.isfinite(v)):
                raise ValueError('finite one-dimensional Exp-PE parameter groups required')
            setattr(self, name, v)
        g = len(self.epsilon_hartree)
        if (self.r_min_angstrom.shape != (g,) or self.alpha.shape != (g,)
                or np.any(self.epsilon_hartree < 0) or np.any(self.r_min_angstrom <= 0)
                or self.radial_form not in ('exppe', 'double-exponential', 'exp-4-6', 'exp-gaussian-powers')
                or np.any(self.alpha <= (4 if self.radial_form == 'exppe' else 0))):
            raise ValueError('physical Exp-PE parameters required')
        if self.radial_form == 'double-exponential':
            self.beta = np.asarray(self.beta, float).copy()
            if (self.beta.shape != (g,) or not np.all(np.isfinite(self.beta))
                    or np.any(self.beta <= 0) or np.any(self.beta >= self.alpha)):
                raise ValueError('double exponential requires alpha > beta > 0')
        elif self.beta is not None:
            raise ValueError('beta is only used by the double-exponential option')
        if self.radial_form in ('exp-4-6', 'exp-gaussian-powers'):
            names=('attraction4_hartree','attraction6_hartree')
            if self.radial_form == 'exp-gaussian-powers':names+=('attraction8_hartree',)
            for name in names:
                values=np.asarray(getattr(self,name),float).copy()
                if values.shape!=(g,) or not np.isfinite(values).all() or np.any(values<0):
                    raise ValueError('nonnegative exp/4/6 amplitudes required')
                setattr(self,name,values)
        elif self.attraction4_hartree is not None or self.attraction6_hartree is not None:
            raise ValueError('inverse-power amplitudes require exp-4-6 radial form')
        if self.radial_form == 'exp-gaussian-powers':
            value=self.gaussian_attraction_beta_per_angstrom
            if value is None or not np.isfinite(value) or value<=0:
                raise ValueError('positive Gaussian-attraction beta required')
            self.gaussian_attraction_beta_per_angstrom=float(value)
            k=1. if self.repulsion_reference_scale is None else self.repulsion_reference_scale
            if not np.isfinite(k) or not 0<k<=1:raise ValueError('repulsive reference scale must be in (0,1]')
            self.repulsion_reference_scale=float(k)
            if self.hardness_hartree is not None:
                raise ValueError('Gaussian powers use fixed charges; explicit charge response is forbidden')
        elif self.attraction8_hartree is not None or self.gaussian_attraction_beta_per_angstrom is not None or self.repulsion_reference_scale is not None:
            raise ValueError('Gaussian-power parameters require exp-gaussian-powers radial form')
        radial_ids = self.fragment_ids
        if self.radial_site_weights is not None:
            self.radial_site_weights = np.asarray(self.radial_site_weights, float).copy()
            rw = self.radial_site_weights
            if (rw.ndim != 2 or rw.shape[1] != n or not len(rw)
                    or not np.isfinite(rw).all()
                    or not np.allclose(rw.sum(1), 1., atol=1e-12, rtol=0)):
                raise ValueError('finite affine radial-site weights required')
            owners = [np.unique(self.fragment_ids[np.abs(row) > 0]) for row in rw]
            if any(len(owner) != 1 for owner in owners):
                raise ValueError('every radial site must belong to one fragment')
            radial_ids = np.array([owner[0] for owner in owners])
        seen = set()
        for i, j, group in self.exppe_pairs:
            key = tuple(sorted((int(i), int(j))))
            if (not 0 <= i < len(radial_ids) or not 0 <= j < len(radial_ids) or not 0 <= group < g or i == j
                    or radial_ids[i] == radial_ids[j] or key in seen):
                raise ValueError('unique intermolecular Exp-PE pairs required')
            seen.add(key)
        if self.hardness_hartree is not None:
            self.hardness_hartree = np.asarray(self.hardness_hartree, float).copy()
            if (self.hardness_hartree.shape != (ns,) or not np.all(np.isfinite(self.hardness_hartree))
                    or np.any(self.hardness_hartree <= 0)):
                raise ValueError('positive per-site charge-response hardness required')
        if isinstance(self.multiplicity, bool) or int(self.multiplicity) != self.multiplicity or self.multiplicity < 1:
            raise ValueError('positive integer multiplicity required')
        self.multiplicity = int(self.multiplicity)
        self.metadata = json.loads(json.dumps(self.metadata))
        # Prepared topology and parameters are immutable during evaluation.
        for name in ('fragment_ids', 'charges_e', 'gaussian_sigma_angstrom', 'exppe_pairs',
                     'epsilon_hartree', 'r_min_angstrom', 'alpha', 'beta', 'hardness_hartree', 'site_atom_weights',
                     'radial_site_weights'):
            v = getattr(self, name)
            if v is not None: v.setflags(write=False)
        for name in ('attraction4_hartree','attraction6_hartree','attraction8_hartree'):
            if getattr(self,name) is not None:getattr(self,name).setflags(write=False)
        self._basis = fragment_charge_basis(self._site_fragment_ids)
        self._all_pairs = np.array([(i, j) for i in range(ns) for j in range(i+1, ns)], int)
        self._cross = self._site_fragment_ids[self._all_pairs[:, 0]] != self._site_fragment_ids[self._all_pairs[:, 1]]

    def _geometry(self, xyz):
        x = np.asarray(xyz, float)
        if x.shape != (len(self.atoms), 3) or not np.all(np.isfinite(x)):
            raise ValueError('finite geometry with shape (natoms, 3) required')
        return x

    def evaluate_arrays(self, geometries_angstrom, *, gradient=True):
        """Vectorized finite molecular batches; no quadrature or hidden QM calls."""
        atoms = np.asarray(geometries_angstrom, float)
        if atoms.ndim != 3 or atoms.shape[1:] != (len(self.atoms), 3) or not np.all(np.isfinite(atoms)):
            raise ValueError('finite batch with shape (ngeometry, natoms, 3) required')
        x = self.site_atom_weights[None] @ atoms
        i, j = self._all_pairs.T
        delta = x[:, i]-x[:, j]; r = np.linalg.norm(delta, axis=2)
        k, dk = gaussian_coulomb(r, self.gaussian_sigma_angstrom[i], self.gaussian_sigma_angstrom[j], derivative=gradient)
        q0 = self.charges_e; change = np.zeros(x.shape[:2]); cross = self._cross
        permanent = np.sum(q0[i[cross]]*q0[j[cross]]*k[:, cross], axis=1)
        polarization = np.zeros(len(x)); response_residual = np.zeros(len(x))
        if self.hardness_hartree is not None and self._basis.shape[1]:
            kernel = np.zeros((len(x), x.shape[1], x.shape[1]))
            kernel[:, i, j] = k; kernel[:, j, i] = k
            self_value, _ = gaussian_coulomb(np.zeros(x.shape[1]), self.gaussian_sigma_angstrom, self.gaussian_sigma_angstrom, derivative=False)
            diagonal = np.arange(x.shape[1])
            kernel[:, diagonal, diagonal] = self_value+self.hardness_hartree
            cross_kernel = np.zeros_like(kernel)
            cross_kernel[:, i[cross], j[cross]] = k[:, cross]
            cross_kernel[:, j[cross], i[cross]] = k[:, cross]
            field = cross_kernel @ q0
            basis = self._basis
            response = basis.T @ kernel @ basis
            factor = np.linalg.cholesky(response)
            rhs = -(field @ basis)
            coordinate = np.linalg.solve(factor.transpose(0, 2, 1), np.linalg.solve(factor, rhs[..., None]))[..., 0]
            change = coordinate @ basis.T
            polarization = .5*np.einsum('ni,nij,nj->n', change, kernel, change)+np.sum(change*field, axis=1)
            response_residual = np.max(abs(np.einsum('nij,nj->ni', response, coordinate)-rhs), axis=1)
        q = q0+change
        atomic_gradient = None
        if gradient:
            product = np.where(cross[None], q[:, i]*q[:, j], change[:, i]*change[:, j])
            pair_gradient = product[:, :, None]*dk[:, :, None]*delta*BOHR_ANGSTROM
            site_gradient = np.zeros_like(x)
            for pair, (left, right) in enumerate(self._all_pairs):
                site_gradient[:, left] += pair_gradient[:, pair]
                site_gradient[:, right] -= pair_gradient[:, pair]
            atomic_gradient = self.site_atom_weights.T[None] @ site_gradient
        radial = np.zeros(len(x))
        if len(self.exppe_pairs):
            i, j, groups = self.exppe_pairs.T
            radial_x = atoms if self.radial_site_weights is None else self.radial_site_weights[None] @ atoms
            delta = radial_x[:, i]-radial_x[:, j]; r = np.linalg.norm(delta, axis=2)
            if self.radial_form == 'exp-gaussian-powers':
                if np.any(r<=0):raise ValueError('coincident exponential-repulsion centers have no Cartesian gradient')
                from .capture_radial_forms import gaussian_power_exp_features
                values,derivatives=gaussian_power_exp_features(r,self.alpha[groups]/self.r_min_angstrom[groups],
                    self.r_min_angstrom[groups],self.gaussian_attraction_beta_per_angstrom,self.repulsion_reference_scale)
                amplitude=np.stack((self.epsilon_hartree[groups],self.attraction4_hartree[groups],
                    self.attraction6_hartree[groups],self.attraction8_hartree[groups]),axis=-1)
                e=np.sum(values*amplitude,axis=-1)
                if gradient:de=np.sum(derivatives*amplitude,axis=-1)
            elif self.radial_form == 'exp-4-6':
                if np.any(r<=0):raise ValueError('positive exp/4/6 pair distances required')
                # Same finite-domain expression as the native contact fitter;
                # r_min is a fixed reference scale for this radial form.
                reference=self.r_min_angstrom[groups]
                rep=self.epsilon_hartree[groups]*np.exp(self.alpha[groups]*(1-r/reference))
                fourth=-self.attraction4_hartree[groups]*(reference/r)**4
                sixth=-self.attraction6_hartree[groups]*(reference/r)**6
                e=rep+fourth+sixth
                if gradient:de=-self.alpha[groups]/reference*rep-4*fourth/r-6*sixth/r
            elif gradient:
                if self.radial_form == 'exppe':
                    e, de = exppe_value_derivative(r, self.epsilon_hartree[groups], self.r_min_angstrom[groups], self.alpha[groups])
                else:
                    e, de = double_exponential_value_derivative(r, self.epsilon_hartree[groups],
                        self.r_min_angstrom[groups], self.alpha[groups], self.beta[groups])
            else:
                if np.any(r <= 0): raise ValueError('positive Exp-PE pair distances required')
                ratio = r/self.r_min_angstrom[groups]
                exponent = self.alpha[groups]*(1-ratio)
                if self.radial_form == 'exppe':
                    e = self.epsilon_hartree[groups]*(np.exp(exponent)-(ratio**4-2*ratio**2+3)*np.exp(.5*exponent))
                else:
                    a, b = self.alpha[groups], self.beta[groups]
                    e = self.epsilon_hartree[groups]*(b*np.exp(exponent)-a*np.exp(b*(1-ratio)))/(a-b)
            radial = e.sum(1)
            if gradient:
                pair_gradient = (de/r)[:, :, None]*delta*BOHR_ANGSTROM
                radial_gradient = atomic_gradient if self.radial_site_weights is None else np.zeros_like(radial_x)
                for pair, (left, right, _) in enumerate(self.exppe_pairs):
                    radial_gradient[:, left] += pair_gradient[:, pair]
                    radial_gradient[:, right] -= pair_gradient[:, pair]
                if self.radial_site_weights is not None:
                    atomic_gradient += self.radial_site_weights.T[None] @ radial_gradient
        energy = permanent+polarization+radial
        if not np.all(np.isfinite(energy)) or (gradient and not np.all(np.isfinite(atomic_gradient))):
            raise FloatingPointError('nonfinite pair-potential result')
        return energy, atomic_gradient, q, dict(vdw=radial, permanent=permanent,
            polarization=polarization, charge_response_residual=response_residual)

    def _evaluate(self, xyz, gradient):
        values = self.evaluate_arrays(self._geometry(xyz)[None], gradient=gradient)
        e, g, q, details = values
        return float(e[0]), None if g is None else g[0], q[0], {k: float(v[0]) for k, v in details.items()}

    def cartesian_energy_gradient(self, coordinates_angstrom):
        e, g, _, _ = self._evaluate(coordinates_angstrom, True)
        return e, g

    def charges(self, coordinates_angstrom):
        return self._evaluate(coordinates_angstrom, False)[2]

    def __call__(self, geometries_angstrom):
        return self.evaluate_arrays(geometries_angstrom, gradient=False)[0]

    def to_dict(self):
        record = dict(schema=SCHEMA, atoms=list(self.atoms), fragment_ids=self.fragment_ids.tolist(),
                    charges_e=self.charges_e.tolist(), gaussian_sigma_angstrom=self.gaussian_sigma_angstrom.tolist(),
                    exppe_pairs=self.exppe_pairs.tolist(), epsilon_hartree=self.epsilon_hartree.tolist(),
                    r_min_angstrom=self.r_min_angstrom.tolist(), alpha=self.alpha.tolist(),
                    hardness_hartree=None if self.hardness_hartree is None else self.hardness_hartree.tolist(),
                    site_atom_weights=self.site_atom_weights.tolist(),
                    multiplicity=self.multiplicity, metadata=json.loads(json.dumps(self.metadata)))
        if self.radial_form == 'double-exponential':record.update(radial_form=self.radial_form,beta=self.beta.tolist())
        elif self.radial_form in ('exp-4-6','exp-gaussian-powers'):
            record.update(radial_form=self.radial_form,attraction4_hartree=self.attraction4_hartree.tolist(),
                          attraction6_hartree=self.attraction6_hartree.tolist())
            if self.radial_form == 'exp-gaussian-powers':
                record.update(attraction8_hartree=self.attraction8_hartree.tolist(),
                    gaussian_attraction_beta_per_angstrom=self.gaussian_attraction_beta_per_angstrom,
                    repulsion_reference_scale=self.repulsion_reference_scale)
        if self.radial_site_weights is not None:
            record['radial_site_weights'] = self.radial_site_weights.tolist()
        return record

    @classmethod
    def from_dict(cls, record):
        if record.get('schema') != SCHEMA: raise ValueError('unsupported pair-potential schema')
        return cls(**{k: v for k, v in record.items() if k != 'schema'})

    @property
    def potential_id(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()).hexdigest()


class ExpPEGaussianSession:
    backend_name = 'exppe-gaussian'

    def __init__(self, system, parameters):
        if (tuple(system.atoms) != parameters.atoms or system.multiplicity != parameters.multiplicity
                or not np.isclose(sum(parameters.charges_e), system.charge, atol=1e-10, rtol=0)):
            raise ValueError('pair-potential identity differs from requested molecular system')
        self.system = system; self.parameters = parameters
        self.model_identifier = parameters.potential_id
        self.capabilities = PotentialCapabilities(DerivativeOrder.GRADIENT, batch=True, resident=True,
            polarization=parameters.hardness_hartree is not None, thread_safe=True,
            metadata={'polarization': 'fragment-constrained Gaussian charge flow', 'intramolecular': False})

    def energy(self, coordinates_angstrom):
        e, _, _, components = self.parameters._evaluate(coordinates_angstrom, False)
        return PotentialEvaluation(e, derivative_order=DerivativeOrder.ENERGY, backend=self.backend_name,
                                   model=self.model_identifier, execution={'components': components})

    def energy_gradient(self, coordinates_angstrom):
        e, g, charges, components = self.parameters._evaluate(coordinates_angstrom, True)
        return PotentialEvaluation(e, g, derivative_order=DerivativeOrder.GRADIENT, backend=self.backend_name,
                                   model=self.model_identifier, execution={'components': components, 'charges_e': charges.tolist()})

    def energy_gradient_hessian(self, coordinates_angstrom):
        raise NotImplementedError('Exp-PE Gaussian backend supplies analytic energy and gradient only')

    def evaluate_batch(self, geometries_angstrom, *, derivative_order=DerivativeOrder.ENERGY):
        order = DerivativeOrder(derivative_order)
        if order == DerivativeOrder.HESSIAN: raise NotImplementedError('analytic Hessian not implemented')
        method = self.energy if order == DerivativeOrder.ENERGY else self.energy_gradient
        return tuple(method(x) for x in geometries_angstrom)


class ExpPEGaussianBackend:
    name = 'exppe-gaussian'

    def prepare(self, system: PotentialSystem, *, model=None, options: Mapping | None = None):
        parameters = dict(options or {}).get('parameters')
        if parameters is None and model is not None:
            from pathlib import Path
            parameters = json.loads(Path(model).read_text())
        if isinstance(parameters, dict): parameters = ExpPEGaussianModel.from_dict(parameters)
        if not isinstance(parameters, ExpPEGaussianModel):
            raise ValueError('explicit Exp-PE/Gaussian parameters or model JSON required; no implicit defaults')
        return ExpPEGaussianSession(system, parameters)
