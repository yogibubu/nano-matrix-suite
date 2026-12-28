"""Exact bond-fixed kinetic metric as a finite sum of separable functions.

Coordinates are bond lengths r[0:b], polar angles theta[1:b], then
azimuths phi[2:b]. Bond 0 defines +z and bond 1 defines the xz half-plane.
The last three metric indices are body angular velocities (x,y,z).
No Taylor expansion, molecular symmetry or equal-mass assumption is used.
Singular linear bond-frame geometries are outside this coordinate chart.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SeparableFunction:
    """Finite SOP; keys contain (coordinate, function, integer exponent)."""

    terms: dict

    @staticmethod
    def constant(value):
        return SeparableFunction({(): float(value)} if value else {})

    @staticmethod
    def factor(coordinate, function, exponent=1):
        if function not in ("r", "sin", "cos"):
            raise ValueError("Unknown univariate function")
        return SeparableFunction({((int(coordinate), function, int(exponent)),): 1.})

    def __add__(self, other):
        if not isinstance(other, SeparableFunction):
            other = self.constant(other)
        result = dict(self.terms)
        for key, value in other.terms.items():
            result[key] = result.get(key, 0.) + value
            if result[key] == 0:
                del result[key]
        return SeparableFunction(result)

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, SeparableFunction):
            other = self.constant(other)
        result = {}
        for left, a in self.terms.items():
            for right, b in other.terms.items():
                powers = {}
                for i, kind, exponent in left + right:
                    powers[i, kind] = powers.get((i, kind), 0) + exponent
                key = tuple((i, kind, power) for (i, kind), power
                            in sorted(powers.items()) if power)
                result[key] = result.get(key, 0.) + a*b
        return SeparableFunction({k: v for k, v in result.items() if v != 0})

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def evaluate(self, points):
        q = np.asarray(points, float)
        result = np.zeros(q.shape[:-1])
        functions = {"r": lambda x: x, "sin": np.sin, "cos": np.cos}
        for key, coefficient in self.terms.items():
            value = np.full(q.shape[:-1], coefficient)
            for i, kind, exponent in key:
                value *= functions[kind](q[..., i])**exponent
            result += value
        return result

    def derivative(self, coordinate):
        """Exact native-coordinate derivative in the existing finite SOP algebra."""
        result = self.constant(0)
        for key, coefficient in self.terms.items():
            for position, (axis, kind, power) in enumerate(key):
                if axis != coordinate:
                    continue
                factor = self.constant(coefficient*power)
                for j, (i, f, p) in enumerate(key):
                    factor *= self.factor(i, f, p-1 if j == position else p)
                if kind == "sin":
                    factor *= self.factor(axis, "cos")
                elif kind == "cos":
                    factor *= -self.factor(axis, "sin")
                result += factor
        return result


class BondFixedKinetic:
    """Generic spanning-tree polyspherical geometry and exact kinetic SOP.

    Edges must introduce one new atom at each step, starting at atom 0.
    Lengths are Angstrom and masses amu. ``metric_sop`` returns inverse-mass
    coefficients; multiply by the desired kinetic unit conversion once.
    """

    def __init__(self, edges, masses):
        self.edges = tuple(tuple(int(i) for i in edge) for edge in edges)
        self.masses = np.asarray(masses, float).copy()
        self.bonds = len(self.edges)
        self.dimension = 3*self.bonds - 3
        if (self.bonds < 2 or self.masses.shape != (self.bonds+1,)
                or not np.all(np.isfinite(self.masses)) or np.any(self.masses <= 0)):
            raise ValueError("A nonlinear tree with positive finite masses is required")
        known = {0}
        for parent, child in self.edges:
            if parent not in known or child in known or not 0 <= child <= self.bonds:
                raise ValueError("Edges must introduce each atom once from root 0")
            known.add(child)
        self.gradient_sop = self._gradient_sop()

    def theta(self, j):
        return self.bonds + j - 1

    def phi(self, j):
        return 2*self.bonds + j - 3

    def _gradient_sop(self):
        zero = SeparableFunction.constant(0)
        one = SeparableFunction.constant(1)
        f = SeparableFunction.factor
        rows = [dict() for _ in range(self.dimension+3)]

        def add(row, bond, vector):
            parent, child = self.edges[bond]
            for axis, value in enumerate(vector):
                for atom, sign in ((parent, -1), (child, 1)):
                    col = 3*atom + axis
                    row[col] = row.get(col, zero) + sign*value

        # Angular velocity of the moving frame inferred from its two bonds.
        w = [dict() for _ in range(3)]
        inv0 = f(0, "r", -1)
        add(w[0], 0, (zero, -inv0, zero))
        add(w[1], 0, (inv0, zero, zero))
        inv1sin = f(1, "r", -1)*f(self.theta(1), "sin", -1)
        add(w[2], 1, (zero, inv1sin, zero))
        add(w[2], 0, (zero, -f(self.theta(1), "cos")
                     * f(self.theta(1), "sin", -1)*inv0, zero))
        add(rows[0], 0, (zero, zero, one))
        for j in range(1, self.bonds):
            t = self.theta(j)
            st, ct = f(t, "sin"), f(t, "cos")
            sp = f(self.phi(j), "sin") if j >= 2 else zero
            cp = f(self.phi(j), "cos") if j >= 2 else one
            invr = f(j, "r", -1)
            add(rows[j], j, (st*cp, st*sp, ct))
            add(rows[t], j, (ct*cp*invr, ct*sp*invr, -st*invr))
            add(rows[t], 0, (-cp*inv0, -sp*inv0, zero))
            if j >= 2:
                p = self.phi(j)
                add(rows[p], j, (-sp*invr*f(t, "sin", -1),
                                 cp*invr*f(t, "sin", -1), zero))
                cot = ct*f(t, "sin", -1)
                for axis, scale in enumerate((cot*cp, cot*sp, -one)):
                    for col, value in w[axis].items():
                        rows[p][col] = rows[p].get(col, zero) + scale*value
        rows[self.dimension:] = w
        return tuple({k: v for k, v in row.items() if v.terms} for row in rows)

    def metric_sop(self):
        """Symmetric upper triangle of B M^-1 B^T, exactly separable."""
        result = {}
        for a, row in enumerate(self.gradient_sop):
            for b in range(a, len(self.gradient_sop)):
                other = self.gradient_sop[b]
                value = SeparableFunction.constant(0)
                for col in row.keys() & other.keys():
                    value += row[col]*other[col]*(1/self.masses[col//3])
                if value.terms:
                    result[a, b] = value
        return result

    def logarithmic_metric_sop(self):
        """Same metric in u=(log r, log tan(theta/2), phi), including rotations."""
        inverse = [SeparableFunction.factor(i,"r",-1) for i in range(self.bonds)]
        inverse += [SeparableFunction.factor(i,"sin",-1)
                    for i in range(self.bonds,2*self.bonds-1)]
        inverse += [SeparableFunction.constant(1)]*(self.dimension+3-len(inverse))
        return {(i,j): value*inverse[i]*inverse[j]
                for (i,j),value in self.metric_sop().items()}

    def logarithmic_flat_scalar_sop(self):
        """Expand the existing density connection once, in flat log-coordinate measure.

        This is U=div(G ell)/4 + ell.G.ell/8, equivalent to the original
        covariant-derivative weak form. It is not an extra physical potential.
        A subsequent constant linear coordinate map leaves this scalar unchanged.
        """
        one, zero = SeparableFunction.constant(1), SeparableFunction.constant(0)
        chain = [SeparableFunction.factor(i,"r") for i in range(self.bonds)]
        chain += [SeparableFunction.factor(i,"sin")
                  for i in range(self.bonds,2*self.bonds-1)]
        chain += [one]*(self.dimension-len(chain))
        ell = [3*one for _ in range(self.bonds)]
        ell += [2*SeparableFunction.factor(i,"cos")
                for i in range(self.bonds,2*self.bonds-1)]
        ell += [zero]*(self.dimension-len(ell))
        result = zero
        for (i,j),g in self.logarithmic_metric_sop().items():
            if j >= self.dimension:
                continue
            for a,b in ((i,j),) if i == j else ((i,j),(j,i)):
                result += .25*chain[a]*(g*ell[b]).derivative(a)
                result += .125*ell[a]*g*ell[b]
        return result

    def gradient(self, points):
        q = self._points(points)
        result = np.zeros(q.shape[:-1]+(self.dimension+3, 3*len(self.masses)))
        for row, values in enumerate(self.gradient_sop):
            for col, value in values.items():
                result[..., row, col] = value.evaluate(q)
        return result

    def _points(self, points):
        q = np.asarray(points, float)
        if q.shape[-1:] != (self.dimension,) or not np.all(np.isfinite(q)):
            raise ValueError("Compatible finite internal coordinates required")
        if np.any(q[..., :self.bonds] <= 0):
            raise ValueError("Bond lengths must be positive")
        angles = q[..., self.bonds:2*self.bonds-1]
        if np.any((angles <= 0) | (angles >= np.pi)):
            raise ValueError("Polar angles must lie strictly between zero and pi")
        return q

    def geometry(self, points):
        """COM-centered Cartesian geometry and analytic internal Jacobian."""
        q = self._points(points)
        n = len(self.masses)
        x = np.zeros(q.shape[:-1]+(n, 3))
        jac = np.zeros(q.shape[:-1]+(n, 3, self.dimension))
        for j, (parent, child) in enumerate(self.edges):
            e = np.zeros(q.shape[:-1]+(3,))
            if j == 0:
                e[..., 2] = 1
            else:
                theta = q[..., self.theta(j)]
                phi = q[..., self.phi(j)] if j >= 2 else np.zeros(q.shape[:-1])
                st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
                e = np.stack((st*cp, st*sp, ct), axis=-1)
            x[..., child, :] = x[..., parent, :] + q[..., j, None]*e
            jac[..., child, :, :] = jac[..., parent, :, :]
            jac[..., child, :, j] += e
            if j >= 1:
                et = np.stack((ct*cp, ct*sp, -st), axis=-1)
                jac[..., child, :, self.theta(j)] += q[..., j, None]*et
                if j >= 2:
                    ep = np.stack((-st*sp, st*cp, np.zeros_like(st)), axis=-1)
                    jac[..., child, :, self.phi(j)] += q[..., j, None]*ep
        weights = self.masses/self.masses.sum()
        x -= np.einsum('i,...ia->...a', weights, x)[..., None, :]
        jac -= np.einsum('i,...ias->...as', weights, jac)[..., None, :, :]
        return x, jac

    def log_volume(self, points):
        """Coordinate-dependent part of log sqrt(det covariant metric)."""
        q = self._points(points)
        return (2*np.log(q[..., :self.bonds]).sum(axis=-1)
                + np.log(np.sin(q[..., self.bonds:2*self.bonds-1])).sum(axis=-1))

    def log_volume_gradient(self, points):
        q = self._points(points)
        result = np.zeros_like(q)
        result[..., :self.bonds] = 2/q[..., :self.bonds]
        t = q[..., self.bonds:2*self.bonds-1]
        result[..., self.bonds:2*self.bonds-1] = np.cos(t)/np.sin(t)
        return result


@dataclass(frozen=True)
class ModalProduct:
    """Sparse support of one product of local modal matrices."""

    coefficient: complex
    factors: tuple


class LogNormalKinetic:
    """Same native operator in q=A(u-u0), with the density connection explicit.

    The normal basis is independent of the bond-fixed rotational frame.
    Return G(q) and U(q) for .5*p G p + U, with zero density gradient.
    U replaces the connection already present in the weak derivatives;
    it must never be added while retaining those original derivatives.
    """

    def __init__(self, model, log_reference, normal_from_log, *, kinetic_conversion=1.):
        self.model=model
        self.reference=np.asarray(log_reference,float).copy()
        self.normal_map=np.asarray(normal_from_log,float).copy()
        d=model.dimension
        if (self.reference.shape!=(d,) or self.normal_map.shape!=(d,d)
                or not np.all(np.isfinite(self.reference))
                or not np.all(np.isfinite(self.normal_map))
                or not np.isfinite(kinetic_conversion) or kinetic_conversion<=0):
            raise ValueError('finite nonsingular log-normal map and positive conversion required')
        self.inverse_map=np.linalg.inv(self.normal_map)
        self.conversion=float(kinetic_conversion)
        self.scalar=model.logarithmic_flat_scalar_sop()
        self.transform=np.eye(d+3)
        self.transform[:d,:d]=self.normal_map

    def values(self, points):
        q=np.atleast_2d(np.asarray(points,float))
        d,b=self.model.dimension,self.model.bonds
        if q.ndim!=2 or q.shape[1]!=d or not np.all(np.isfinite(q)):
            raise ValueError('finite normal-coordinate points required')
        u=self.reference+q@self.inverse_map.T
        native=np.concatenate((np.exp(u[:,:b]),2*np.arctan(np.exp(u[:,b:2*b-1])),
                               u[:,2*b-1:]),axis=1)
        h=np.concatenate((native[:,:b],np.sin(native[:,b:2*b-1]),
                          np.ones((len(q),b+1))),axis=1)
        gradient=self.model.gradient(native)
        mass=np.repeat(self.model.masses,3)
        g=np.einsum('pia,pja->pij',gradient/mass,gradient,optimize=True)
        g*=self.conversion/h[:,:,None]/h[:,None,:]
        metric=np.einsum('ai,pij,bj->pab',self.transform,g,self.transform,optimize=True)
        return metric,self.conversion*self.scalar.evaluate(native),native


def project_kinetic_sop(model, axes, *, kinetic_conversion=1.):
    """Project the complete weak-form operator using only 1D integrations.

    Each axis supplies ``native_points``, quadrature-weighted ``values`` and
    ``derivatives`` in the computational coordinate y, ``native_jacobian``
    ds/dy, and the flat-measure ``log_volume_gradient`` d log rho_y/dy.
    The latter is univariate in a bond-fixed chart and its independent
    reparametrizations. No products of truncated coordinate matrices occur.
    Returns H0, three Coriolis coefficients and all nine rotational entries.
    Coefficients obey H(J)=H0+sum C[a]J[a]+sum R[a,b]J[a]J[b].
    """
    d = model.dimension
    if len(axes) != d or not np.isfinite(kinetic_conversion):
        raise ValueError("One modal axis per coordinate and finite conversion required")
    prepared = []
    for axis in axes:
        nodes = np.asarray(axis['native_points'], float)
        values = np.asarray(axis['values'])
        derivatives = np.asarray(axis['derivatives'])
        jac = np.asarray(axis['native_jacobian'], float)
        ell = np.asarray(axis['log_volume_gradient'], float)
        if (nodes.ndim != 1 or values.ndim != 2 or values.shape[0] != len(nodes)
                or derivatives.shape != values.shape or jac.shape != nodes.shape
                or ell.shape != nodes.shape or np.any(jac <= 0)
                or not all(np.all(np.isfinite(a)) for a in (nodes, values, derivatives, jac, ell))):
            raise ValueError("Compatible finite weighted modal axes required")
        if np.max(abs(values.conj().T@values-np.eye(values.shape[1]))) > 1e-10:
            raise ValueError("Weighted modal functions must be orthonormal")
        covariant = (derivatives-.5*ell[:, None]*values)/jac[:, None]
        prepared.append((nodes, values, covariant))
    result = {'hamiltonian': [], 'coriolis': [[] for _ in range(3)],
              'rotational': [[[] for _ in range(3)] for _ in range(3)]}
    moments = {}
    functions = {'r': lambda x: x, 'sin': np.sin, 'cos': np.cos}

    def append(destination, key, coefficient, left=None, right=None):
        support = {i for i, _, _ in key}
        if left is not None:
            support.add(left)
        if right is not None:
            support.add(right)
        factors = []
        for i in sorted(support):
            local_key = tuple((kind, power) for j, kind, power in key if j == i)
            cache_key = i, local_key, left == i, right == i
            if cache_key not in moments:
                nodes, value, derivative = prepared[i]
                weight = np.ones(len(nodes))
                for kind, power in local_key:
                    weight *= functions[kind](nodes)**power
                bra = derivative if left == i else value
                ket = derivative if right == i else value
                moments[cache_key] = bra.conj().T@(weight[:, None]*ket)
            factors.append((i, moments[cache_key]))
        destination.append(ModalProduct(coefficient*kinetic_conversion, tuple(factors)))

    for (a, b), polynomial in model.metric_sop().items():
        for key, c in polynomial.terms.items():
            if b < d:
                append(result['hamiltonian'], key, .5*c, a, b)
                if a != b:
                    append(result['hamiltonian'], key, .5*c, b, a)
            elif a < d:
                append(result['coriolis'][b-d], key, .5j*c, left=a)
                append(result['coriolis'][b-d], key, -.5j*c, right=a)
            else:
                append(result['rotational'][a-d][b-d], key, .5*c)
                if a != b:
                    append(result['rotational'][b-d][a-d], key, .5*c)
    return result


def apply_modal_products(terms, vector, dimensions):
    """Apply a finite SOP without constructing its dense product matrix."""
    dimensions = tuple(dimensions)
    value = np.asarray(vector)
    if value.shape[0] != int(np.prod(dimensions)):
        raise ValueError("Vector dimension differs from the finite modal product")
    tail = value.shape[1:]
    source = value.reshape(dimensions+tail)
    dtype = np.result_type(value, *[t.coefficient for t in terms],
                           *[m.dtype for t in terms for _, m in t.factors])
    result = np.zeros_like(source, dtype=dtype)
    for term in terms:
        image = source
        for axis, matrix in term.factors:
            if matrix.shape != (dimensions[axis], dimensions[axis]):
                raise ValueError("Modal factor dimension mismatch")
            image = np.moveaxis(np.tensordot(matrix, image, axes=(1, axis)), 0, axis)
        result += term.coefficient*image
    return result.reshape(value.shape)


def modal_product_matrix(terms, configurations):
    """Project an SOP into an explicit selected space, retaining spectator deltas.

    This bounded dense interface is for reference/qualification spaces. Larger
    production spaces use the same sparse-support factors in PDVCI or an MPO.
    """
    rows = np.asarray(configurations)
    if rows.ndim != 2 or rows.dtype.kind not in 'iu' or np.any(rows < 0):
        raise ValueError("Nonnegative integer modal configurations required")
    count, modes = rows.shape
    if len(np.unique(rows, axis=0)) != count:
        raise ValueError("Configurations must be unique")
    result = np.zeros((count, count), complex)
    groups = {}
    for term in terms:
        active = tuple(i for i, _ in term.factors)
        if active not in groups:
            spectator = [i for i in range(modes) if i not in active]
            _, labels = np.unique(rows[:, spectator], axis=0, return_inverse=True)
            groups[active] = [np.flatnonzero(labels == k) for k in np.unique(labels)]
        for indices in groups[active]:
            block = np.full((len(indices), len(indices)), term.coefficient, complex)
            for axis, matrix in term.factors:
                levels = rows[indices, axis]
                block *= matrix[np.ix_(levels, levels)]
            result[np.ix_(indices, indices)] += block
    return np.real_if_close(result)


def pdvci_operator_from_modal_products(terms, modes):
    """Transfer exact local integrals to the existing selected-VCI backend.

    Modal energies, active/virtual sizes and metadata remain caller-owned.
    No finite-integral threshold or kinetic Taylor expansion is introduced.
    """
    from dataclasses import replace
    from matrix_pdvci import ProductOperator, ProductTerm

    modes = tuple(modes)
    banks = [dict(mode.operators) for mode in modes]
    identities = [{} for _ in modes]
    products = []
    for term in terms:
        factors = []
        for axis, matrix in term.factors:
            if not 0 <= axis < len(modes) or matrix.shape != (modes[axis].dimension,)*2:
                raise ValueError("Product factor differs from the supplied modal space")
            key = matrix.dtype.str, matrix.shape, matrix.tobytes()
            if key not in identities[axis]:
                name = 'nonpolynomial_kinetic_'+str(len(identities[axis]))
                if name in banks[axis]:
                    raise ValueError("Nonpolynomial kinetic integral name already exists")
                banks[axis][name] = matrix
                identities[axis][key] = name
            factors.append((axis, identities[axis][key]))
        products.append(ProductTerm(term.coefficient, tuple(factors)))
    owned_modes = tuple(replace(mode, operators=bank) for mode, bank in zip(modes, banks))
    return ProductOperator(owned_modes, tuple(products))


def contract_modal_product_blocks(terms, dimensions, groups, block_vectors):
    """Project the same saved SOP into coupled blocks using existing actions.

    This is an orthonormal basis contraction, not a second kinetic producer.
    All primitive local integrals (including derivatives) remain unchanged.
    """
    dimensions = tuple(dimensions)
    groups = tuple(tuple(g) for g in groups)
    vectors = tuple(np.asarray(u) for u in block_vectors)
    if (sorted(i for group in groups for i in group) != list(range(len(dimensions)))
            or len(vectors) != len(groups) or any(not group for group in groups)):
        raise ValueError('Coupled blocks must partition the original modal coordinates')
    for group, u in zip(groups, vectors):
        if (u.ndim != 2 or u.shape[0] != int(np.prod([dimensions[i] for i in group]))
                or not np.all(np.isfinite(u))
                or np.max(abs(u.conj().T@u-np.eye(u.shape[1]))) > 1e-10):
            raise ValueError('Orthonormal coupled-block contraction columns required')
    owner = {i: b for b, group in enumerate(groups) for i in group}
    cache, result = {}, []
    for term in terms:
        active = dict(term.factors)
        factors = []
        for b in sorted({owner[i] for i in active}):
            group, u = groups[b], vectors[b]
            local = tuple((j, active[i]) for j, i in enumerate(group) if i in active)
            key = b, tuple((i, m.dtype.str, m.shape, m.tobytes()) for i, m in local)
            if key not in cache:
                applied = apply_modal_products((ModalProduct(1., local),), u,
                                                tuple(dimensions[i] for i in group))
                cache[key] = u.conj().T@applied
            factors.append((b, cache[key]))
        result.append(ModalProduct(term.coefficient, tuple(factors)))
    return result
