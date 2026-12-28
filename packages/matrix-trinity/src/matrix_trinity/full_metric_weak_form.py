"""Nonpolynomial full-metric rovibrational operators on contracted products.

The callbacks evaluate an already resident analytic field, never an electronic
backend. Basis values AND derivatives include sqrt(quadrature weight). A joint
importance rule therefore changes both by the same 1/sqrt(N proposal) factor.
The physical density is flattened once through P=-i(d-log(rho)'/2). No separate
Podolsky scalar or effective H31 is added. This owner is dimension independent;
point, basis, batch and memory budgets remain explicit.
"""
from dataclasses import dataclass
from math import prod
import numpy as np
from scipy.linalg import eigh, cholesky, solve_triangular
from scipy.sparse.linalg import LinearOperator, aslinearoperator, eigsh


def contract_physical_measure_rovib(values, momenta, metric_cm, potential_cm,
                                  volume_density, *, dipole=None):
    """Contract a complete native weak form in an arbitrary trial space.

    Values and physical derivatives include square-root quadrature weights.
    The full inverse metric is ordered (internal coordinates, three body
    angular velocities), in cm^-1. Physical volume multiplies BOTH values
    and derivatives; no derivative of volume or extra scalar is inserted.
    Cholesky normalization preserves prefix subspaces, including a retained
    local transverse ground channel. This is a contraction, not a solver.
    """
    from matrix_dvr.physical_measure import orthonormalize_physical_measure
    u=np.asarray(values);p=np.asarray(momenta);g=np.asarray(metric_cm,float)
    v=np.asarray(potential_cm,float);density=np.asarray(volume_density,float)
    if (u.ndim!=2 or p.ndim!=3 or p.shape[0]!=len(u) or p.shape[2]!=u.shape[1]
            or g.shape!=(len(u),p.shape[1]+3,p.shape[1]+3) or v.shape!=(len(u),)
            or not np.all(np.isfinite(g)) or not np.all(np.isfinite(v))
            or not np.allclose(g,g.swapaxes(-1,-2),atol=1e-10,rtol=1e-11)
            or np.linalg.eigvalsh(g).min()<=0):
        raise ValueError('Matching trial functions and positive complete native metric required')
    normalized=orthonormalize_physical_measure(u,p,density,method='cholesky')
    u=normalized['values'];p=normalized['momenta'];d=p.shape[1]
    h=np.asarray(u.conj().T@(v[:,None]*u),dtype=complex)
    for i in range(d):
        for j in range(d):h+=.5*p[:,i].conj().T@(g[:,i,j,None]*p[:,j])
    linear=[];quadratic=np.empty((3,3,u.shape[1],u.shape[1]),complex)
    for a in range(3):
        term=sum((.5*p[:,i].conj().T@(g[:,i,d+a,None]*u) for i in range(d)),
                 start=np.zeros_like(h,dtype=complex))
        linear.append(term+term.conj().T)
        for b in range(3):quadratic[a,b]=.5*u.conj().T@(g[:,d+a,d+b,None]*u)
    properties=()
    if dipole is not None:
        mu=np.asarray(dipole)
        if mu.shape!=(len(u),3) or not np.all(np.isfinite(mu)):
            raise ValueError('One finite dipole vector per quadrature point required')
        properties=tuple(u.conj().T@(mu[:,a,None]*u) for a in range(3))
    return dict(hamiltonian_cm=(h+h.conj().T)/2,linear_cm=np.array(linear),
        quadratic_cm=quadratic,properties=properties,values=u,momenta=p,
        coefficient_transform=normalized['coefficient_transform'],
        orthogonality_error=normalized['orthogonality_error'])


@dataclass(frozen=True)
class ContractedQuadratureBlock:
    coordinates: np.ndarray
    values: np.ndarray
    derivatives: np.ndarray

    def __post_init__(self):
        if any(np.iscomplexobj(a) for a in (self.coordinates,self.values,self.derivatives)):
            raise ValueError('real contracted block tables required; complex state coefficients are supported separately')
        x, b, d = (np.asarray(a, float) for a in (self.coordinates, self.values, self.derivatives))
        if (x.ndim != 2 or not min(x.shape) or b.ndim != 2 or b.shape[0] != len(x)
                or not b.shape[1] or d.shape != (len(x), x.shape[1], b.shape[1])
                or not all(np.all(np.isfinite(a)) for a in (x, b, d))):
            raise ValueError('finite block coordinates, weighted values and weighted derivatives required')
        if not np.allclose(b.T@b, np.eye(b.shape[1]), atol=2e-10, rtol=2e-10):
            raise ValueError('block functions must be orthonormal in the declared flat quadrature')
        for name, a in (('coordinates', x), ('values', b), ('derivatives', d)):
            a = a.copy(); a.setflags(write=False); object.__setattr__(self, name, a)


@dataclass(frozen=True)
class RovibPointField:
    metric_cm: np.ndarray
    log_density_gradient: np.ndarray
    potential_cm: np.ndarray
    dipole_debye: object
    coordinate_id: str
    provenance: str
    electronic_evaluations: int = 0

    def validate(self, points, modes, coordinate_id, *, positive=True):
        g = np.asarray(self.metric_cm); ell = np.asarray(self.log_density_gradient)
        v = np.asarray(self.potential_cm)
        if (g.shape != (points, modes+3, modes+3) or ell.shape != (points, modes)
                or v.shape != (points,) or not self.provenance.strip()
                or self.coordinate_id != coordinate_id or self.electronic_evaluations != 0
                or any(np.iscomplexobj(a) or not np.all(np.isfinite(a)) for a in (g, ell, v))
                or not np.allclose(g, g.swapaxes(1, 2), atol=1e-10, rtol=1e-11)):
            raise ValueError('finite symmetric common-frame resident field required; electronic evaluation forbidden')
        if self.dipole_debye is not None:
            dip = np.asarray(self.dipole_debye)
            if dip.shape != (points, 3) or np.iscomplexobj(dip) or not np.all(np.isfinite(dip)):
                raise ValueError('dipole must be a finite real vector field or explicitly absent')
        if positive:
            try: np.linalg.cholesky(g)
            except np.linalg.LinAlgError as error:
                raise ValueError('full molecular metric is not positive on the supplied configurations') from error
        return self


def sample_contracted_product_indices(blocks, reference_configurations, *,
        sample_power, seed, uniform_fraction=.1, maximum_workspace_bytes=1024**3):
    """Randomized Sobol joint density mixture with uniform derivative support.

    Returns discrete block-node indices and their JOINT proposal masses. The
    uniform component includes Dirichlet boundary nodes where all retained
    values can be zero but derivatives are not. No full product grid is made.
    Independent seeds and nested powers supply quadrature convergence tests;
    they are not automatically an error certificate.
    """
    from scipy.stats import qmc
    blocks=tuple(blocks);rows=np.asarray(reference_configurations)
    if (not blocks or any(not isinstance(b,ContractedQuadratureBlock) for b in blocks)
            or rows.ndim!=2 or rows.shape[1]!=len(blocks) or not len(rows)
            or rows.dtype.kind not in 'iu' or np.any(rows<0)
            or len(np.unique(rows,axis=0))!=len(rows)
            or any(np.any(rows[:,k]>=b.values.shape[1]) for k,b in enumerate(blocks))):
        raise ValueError('bounded unique reference products and contracted quadrature blocks required')
    if (isinstance(sample_power,bool) or not isinstance(sample_power,(int,np.integer)) or not 0<=sample_power<=24
            or isinstance(seed,bool) or not isinstance(seed,(int,np.integer)) or seed<0
            or not np.isfinite(uniform_fraction) or not 0<uniform_fraction<=1):
        raise ValueError('bounded sample power, nonnegative seed and positive uniform support fraction required')
    points=2**int(sample_power);shape=tuple(len(b.values) for b in blocks)
    required=points*(32*len(blocks)+64)+sum(b.values.nbytes for b in blocks)*3
    if required>maximum_workspace_bytes:raise MemoryError('joint sampler exceeds its memory budget')
    try: uniform_mass=uniform_fraction/float(prod(shape))
    except OverflowError as error:raise ValueError('joint probability exceeds floating-point dynamic range') from error
    if uniform_mass<np.finfo(float).tiny:raise ValueError('joint probability underflows; use grouped/logarithmic sampling')
    uniforms=qmc.Sobol(len(blocks)+2,scramble=True,seed=int(seed)).random_base2(int(sample_power))
    selected=rows[np.minimum(len(rows)-1,(len(rows)*uniforms[:,1]).astype(int))]
    ids=np.empty((points,len(blocks)),dtype=np.int64)
    tables=[]
    for k,b in enumerate(blocks):
        probability=b.values*b.values
        probability=probability/probability.sum(axis=0)[None,:];tables.append(probability)
        for level in np.unique(selected[:,k]):
            mask=selected[:,k]==level;cdf=np.cumsum(probability[:,level]);cdf[-1]=1.
            ids[mask,k]=np.minimum(len(b.values)-1,np.searchsorted(cdf,uniforms[mask,k+2],side='right'))
    use_uniform=uniforms[:,0]<uniform_fraction
    ids[use_uniform]=np.minimum(np.array(shape)-1,(uniforms[use_uniform,2:]*shape).astype(int))
    probability=np.zeros(points)
    for row in rows:
        component=np.ones(points)
        for k,table in enumerate(tables):component*=table[ids[:,k],row[k]]
        probability+=component/len(rows)
    probability=(1-uniform_fraction)*probability+uniform_mass
    return ids,probability


class ContractedProductRule:
    """Stream an explicit tensor or sampled rule without enumerating m**f.

    For sampling, indices are discrete block nodes and probabilities are the
    joint proposal mass at EACH selected node, not marginal probabilities.
    They must cover the derivative support too. A uniform proposal component
    is recommended when sampling density mixtures with nodal zeros.
    """
    def __init__(self, blocks, configurations, field, *, coordinate_id,
                 indices=None, probabilities=None, batch_size=512,
                 maximum_points=2_000_000, maximum_configurations=100_000,
                 maximum_workspace_bytes=1024**3):
        self.blocks = tuple(blocks); rows = np.asarray(configurations)
        if (not self.blocks or any(not isinstance(b, ContractedQuadratureBlock) for b in self.blocks)
                or rows.ndim != 2 or rows.shape[1] != len(self.blocks) or not len(rows)
                or rows.dtype.kind not in 'iu' or np.any(rows < 0)
                or len(np.unique(rows, axis=0)) != len(rows)
                or any(np.any(rows[:, k] >= b.values.shape[1]) for k, b in enumerate(self.blocks))
                or not callable(field) or not coordinate_id.strip()):
            raise ValueError('bounded unique contracted products and an identified resident callback required')
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1
               for x in (batch_size, maximum_points, maximum_configurations, maximum_workspace_bytes)):
            raise ValueError('positive integer quadrature/resource budgets required')
        if len(rows)>maximum_configurations:raise MemoryError('product configurations exceed the declared basis budget')
        self.configurations = rows.copy(); self.configurations.setflags(write=False)
        self.field = field; self.coordinate_id = coordinate_id
        self.grid_shape = tuple(len(b.values) for b in self.blocks)
        self.modes = sum(b.coordinates.shape[1] for b in self.blocks)
        self.size = len(rows); self.batch_size = int(batch_size)
        self.maximum_workspace_bytes = int(maximum_workspace_bytes)
        self.indices = self.probabilities = None
        if indices is None:
            if probabilities is not None: raise ValueError('proposal probabilities require sampled indices')
            self.points = prod(self.grid_shape)
        else:
            ids = np.asarray(indices); p = np.asarray(probabilities) if probabilities is not None else None
            if (ids.ndim != 2 or ids.shape[1] != len(self.blocks) or ids.dtype.kind not in 'iu'
                    or np.any(ids < 0) or np.any(ids >= np.array(self.grid_shape)) or not len(ids)
                    or p is None or p.shape != (len(ids),) or np.iscomplexobj(p)
                    or not np.all(np.isfinite(p)) or np.any(p <= 0) or np.any(p > 1)):
                raise ValueError('sampled block indices and strictly positive joint proposal masses required')
            self.indices = ids.copy(); self.probabilities = p.astype(float, copy=True)
            self.indices.setflags(write=False); self.probabilities.setflags(write=False)
            self.points = len(ids)
        if self.points > maximum_points: raise MemoryError('quadrature exceeds the declared point budget')
        self._cached_field = None; self._cached_reference = None; self._reference_callback = None
        self._cache_bytes = 0
        self.diagnostics = dict(modes=self.modes, configurations=self.size, quadrature_points=self.points,
            full_tensor_points=prod(self.grid_shape), sampled=self.indices is not None,
            electronic_evaluations=0, metric_expansion_used=False, separate_density_scalar_added=False)
        self._check_workspace(min(self.points, self.batch_size), self.size)

    def _check_workspace(self, points, columns, *, dense_matrices=0):
        stored = sum(b.coordinates.nbytes+b.values.nbytes+b.derivatives.nbytes for b in self.blocks)
        stored += self.configurations.nbytes+self._cache_bytes
        if self.indices is not None: stored += self.indices.nbytes+self.probabilities.nbytes
        # Complex momenta, metric contractions, product prefix/suffix, output buffers.
        needed = stored+points*(96*(self.modes+len(self.blocks)+3)*columns+16*(self.modes+3)**2)
        needed += dense_matrices*16*columns**2
        if needed > self.maximum_workspace_bytes:
            raise MemoryError('weak-form batch/matrix working set exceeds the declared memory budget')

    def _ids(self, start, stop):
        return (np.column_stack(np.unravel_index(np.arange(start, stop), self.grid_shape))
                if self.indices is None else self.indices[start:stop])

    def _evaluate(self, callback, start, stop, *, positive=True):
        ids = self._ids(start, stop)
        q = np.concatenate([b.coordinates[ids[:, k]] for k, b in enumerate(self.blocks)], axis=1)
        field = callback(q)
        if not isinstance(field, RovibPointField): raise TypeError('callback must return RovibPointField')
        return field.validate(stop-start, self.modes, self.coordinate_id, positive=positive)

    def cache_fields(self, *, reference=None):
        """Cache only resident field values; basis derivative tables stay streamed."""
        if self._cached_field is not None:
            if reference is not self._reference_callback: raise ValueError('cached reference callback differs')
            return
        first = self._evaluate(self.field, 0, min(self.batch_size, self.points))
        width = (self.modes+3)**2+self.modes+1+(3 if first.dipole_debye is not None else 0)
        if reference is not None:
            first_ref=self._evaluate(reference,0,min(self.batch_size,self.points),positive=False)
            width+=(self.modes+3)**2+self.modes+1+(3 if first_ref.dipole_debye is not None else 0)
        self._cache_bytes = 8*self.points*width
        self._check_workspace(min(self.points, self.batch_size), self.size)
        def collect(callback, positive):
            g = np.empty((self.points, self.modes+3, self.modes+3)); ell = np.empty((self.points, self.modes))
            v = np.empty(self.points); dip = None; provenance = None; present = None
            for start in range(0, self.points, self.batch_size):
                stop = min(start+self.batch_size, self.points)
                f = self._evaluate(callback, start, stop, positive=positive)
                if provenance is None:
                    provenance = f.provenance; present = f.dipole_debye is not None
                    if present: dip = np.empty((self.points, 3))
                if f.provenance != provenance or (f.dipole_debye is not None) != present:
                    raise ValueError('resident field provenance/property presence changed during quadrature')
                g[start:stop] = f.metric_cm; ell[start:stop] = f.log_density_gradient; v[start:stop] = f.potential_cm
                if present: dip[start:stop] = f.dipole_debye
            for array in (g,ell,v,dip):
                if array is not None:array.setflags(write=False)
            return RovibPointField(g, ell, v, dip, self.coordinate_id, provenance)
        self._cached_field = collect(self.field, True)
        if reference is not None: self._cached_reference = collect(reference, False)
        self._reference_callback = reference

    @staticmethod
    def _slice(field, start, stop):
        return RovibPointField(field.metric_cm[start:stop], field.log_density_gradient[start:stop],
            field.potential_cm[start:stop], None if field.dipole_debye is None else field.dipole_debye[start:stop],
            field.coordinate_id, field.provenance)

    def batches(self, *, transform=None, reference=False):
        if transform is not None:
            transform = np.asarray(transform)
            if transform.ndim != 2 or transform.shape[0] != self.size or not np.all(np.isfinite(transform)):
                raise ValueError('finite common-basis coefficient columns required')
        for start in range(0, self.points, self.batch_size):
            stop = min(self.points, start+self.batch_size); ids = self._ids(start, stop); count = stop-start
            self._check_workspace(count, self.size)
            selected = [b.values[ids[:, k, None], self.configurations[None, :, k]] for k, b in enumerate(self.blocks)]
            prefix = [np.ones((count, self.size))]
            for a in selected: prefix.append(prefix[-1]*a)
            suffix = np.ones((count, self.size)); derivatives = np.empty((count, self.modes, self.size))
            offset = self.modes
            for k in reversed(range(len(self.blocks))):
                block = self.blocks[k]; width = block.coordinates.shape[1]; offset -= width
                for i in range(width):
                    db = block.derivatives[ids[:, k, None], i, self.configurations[None, :, k]]
                    derivatives[:, offset+i] = prefix[k]*db*suffix
                suffix = suffix*selected[k]
            values = prefix[-1]
            if self.probabilities is not None:
                scale = 1/np.sqrt(self.points*self.probabilities[start:stop])
                values = values*scale[:, None]; derivatives *= scale[:, None, None]
            if transform is not None:
                values = values@transform; derivatives = derivatives@transform
            field = (self._evaluate(self.field, start, stop) if self._cached_field is None
                     else self._slice(self._cached_field, start, stop))
            ref = None
            if reference:
                if self._cached_reference is None: raise ValueError('reference field must be cached before use')
                ref = self._slice(self._cached_reference, start, stop)
            yield values, derivatives, field, ref


@dataclass(frozen=True)
class ContractedRovibStates:
    energies_cm: np.ndarray
    coefficients: np.ndarray
    coriolis_cm: np.ndarray
    rotational_cm: np.ndarray
    dipole_debye: object
    coordinate_id: str
    provenance: str
    diagnostics: dict

    def fundamental_field(self, occupations):
        """Caller supplies verified parent assignments; none are inferred here."""
        if self.dipole_debye is None: raise ValueError('no dipole surface supplied')
        from .herman_wallis import FundamentalRovibField
        return FundamentalRovibField(self.energies_cm, tuple(map(tuple, occupations)), self.dipole_debye,
            self.coriolis_cm, self.rotational_cm, self.coordinate_id, self.provenance)


class FullMetricWeakForm:
    """Stream positive weak-form actions; optionally use an exact control variate.

    reference_hamiltonian and reference_field must represent the SAME separable
    operator in the declared orthonormal product rule. Their difference is
    sampled without clipping. This mode uses the known exact overlap I, records
    the sampled Gram diagnostic, and does not claim finite-sample positivity of
    the residual estimator. No reference means the plain positive weak form,
    including its quadrature overlap/generalized eigenproblem.
    """
    def __init__(self, rule, *, reference_hamiltonian=None, reference_field=None):
        if not isinstance(rule, ContractedProductRule): raise TypeError('ContractedProductRule required')
        if (reference_hamiltonian is None) != (reference_field is None):
            raise ValueError('both the exact reference action and its point field are required')
        self.rule = rule; self.reference = None
        if reference_hamiltonian is not None:
            if isinstance(reference_hamiltonian,np.ndarray):
                reference_hamiltonian=np.array(reference_hamiltonian,copy=True)
                if (not np.all(np.isfinite(reference_hamiltonian))
                        or not np.allclose(reference_hamiltonian,reference_hamiltonian.conj().T,atol=1e-10,rtol=1e-11)):
                    raise ValueError('finite Hermitian reference Hamiltonian required')
                if np.iscomplexobj(reference_hamiltonian) and not np.any(reference_hamiltonian.imag):
                    reference_hamiltonian=reference_hamiltonian.real.copy()
                reference_hamiltonian.setflags(write=False)
            self.reference = aslinearoperator(reference_hamiltonian)
            if self.reference.shape != (rule.size, rule.size): raise ValueError('reference basis differs')
            rng=np.random.default_rng(1827)
            left=rng.normal(size=rule.size)+1j*rng.normal(size=rule.size)
            right=rng.normal(size=rule.size)+1j*rng.normal(size=rule.size)
            hl=self.reference@left;hr=self.reference@right
            if (not np.all(np.isfinite(hl)) or not np.all(np.isfinite(hr))
                    or abs(np.vdot(left,hr)-np.vdot(hl,right))>1e-10*max(1.,np.linalg.norm(left)*np.linalg.norm(hr))):
                raise ValueError('reference action must be finite and Hermitian')
        rule.cache_fields(reference=reference_field)
        self.diagnostics = dict(rule.diagnostics, control_variate=self.reference is not None,
            dense_hamiltonian_constructed=False, exact_product_overlap_used=self.reference is not None)

    @staticmethod
    def _covariant_derivatives(b, d, field):
        # P=-i A. Keep A real for real functions: H=A* G A/2 and
        # C=i[(G A)*B-B*(G A)]/2. Complex state contractions still work.
        return d-.5*field.log_density_gradient[:, :, None]*b[:, None, :]

    @classmethod
    def _action(cls, b, d, field, x):
        p = cls._covariant_derivatives(b, d, field); n = d.shape[1]
        px = p@x; flux = np.einsum('sij,sjk->sik', field.metric_cm[:, :n, :n], px)
        return .5*np.einsum('sin,sik->nk', p.conj(), flux)+b.conj().T@(field.potential_cm[:, None]*(b@x))

    def hamiltonian_operator(self):
        def action(x):
            x = np.asarray(x); one = x.ndim == 1
            if one: x = x[:, None]
            if x.ndim != 2 or x.shape[0] != self.rule.size or not np.all(np.isfinite(x)):
                raise ValueError('finite product-basis vectors required')
            self.rule._check_workspace(min(self.rule.points, self.rule.batch_size), self.rule.size)
            result = np.zeros((self.rule.size, x.shape[1]),
                dtype=np.result_type(float,x.dtype,self.reference.dtype if self.reference is not None else float))
            for b, d, field, ref in self.rule.batches(reference=self.reference is not None):
                result += self._action(b, d, field, x)
                if ref is not None: result -= self._action(b, d, ref, x)
            if self.reference is not None: result += self.reference.matmat(x)
            return result[:, 0] if one else result
        dtype=np.result_type(float,self.reference.dtype if self.reference is not None else float)
        return LinearOperator((self.rule.size,)*2, matvec=action, matmat=action, rmatvec=action, dtype=dtype)

    def overlap(self):
        self.rule._check_workspace(min(self.rule.points, self.rule.batch_size), self.rule.size, dense_matrices=2)
        s = np.zeros((self.rule.size,)*2)
        for b, _, _, _ in self.rule.batches(): s += b.T@b
        self.diagnostics['sampled_overlap_max_error'] = float(np.max(abs(s-np.eye(len(s)))))
        return np.eye(len(s)) if self.reference is not None else s

    def project(self, *, transform=None, include_properties=True):
        size = self.rule.size if transform is None else np.shape(transform)[1]
        self.rule._check_workspace(min(self.rule.points, self.rule.batch_size), self.rule.size,
            dense_matrices=20 if include_properties else 4)
        dtype=np.result_type(float,np.asarray(transform).dtype if transform is not None else float,
            self.reference.dtype if self.reference is not None else float)
        h = np.zeros((size, size), dtype=dtype); s = np.zeros_like(h)
        c = np.zeros((3, size, size), complex) if include_properties else None
        r = np.zeros((3, 3, size, size), dtype=dtype) if include_properties else None
        dip = None if not include_properties or self.rule._cached_field.dipole_debye is None else np.zeros((3, size, size), dtype=dtype)
        r0 = d0 = None
        if self.reference is not None and include_properties:
            n = self.rule.modes
            r0 = self.rule._cached_reference.metric_cm[0, n:, n:]/2
            if dip is not None:
                ref_dip = self.rule._cached_reference.dipole_debye
                d0 = np.zeros(3) if ref_dip is None else ref_dip[0]
        for b, d, field, ref in self.rule.batches(transform=transform, reference=self.reference is not None):
            p = self._covariant_derivatives(b, d, field); n = d.shape[1]; s += b.conj().T@b
            flux = np.einsum('sij,sjn->sin', field.metric_cm[:, :n, :n], p)
            h += .5*p.reshape(-1, size).conj().T@flux.reshape(-1, size)
            h += b.conj().T@(field.potential_cm[:, None]*b)
            if ref is not None:
                pr = self._covariant_derivatives(b, d, ref)
                fr = np.einsum('sij,sjn->sin', ref.metric_cm[:, :n, :n], pr)
                h -= .5*pr.reshape(-1, size).conj().T@fr.reshape(-1, size)
                h -= b.conj().T@(ref.potential_cm[:, None]*b)
            if include_properties:
                for a in range(3):
                    mixed = np.einsum('si,sin->sn', field.metric_cm[:, :n, n+a], p)
                    tmp = b.conj().T@mixed; c[a] += .5j*(tmp.conj().T-tmp)
                    if dip is not None:
                        dip[a] += b.conj().T@((field.dipole_debye[:, a, None]-(d0[a] if d0 is not None else 0))*b)
                    for axis in range(3):
                        r[a, axis] += b.conj().T@((.5*field.metric_cm[:, n+a, n+axis, None]-(r0[a,axis] if r0 is not None else 0))*b)
        if self.reference is not None:
            u = np.eye(self.rule.size) if transform is None else np.asarray(transform)
            h += u.conj().T@self.reference.matmat(u); s = u.conj().T@u
            if include_properties: r += r0[:, :, None, None]*s
            if dip is not None: dip += d0[:, None, None]*s
        return dict(hamiltonian_cm=h, overlap=s, coriolis_cm=c, rotational_cm=r, dipole_debye=dip)

    def solve(self, roots, *, iterative=False, tolerance_cm=1e-8, minimum_overlap_eigenvalue=1e-9):
        if isinstance(roots, bool) or not isinstance(roots, (int, np.integer)) or not 1 <= roots <= self.rule.size:
            raise ValueError('bounded positive root count required')
        if not np.isfinite(tolerance_cm) or tolerance_cm <= 0 or not 0 < minimum_overlap_eigenvalue < 1:
            raise ValueError('positive solver/overlap tolerances required')
        overlap = self.overlap(); se = np.linalg.eigvalsh(overlap)
        if se.min() < minimum_overlap_eigenvalue*se.max():
            raise ValueError('quadrature overlap is rank deficient; increase quadrature or reduce configurations')
        if iterative and roots < self.rule.size-1:
            l = cholesky(overlap, lower=True); h = self.hamiltonian_operator()
            def back(x): return solve_triangular(l.conj().T, x, lower=False)
            def action(x): return solve_triangular(l, h@back(x), lower=True)
            op = LinearOperator(h.shape, matvec=action, dtype=h.dtype)
            e, u = eigsh(op, k=roots, which='SA', tol=tolerance_cm/max(1., np.linalg.norm(l)),
                v0=np.random.default_rng(1701).normal(size=self.rule.size))
            order = np.argsort(e); e = e[order]; u = back(u[:, order])
        else:
            matrices = self.project(include_properties=False); self.diagnostics['dense_hamiltonian_constructed'] = True
            e, u = eigh(matrices['hamiltonian_cm'], overlap, subset_by_index=(0, roots-1))
        contracted = self.project(transform=u)
        residual = np.linalg.norm(self.hamiltonian_operator()@u-(overlap@u)*e[None, :], axis=0)
        orth = float(np.max(abs(u.conj().T@overlap@u-np.eye(roots))))
        diagnostics = dict(self.diagnostics, eigen_residuals_cm=residual.tolist(), orthogonality_error=orth,
            overlap_smallest_eigenvalue=float(se.min()), quadrature_convergence_certified=False,
            effective_h31_added=False)
        return ContractedRovibStates(e-e[0], u, contracted['coriolis_cm'], contracted['rotational_cm'],
            contracted['dipole_debye'], self.rule.coordinate_id, self.rule._cached_field.provenance, diagnostics)


def contract_internal_axis_parameter_terms(values, momenta, metric_cm, *, active_axis=0):
    """Resident SOP response for one kinetic coordinate and its rho column.

    F=Gvv/2, C=F^-1 GvR/2 and R=GRR/2-C^T F C. F is transformed
    by diag(sqrt(f),1,...) on the selected coordinate, its C row by r,
    and R remains fixed. The determinant changes by the constant f, so
    the normalized physical measure and its momentum connection are fixed.
    Returned terms multiply f-1, sqrt(f)-1, fr-1, sqrt(f)r-1 and fr^2-1.
    No electronic calculation, finite difference or basis response is used.
    """
    u=np.asarray(values);p=np.asarray(momenta);g=np.asarray(metric_cm,float)
    if u.ndim!=2 or p.ndim!=3 or p.shape[0]!=len(u) or p.shape[2]!=u.shape[1]:raise ValueError('Matching normalized values and momenta required')
    d=p.shape[1];a=int(active_axis)
    if a!=active_axis or not 0<=a<d or g.shape!=(len(u),d+3,d+3) or not all(np.all(np.isfinite(x)) for x in (u,p,g)):
        raise ValueError('Valid internal axis and finite matching metric required')
    F=g[:,:d,:d]/2;C=np.linalg.solve(F,g[:,:d,d:]/2);others=[i for i in range(d) if i!=a]
    def scalar(w):return u.conj().T@(w[:,None]*u)
    def mixed(i,w):
        t=p[:,i].conj().T@(w[:,None]*u);return t+t.conj().T
    diagonal=p[:,a].conj().T@(F[:,a,a,None]*p[:,a]);cross=np.zeros_like(diagonal)
    for j in others:
        t=p[:,a].conj().T@(F[:,a,j,None]*p[:,j]);cross+=t+t.conj().T
    lfr=[];ls=[];lsr=[];qfr=np.empty((3,3)+diagonal.shape,complex);qsr=np.empty_like(qfr)
    for i in range(3):
        lfr.append(mixed(a,F[:,a,a]*C[:,a,i]));ls.append(mixed(a,sum((F[:,a,j]*C[:,j,i] for j in others),start=np.zeros(len(u)))))
        lsr.append(sum((mixed(j,F[:,j,a]*C[:,a,i]) for j in others),start=np.zeros_like(diagonal)))
        for j in range(i,3):
            qfr[i,j]=qfr[j,i]=scalar(F[:,a,a]*C[:,a,i]*C[:,a,j])
            w=sum((F[:,a,k]*(C[:,a,i]*C[:,k,j]+C[:,k,i]*C[:,a,j]) for k in others),start=np.zeros(len(u)))
            qsr[i,j]=qsr[j,i]=scalar(w)
    return dict(kinetic_f=diagonal,kinetic_sqrtf=cross,linear_fr=np.array(lfr),linear_sqrtf=np.array(ls),linear_sqrtf_r=np.array(lsr),quadratic_fr2=qfr,quadratic_sqrtf_r=qsr)
