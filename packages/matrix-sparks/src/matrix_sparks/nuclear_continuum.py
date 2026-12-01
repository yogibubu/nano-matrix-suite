"""Nuclear radial continua using the resident FE-DVR and outgoing solvers.

Lengths are bohr, energies hartree, masses electron masses, and times atomic
units. The radial wavefunction has flat dR measure and vanishes at R=0.
Single and coupled asymptotic channels share a constant reduced mass;
the supplied potential matrices and dipole sources must be frozen functions.
No electronic acquisition, interpolation or tail approximation is inferred.
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import trapezoid
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import expm_multiply


class RadialFluxSurface:
    """Exact finite-DVR current across a radial dividing surface.

    Current is i[T,Theta] in the same quadrature measure as the Hamiltonian.
    Only rows coupled across the surface are observed. A supplied fixed
    orthonormal transverse channel basis resolves the current additively;
    asymptotic channel identity and physical convergence remain caller checks.
    Kinetic matrices already include the radial mass. Green-function amplitudes
    and kinetic matrices must use the same energy unit.
    """
    def __init__(self,radii,kinetic,cut,transverse_shape):
        import hashlib
        from scipy.sparse.linalg import LinearOperator
        r=np.asarray(radii,float);t=np.asarray(kinetic)
        shape=tuple(transverse_shape)
        if (r.ndim!=1 or len(r)<2 or not np.isfinite(r).all() or np.any(np.diff(r)<=0)
                or t.shape!=(len(r),len(r)) or not np.isfinite(t).all()
                or not np.allclose(t,t.conj().T,rtol=0,atol=1e-12)
                or not np.isfinite(cut) or not r[0]<cut<r[-1]
                or not shape or any(isinstance(n,bool) or not isinstance(n,(int,np.integer)) or n<1 for n in shape)):
            raise ValueError('Ordered radii, Hermitian radial kinetic matrix, interior surface and product shape required')
        theta=(r>=cut).astype(float)
        full=1j*t*(theta[None,:]-theta[:,None])
        self.rows=np.flatnonzero(np.any(full!=0,axis=1))
        if not len(self.rows):raise ValueError('No kinetic coupling crosses the requested surface')
        self.current_matrix=full[np.ix_(self.rows,self.rows)]
        self.transverse_shape=shape;self.transverse_size=int(np.prod(shape))
        self.full_shape=(len(r),*shape);self.observed_shape=(len(self.rows),*shape)
        def project(x):return np.asarray(x).reshape(self.full_shape)[self.rows].ravel()
        def lift(x):
            out=np.zeros(self.full_shape,dtype=np.asarray(x).dtype)
            out[self.rows]=np.asarray(x).reshape(self.observed_shape)
            return out.ravel()
        self.observation=LinearOperator((int(np.prod(self.observed_shape)),int(np.prod(self.full_shape))),
            matvec=project,rmatvec=lift,dtype=float)
        digest=hashlib.sha256()
        for x in (r,t,np.array([cut]),np.array(shape)):digest.update(np.ascontiguousarray(x).tobytes())
        self.identity='radial-current:'+digest.hexdigest()

    def currents(self,amplitudes,*,channel_functions=None):
        """Return current per energy and transverse channel, without clipping.

        An incomplete channel basis yields partial currents only. For a
        complete unitary basis their sum equals the unpartitioned current.
        Negative values are retained for backflow/reflection diagnostics.
        """
        q=np.asarray(amplitudes)
        if q.ndim==1:q=q[None,:]
        if q.ndim!=2 or q.shape[1]!=self.observation.shape[0] or not np.isfinite(q).all():
            raise ValueError('Finite observed coefficient rows required')
        q=q.reshape(len(q),len(self.rows),self.transverse_size)
        if channel_functions is not None:
            u=np.asarray(channel_functions)
            if (u.ndim!=2 or u.shape[0]!=self.transverse_size or not 0<u.shape[1]<=u.shape[0]
                    or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(u.shape[1]),rtol=0,atol=1e-10)):
                raise ValueError('Orthonormal transverse channels in the same measure required')
            q=q@u.conj()
        return np.einsum('erc,rs,esc->ec',q.conj(),self.current_matrix,q,optimize=True).real

class RadialSurfaceTrace:
    """Physical value/derivative current in any fixed flat-measure radial basis.

    ``values`` and ``derivatives`` evaluate radial coefficients at one surface.
    Fixed orthonormal transverse channels resolve Im(psi* dpsi/dR)/mass.
    Complete channel sums are invariant to their unitary rotation.
    """
    def __init__(self,values,derivatives,*,mass,transverse_shape,radial_axis=0):
        import hashlib
        from scipy.sparse.linalg import LinearOperator
        v=np.asarray(values,float);d=np.asarray(derivatives,float);shape=tuple(transverse_shape)
        if (v.ndim!=1 or len(v)<2 or d.shape!=v.shape or not np.isfinite(v).all()
                or not np.isfinite(d).all() or not np.isfinite(mass) or mass<=0
                or not shape or any(isinstance(n,bool) or not isinstance(n,(int,np.integer)) or n<1 for n in shape)):
            raise ValueError('Compatible radial traces, positive mass and transverse shape required')
        if isinstance(radial_axis,bool) or not isinstance(radial_axis,(int,np.integer)) or not 0<=radial_axis<=len(shape):
            raise ValueError('Radial axis must index the full product space')
        full_shape=list(shape);full_shape.insert(radial_axis,len(v));full_shape=tuple(full_shape)
        self.mass=float(mass);self.size=int(np.prod(shape));self.radial_size=len(v)
        def project(x):
            q=np.moveaxis(np.asarray(x).reshape(full_shape),radial_axis,0).reshape(len(v),self.size)
            return np.stack((v@q,d@q)).ravel()
        def lift(x):
            q=np.asarray(x).reshape(2,self.size)
            value=(v[:,None]*q[0]+d[:,None]*q[1]).reshape((len(v),)+shape)
            return np.moveaxis(value,0,radial_axis).ravel()
        self.observation=LinearOperator((2*self.size,len(v)*self.size),matvec=project,rmatvec=lift,dtype=float)
        digest=hashlib.sha256()
        for a in (v,d,np.array([mass]),np.array(shape)):digest.update(np.ascontiguousarray(a).tobytes())
        if radial_axis:digest.update(('|axis:'+str(radial_axis)).encode())
        self.identity='radial-trace:'+digest.hexdigest()

    def currents(self,amplitudes,*,channel_functions=None):
        q=np.asarray(amplitudes)
        if q.ndim==1:q=q[None,:]
        if q.ndim!=2 or q.shape[1]!=2*self.size or not np.isfinite(q).all():
            raise ValueError('Finite radial value/derivative amplitudes required')
        q=q.reshape(len(q),2,self.size)
        return radial_channel_currents(q[:,0],q[:,1],mass=self.mass,channel_functions=channel_functions)


def radial_channel_currents(values,derivatives,*,mass,channel_functions=None):
    """Resolve flat-measure value/derivative traces in fixed internal channels."""
    v=np.asarray(values);d=np.asarray(derivatives)
    if v.ndim==1:v=v[None,:];d=d[None,:]
    if (v.ndim!=2 or d.shape!=v.shape or not np.isfinite(v).all() or not np.isfinite(d).all()
            or not np.isfinite(mass) or mass<=0):
        raise ValueError('Finite matching traces and positive radial mass required')
    if channel_functions is not None:
        u=np.asarray(channel_functions)
        if (u.ndim!=2 or u.shape[0]!=v.shape[1] or not 0<u.shape[1]<=v.shape[1]
                or not np.isfinite(u).all() or not np.allclose(u.conj().T@u,np.eye(u.shape[1]),rtol=0,atol=1e-10)):
            raise ValueError('Orthonormal transverse channels in the original measure required')
        v=v@u.conj();d=d@u.conj()
    return (v.conj()*d).imag/mass


from .continuum.fedvr import assemble_fedvr
from .continuum.radial import free_boundary
from .continuum.spectral import ContinuumResult, SpectralRMatrixBackend
from .continuum.resolvent import SparseResolventBackend


@dataclass(frozen=True)
class NuclearRadialModel:
    """Mass-scaled operators: H_scaled = mass * (H - asymptote)."""
    operators: object
    reduced_mass: float
    asymptote: float

    @property
    def source_norms(self):
        return np.sum(abs(self.operators.sources)**2, axis=0)

    def outgoing(self, *, method='spectral'):
        """Prepare a resident solver; preserve all finite-space eigenpairs."""
        constructors = {'spectral': SpectralRMatrixBackend, 'sparse': SparseResolventBackend}
        if method not in constructors:
            raise ValueError('Choose spectral or sparse outgoing solver')
        o = self.operators
        return NuclearOutgoing(self, constructors[method](
            o.hamiltonian, o.overlap, o.boundary, o.sources))


def nuclear_radial_model(breakpoints, potential, source, *, reduced_mass,
                         asymptote, order=10):
    """Assemble one radial channel with an explicitly constant exterior.

    potential(R) -> (nodes,), source(R) -> (nodes,sources). The caller must
    establish that potential equals asymptote outside the matching radius.
    Samples at the edge are checked; this is not a proof of an unknown tail.
    """
    mass, threshold = float(reduced_mass), float(asymptote)
    if not np.isfinite(mass) or mass <= 0 or not np.isfinite(threshold):
        raise ValueError('Finite positive reduced mass and finite asymptote required')
    edge = np.asarray(potential(np.array([float(breakpoints[-1])])), dtype=float)
    if edge.shape != (1,) or not np.isfinite(edge[0]) or abs(edge[0]-threshold) > 1e-10:
        raise ValueError('Potential must reach its declared constant asymptote at the boundary')
    def scaled_potential(r):
        v = np.asarray(potential(r))
        if np.iscomplexobj(v) or v.shape != r.shape:
            raise ValueError('Potential must return one real value per radial node')
        return (mass*(v-threshold))[:, None, None]
    def radial_source(r):
        d = np.asarray(source(r))
        if d.ndim != 2 or d.shape[0] != len(r):
            raise ValueError('Source must return (nodes,sources)')
        return d[:, None, :]
    operators = assemble_fedvr(breakpoints, [0], scaled_potential,
                              source=radial_source, order=order)
    return NuclearRadialModel(operators, mass, threshold)


@dataclass
class NuclearOutgoing:
    model: NuclearRadialModel
    backend: object

    def evaluate(self, total_energy):
        """Return delta(E-E') normalized nuclear amplitudes, no broadening.

        Multiplication by sqrt(mass) converts delta(mass*E-mass*E') to
        physical energy normalization. The scattering matrix is unchanged.
        """
        energy = float(total_energy)
        kinetic = energy-self.model.asymptote
        if not np.isfinite(energy) or kinetic <= 0:
            raise ValueError('An explicitly open nuclear channel is required')
        scaled = self.model.reduced_mass*kinetic
        result = self.backend.evaluate(scaled, free_boundary(
            scaled, self.model.operators.radius, [0]))
        scale = np.sqrt(self.model.reduced_mass)
        return ContinuumResult(energy, scale*result.amplitudes, result.scattering,
                               scale*result.boundary_values, result.used_pole_fallback)


def nuclear_source_correlation(model, times, *, absorber_start,
                               absorber_strength, absorber_power=4,
                               maximum_workspace_bytes=64*1024**2):
    """Propagate the identical source with an explicit outer absorber.

    The outer DVR endpoint is removed (Dirichlet); the inner FE-DVR operator
    and source are retained. Absorber/domain/time convergence is a separate
    requirement. Returned values are correlations of each source with itself.
    Absorption is numerical and is not an electronic lifetime or linewidth.
    """
    t = np.asarray(times, dtype=float)
    o = model.operators
    r = o.basis.nodes[:-1]
    start, strength = float(absorber_start), float(absorber_strength)
    if (t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t)) or t[0] != 0
            or np.any(np.diff(t) <= 0) or not np.allclose(np.diff(t), t[1]-t[0])
            or not np.isfinite(start) or not 0 < start < o.radius
            or not np.isfinite(strength) or strength <= 0
            or isinstance(absorber_power, bool) or int(absorber_power) != absorber_power
            or absorber_power < 2):
        raise ValueError('Uniform times starting at zero and an explicit positive outer absorber required')
    d = o.sources[:-1]
    lost_source = np.sum(abs(o.sources[r.size:])**2, axis=0)
    outer_source = np.sum(abs(d[r >= start])**2, axis=0)
    if np.any(lost_source+outer_source > 1e-10*np.maximum(model.source_norms, 1e-30)):
        raise ValueError('The source must be localized inside the nonabsorbing region')
    cap = strength*(np.maximum(r-start, 0)/(o.radius-start))**int(absorber_power)
    h = csc_matrix(o.hamiltonian[:-1, :-1]/model.reduced_mass)
    h += diags(model.asymptote-1j*cap)
    generator = -1j*h
    # Keep only a bounded propagation block, not all wavefunctions at all times.
    if (isinstance(maximum_workspace_bytes, bool) or not isinstance(maximum_workspace_bytes, int)
            or maximum_workspace_bytes < 1):
        raise ValueError('Positive integer propagation workspace required')
    block = min(256, maximum_workspace_bytes//max(1, 16*d.size)-2)
    if block < 1:
        raise MemoryError('Propagation vectors exceed the declared workspace')
    correlation = np.empty((len(t), d.shape[1]), dtype=complex)
    norms = np.empty((len(t), d.shape[1]))
    state = d.astype(complex)
    correlation[0] = np.sum(d.conj()*state, axis=0)
    norms[0] = np.sum(abs(state)**2, axis=0)
    trace = generator.diagonal().sum()
    for begin in range(1, len(t), block):
        end = min(begin+block, len(t))
        count = end-begin
        waves = expm_multiply(generator, state, start=0, stop=count*(t[1]-t[0]),
                              num=count+1, endpoint=True, traceA=trace)
        correlation[begin:end] = np.einsum('ij,tij->tj', d.conj(), waves[1:])
        norms[begin:end] = np.sum(abs(waves[1:])**2, axis=1)
        state = waves[-1].copy()
    return dict(times=t, correlation=correlation, propagated_norms=norms,
                source_norms=model.source_norms, final_norms=norms[-1],
                absorber_start=start, absorber_strength=strength,
                absorber_power=int(absorber_power))


def nuclear_density_from_correlation(times, correlation, total_energies):
    """One-sided transform Re integral exp(iEt) C(t) dt / pi.

    No clipping, artificial damping or normalization is added. Negative
    values diagnose insufficient propagation, quadrature or absorption.
    """
    t = np.asarray(times, dtype=float)
    c = np.asarray(correlation)
    e = np.asarray(total_energies, dtype=float)
    if (t.ndim != 1 or len(t)<2 or t[0]!=0 or np.any(np.diff(t)<=0)
            or c.ndim != 2 or c.shape[0] != len(t) or e.ndim != 1
            or not np.all(np.isfinite(t)) or not np.all(np.isfinite(c))
            or not np.all(np.isfinite(e))):
        raise ValueError('Finite compatible times, correlations and energy vector required')
    output = np.empty((len(e), c.shape[1]))
    for begin in range(0, len(e), 64):
        phase = np.exp(1j*e[begin:begin+64, None]*t)
        output[begin:begin+64] = np.real(trapezoid(
            phase[:, :, None]*c[None, :, :], x=t, axis=1))/np.pi
    return output


def photodissociation_cross_section(photon_energies, spectral_density,
                                    *, polarization_factor):
    """Cross sections in a0^2, with an explicit angular/polarization factor.

    For one Cartesian dipole of an isotropic sample the factor is 1/3.
    Electronic degeneracy and rotational line factors belong to the supplied
    physical operator; they are never inserted automatically.
    """
    from scipy.constants import alpha
    w, density = np.asarray(photon_energies, float), np.asarray(spectral_density, float)
    factor = float(polarization_factor)
    if (w.ndim != 1 or density.ndim not in (1,2) or len(density) != len(w)
            or not np.all(np.isfinite(w)) or np.any(w <= 0)
            or not np.all(np.isfinite(density)) or not np.isfinite(factor) or factor <= 0):
        raise ValueError('Positive photon energies and explicit polarization factor required')
    return 4*np.pi**2*alpha*factor*w.reshape((-1,)+(1,)*(density.ndim-1))*density


def bound_state_dipole_source(model, initial_potential, transition_dipole,
                              *, initial_asymptote, state_index=0):
    """Prepare mu(R)*chi_i(R) in the same mass/coordinate FE-DVR measure.

    initial_potential and transition_dipole are frozen callables evaluated at
    the resident nodes. No harmonic wavefunction or constant dipole is assumed.
    The outer endpoint is Dirichlet for the bound state. The requested state
    must lie strictly below the explicitly supplied initial dissociation limit.
    """
    from dataclasses import replace
    from scipy.linalg import eigh
    threshold = float(initial_asymptote)
    if (not np.isfinite(threshold) or isinstance(state_index, bool)
            or not isinstance(state_index, (int, np.integer)) or state_index < 0):
        raise ValueError('Finite initial asymptote and nonnegative integer state index required')
    o = model.operators
    r = o.basis.nodes
    potential, dipole = np.asarray(initial_potential(r)), np.asarray(transition_dipole(r))
    if (np.iscomplexobj(potential) or potential.shape != r.shape
            or not np.all(np.isfinite(potential)) or np.iscomplexobj(dipole)
            or dipole.ndim != 2 or dipole.shape[0] != len(r) or dipole.shape[1] < 1
            or not np.all(np.isfinite(dipole)) or state_index >= len(r)-1):
        raise ValueError('Matching finite real potential and (nodes,operators) transition dipole required')
    h = o.basis.kinetic()[:-1, :-1]/model.reduced_mass + np.diag(potential[:-1])
    values, vectors = eigh(h, subset_by_index=[int(state_index), int(state_index)])
    energy = float(values[0])
    if energy >= threshold:
        raise ValueError('The requested initial state is not bound below its asymptote')
    coefficients = np.r_[vectors[:, 0], 0.]
    pivot = np.argmax(abs(coefficients))
    if coefficients[pivot] < 0:
        coefficients = -coefficients
    sources = coefficients[:, None]*dipole
    return dict(initial_energy=energy, initial_coefficients=coefficients,
                model=replace(model, operators=replace(o, sources=sources)))


@dataclass(frozen=True)
class NuclearChannelResult:
    total_energy: float
    open_channels: np.ndarray
    amplitudes: np.ndarray
    scattering: np.ndarray
    boundary_values: np.ndarray
    used_pole_fallback: bool


@dataclass(frozen=True)
class CoupledNuclearRadialModel:
    """A fixed internal-state basis with explicit diagonal fragment limits.

    Contracted potential and source functions are supplied by the existing
    internal nuclear owners. This class neither recomputes internal states
    nor inserts perturbative corrections. Coordinate-dependent channel-basis
    derivatives and noncentrifugal exterior tails require their own operators.
    """
    operators: object
    reduced_mass: float
    thresholds: np.ndarray
    angular_momenta: np.ndarray
    radial_origin: float

    def outgoing(self, *, method='spectral', radial_ordering=False,
                 permutation='MMD_AT_PLUS_A'):
        constructors = {'spectral': SpectralRMatrixBackend, 'sparse': SparseResolventBackend}
        if method not in constructors:
            raise ValueError('Choose spectral or sparse outgoing solver')
        o = self.operators
        from scipy.sparse import issparse
        if method == 'spectral' and issparse(o.hamiltonian):
            raise ValueError('Sparse assembly requires the sparse outgoing solver')
        h, overlap, boundary, sources = o.hamiltonian, o.overlap, o.boundary, o.sources
        if not isinstance(radial_ordering, bool):
            raise ValueError('Explicit Boolean radial ordering required')
        if radial_ordering:
            if method != 'sparse':
                raise ValueError('Radial product ordering is provided for the sparse solver')
            nr, nc = o.basis.size, len(self.thresholds)
            indices = np.arange(nr*nc).reshape(nc,nr).T.ravel()
            h = csc_matrix(h)[indices,:][:,indices]
            overlap = csc_matrix(overlap)[indices,:][:,indices]
            boundary = csc_matrix(boundary)[indices,:]
            sources = sources[indices]
        options = dict(permutation=permutation) if method == 'sparse' else {}
        return CoupledNuclearOutgoing(self, constructors[method](
            h, overlap, boundary, sources, **options))


def coupled_nuclear_radial_model(breakpoints, potential_matrix, source, *,
                                 reduced_mass, thresholds, order=10,
                                 storage="dense", maximum_matrix_bytes=256*1024**2,
                                 angular_momenta=None, radial_origin=0.):
    """Assemble coupled fragment channels from frozen contracted functions.

    potential_matrix(R) -> (nodes,channels,channels), source(R) ->
    (nodes,channels,operators). All channels share the declared radial mass.
    Thresholds retain the caller's absolute energy zero. At the matching
    radius the supplied matrix must reach diag(thresholds). The declared
    centrifugal terms are inserted separately, once, at physical radius
    R = radial_origin + grid_coordinate, and retained in the exterior waves.
    Closed channels
    are retained inside the Hamiltonian, including their virtual effects.
    """
    mass = float(reduced_mass)
    limits = np.array(thresholds, dtype=float, copy=True)
    if (not np.isfinite(mass) or mass <= 0 or limits.ndim != 1 or not len(limits)
            or not np.all(np.isfinite(limits))):
        raise ValueError('Finite mass and explicit finite channel thresholds required')
    origin = float(radial_origin)
    raw_l = np.zeros(len(limits)) if angular_momenta is None else np.asarray(angular_momenta)
    if (not np.isfinite(origin) or origin < 0 or raw_l.shape != limits.shape
            or not np.all(np.isfinite(raw_l)) or np.any(raw_l < 0)
            or np.any(raw_l != np.floor(raw_l))):
        raise ValueError('Nonnegative physical radial origin and integer channel angular momenta required')
    momenta = raw_l.astype(int, copy=True)
    def scaled(r):
        value = mass*np.asarray(potential_matrix(r))
        if np.any(momenta):
            value = value.copy()
            index = np.arange(len(limits))
            value[:,index,index] += momenta*(momenta+1)/(2*(np.asarray(r)[:,None]+origin)**2)
        return value
    edge = np.asarray(potential_matrix(np.array([float(breakpoints[-1])])))
    if (edge.shape != (1, len(limits), len(limits)) or not np.all(np.isfinite(edge))
            or not np.allclose(edge[0], np.diag(limits), rtol=0, atol=1e-10)):
        raise ValueError('The contracted matrix must reach its diagonal fragment thresholds')
    if storage == 'dense':
        operators = assemble_fedvr(breakpoints, np.zeros(len(limits), dtype=int),
                                  scaled, source=source, order=order)
    elif storage == 'sparse':
        from scipy.sparse import eye, kron, block_diag
        from .continuum.fedvr import FiniteElementDVR
        from .continuum.radial import RadialOperators
        radial = FiniteElementDVR(breakpoints, order=order)
        nc, nr = len(limits), radial.size
        estimate = 64*nr*nr + 64*nr*nc*nc + 32*nr*nc*order
        if (isinstance(maximum_matrix_bytes, bool) or not isinstance(maximum_matrix_bytes, int)
                or maximum_matrix_bytes < 1 or estimate > maximum_matrix_bytes):
            raise MemoryError('Coupled radial matrix exceeds the declared assembly workspace')
        v = np.asarray(scaled(radial.nodes))
        if (np.iscomplexobj(v) or v.shape != (nr,nc,nc) or not np.all(np.isfinite(v))
                or not np.allclose(v,v.swapaxes(1,2),rtol=1e-12,atol=1e-13)):
            raise ValueError('Finite real symmetric contracted channel matrices required')
        d = np.asarray(source(radial.nodes))
        if (np.iscomplexobj(d) or d.ndim != 3 or d.shape[:2] != (nr,nc)
                or not np.all(np.isfinite(d))):
            raise ValueError('Finite real (nodes,channels,sources) required')
        # Assemble local blocks in node-major order, then use the resident
        # channel-major convention without a dense product-space matrix.
        node_matrix = block_diag(list(v),format='csc')
        permutation = np.arange(nr*nc).reshape(nr,nc).T.ravel()
        h = kron(eye(nc),csc_matrix(radial.kinetic()),format='csc')
        h += node_matrix[permutation,:][:,permutation]
        b = kron(eye(nc),csc_matrix(radial.boundary[:,None]),format='csc')
        d = (np.sqrt(radial.weights)[:,None,None]*d).transpose(1,0,2).reshape(nc*nr,-1)
        operators = RadialOperators(h,eye(nc*nr,format='csc'),b,d,radial.radius,radial)
    else:
        raise ValueError('Choose explicit dense or sparse radial assembly')
    limits.setflags(write=False)
    momenta.setflags(write=False)
    return CoupledNuclearRadialModel(operators, mass, limits, momenta, origin)


@dataclass
class CoupledNuclearOutgoing:
    model: CoupledNuclearRadialModel
    backend: object

    def _channel_boundary(self, total_energy):
        """Energy-normalized open amplitudes with decaying closed channels.

        Closed channels have F=F'=0 and the logarithmic derivative of
        the decaying reduced modified spherical Bessel function, hence no incoming flux. Only the open-open block is returned as a scattering matrix.
        An exact-threshold channel has zero outgoing phase space and is kept
        with its limiting centrifugal logarithmic derivative, not counted as open.
        """
        from .continuum.spectral import BoundaryWaves
        e = float(total_energy)
        if not np.isfinite(e):
            raise ValueError('Finite total energy required')
        mass = self.model.reduced_mass
        kinetic = mass*(e-self.model.thresholds)
        opened = np.flatnonzero(kinetic > 0)
        if not len(opened):
            raise ValueError('At least one explicitly open fragment channel required')
        n = len(kinetic)
        f, g, fp, gp = np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n)
        for i in opened:
            waves = free_boundary(kinetic[i], self.model.operators.radius+self.model.radial_origin,
                                  [self.model.angular_momenta[i]])
            f[i], g[i], fp[i], gp[i] = (float(v[0]) for v in (
                waves.regular, waves.irregular, waves.regular_derivative, waves.irregular_derivative))
        closed = kinetic <= 0
        # Reduced modified spherical Bessel functions have an exact finite
        # positive inverse-radius polynomial for integer angular momentum.
        # Logarithmic evaluation also covers very weakly closed channels.
        from scipy.special import gammaln, logsumexp
        radius = self.model.operators.radius+self.model.radial_origin
        for i in np.flatnonzero(closed):
            ell = int(self.model.angular_momenta[i]);kappa = np.sqrt(-2*kinetic[i])
            if kappa == 0:
                gp[i] = -ell/radius
            elif ell == 0:
                gp[i] = -kappa
            else:
                m = np.arange(ell+1)
                terms = (gammaln(ell+m+1)-gammaln(m+1)-gammaln(ell-m+1)
                         -m*np.log(2*kappa*radius))
                weights = np.exp(terms-logsumexp(terms))
                gp[i] = -kappa-np.dot(m,weights)/radius
        return e, mass, opened, BoundaryWaves(f, g, fp, gp)

    def evaluate(self, total_energy):
        """Full open scattering matrix and optical amplitudes for flux audits."""
        e, mass, opened, waves = self._channel_boundary(total_energy)
        value = self.backend.evaluate(mass*e, waves)
        return NuclearChannelResult(e, opened, np.sqrt(mass)*value.amplitudes[:, opened],
            value.scattering[np.ix_(opened, opened)],
            np.sqrt(mass)*value.boundary_values[:, opened], value.used_pole_fallback)

    def evaluate_amplitudes(self, total_energy):
        """Reuse transposed-source solves when only optical strengths are needed.

        Returns (open channel indices, physical amplitudes). The resident
        sparse backend avoids solving all incoming channel columns; no source,
        closed channel or term of the Hamiltonian is discarded.
        """
        e, mass, opened, waves = self._channel_boundary(total_energy)
        if hasattr(self.backend, 'evaluate_amplitudes'):
            value = self.backend.evaluate_amplitudes(mass*e, waves)
        else:
            value = self.backend.evaluate(mass*e, waves).amplitudes
        return opened, np.sqrt(mass)*value[:, opened]


def coupled_nuclear_source_correlation(model, times, *, absorber_start,
                                      absorber_strength, absorber_power=4,
                                      maximum_workspace_bytes=64*1024**2):
    """TD correlation and absorbed wavepacket weights in fixed fragment channels.

    The same sparse FE-DVR matrix used for outgoing TI solves is propagated.
    Integrated absorbed weights describe the optically prepared wavepacket;
    they are not energy-resolved branching ratios. The caller must place the
    absorber where the fragment channels have decoupled, and converge its
    position, extent and strength before using those weights physically.
    """
    from scipy.sparse import issparse
    if not isinstance(model, CoupledNuclearRadialModel):
        raise TypeError('A fixed-channel nuclear radial model is required')
    t = np.asarray(times, float)
    start, strength = float(absorber_start), float(absorber_strength)
    o = model.operators
    if (t.ndim!=1 or len(t)<2 or t[0]!=0 or not np.all(np.isfinite(t))
            or np.any(np.diff(t)<=0) or not np.allclose(np.diff(t),t[1]-t[0])
            or not np.isfinite(start) or not 0<start<o.radius
            or not np.isfinite(strength) or strength<=0
            or isinstance(absorber_power,bool) or int(absorber_power)!=absorber_power or absorber_power<2):
        raise ValueError('Uniform times and an explicit positive exterior absorber required')
    nr, nc = o.basis.size, len(model.thresholds)
    retained = np.arange(nc*nr).reshape(nc,nr)[:,:-1].ravel()
    r = o.basis.nodes[:-1]
    source = o.sources.reshape(nc,nr,-1)
    if np.any(np.sum(abs(source[:,np.r_[r>=start,True]])**2,axis=(0,1)) >
              1e-10*np.maximum(np.sum(abs(source)**2,axis=(0,1)),1e-30)):
        raise ValueError('The optical source must lie inside the nonabsorbing region')
    h = csc_matrix(o.hamiltonian) if not issparse(o.hamiltonian) else o.hamiltonian
    h = h[retained,:][:,retained]/model.reduced_mass
    d = o.sources[retained]
    cap = strength*(np.maximum(r-start,0)/(o.radius-start))**int(absorber_power)
    generator = -1j*(h-diags(1j*np.tile(cap,nc)))
    if (isinstance(maximum_workspace_bytes,bool) or not isinstance(maximum_workspace_bytes,int)
            or maximum_workspace_bytes<1):
        raise ValueError('Positive integer propagation workspace required')
    block = min(128,maximum_workspace_bytes//max(1,16*d.size)-2)
    if block<1:
        raise MemoryError('Coupled propagation exceeds the declared vector workspace')
    ns=d.shape[1]
    correlations=np.empty((len(t),ns),complex)
    norms=np.empty((len(t),ns))
    absorption_rate=np.empty((len(t),nc,ns))
    def record(begin,values):
        stop=begin+len(values)
        correlations[begin:stop]=np.einsum('ij,tij->tj',d.conj(),values)
        probability=abs(values.reshape(len(values),nc,nr-1,ns))**2
        norms[begin:stop]=np.sum(probability,axis=(1,2))
        absorption_rate[begin:stop]=2*np.einsum('r,tcrs->tcs',cap,probability)
    state=d.astype(complex);record(0,state[None])
    trace=generator.diagonal().sum()
    for begin in range(1,len(t),block):
        stop=min(begin+block,len(t));count=stop-begin
        waves=expm_multiply(generator,state,start=0,stop=count*(t[1]-t[0]),
            num=count+1,endpoint=True,traceA=trace)
        record(begin,waves[1:]);state=waves[-1].copy()
    absorbed=trapezoid(absorption_rate,x=t,axis=0)
    return dict(times=t,correlation=correlations,propagated_norms=norms,
        absorbed_wavepacket_weights=absorbed,final_norms=norms[-1],source_norms=norms[0],
        norm_balance_error=np.sum(absorbed,axis=0)+norms[-1]-norms[0],
        interpretation='channel-integrated absorbed wavepacket weights, not energy-resolved yields',
        absorber_start=start,absorber_strength=strength,absorber_power=int(absorber_power))
