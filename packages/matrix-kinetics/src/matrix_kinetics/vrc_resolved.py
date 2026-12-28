"""Semiclassical rigid-fragment VRC flux resolved in energy and total J.

Conditioning the complete momentum measure on its three conserved angular
components uses the locked inertia B=I_A+I_B+mu(R^2 1-RR^T), not an orbital
centrifugal correction. Magnetic degeneracy is the angular-vector shell
measure; no extra (2J+1) is inserted. Internal quantum spectra can be convolved
through the existing ROVIB statistical owner afterwards.
"""
from dataclasses import dataclass
import numpy as np
from scipy.constants import atomic_mass, h, hbar, c, Boltzmann
from scipy.special import gamma
from scipy.stats import qmc
from .vrc_tst import HARTREE_J

CM_J = h*c*100


def _rotational_measure(fragment):
    x=fragment.coordinates_angstrom*1e-10
    moments=np.linalg.eigvalsh((np.eye(3)*np.sum(fragment.masses_amu[:,None]*x*x)
        -np.einsum('a,ai,aj->ij',fragment.masses_amu,x,x))*atomic_mass)
    active=moments[moments > max(float(moments[-1]),1e-100)*1e-12]
    if len(active)==0:return 0,1.
    if len(active)==2:return 2,8*np.pi**2*float(np.mean(active))/h**2
    return 3,8*np.pi**2*(2*np.pi)**1.5*np.sqrt(np.prod(active))/h**3


def rigid_partition_per_cm3(fragment_a, fragment_b, temperatures_kelvin):
    """Relative translational times classical rigid-rotor partition per cm3.

    Fragments are labeled, with symmetry and electronic factors equal to one;
    explicitly supplied internal spectra must use the same convention.
    """
    t=np.asarray(temperatures_kelvin,float)
    if np.any(~np.isfinite(t)) or np.any(t<=0):raise ValueError('positive temperatures required')
    ma,mb=sum(fragment_a.masses_amu),sum(fragment_b.masses_amu)
    mu=atomic_mass*ma*mb/(ma+mb)
    da,qa=_rotational_measure(fragment_a);db,qb=_rotational_measure(fragment_b)
    return (2*np.pi*mu/h**2)**1.5*qa*qb*(Boltzmann*t)**((3+da+db)/2)*1e-6


def positive_power_sum(energy_cm, thresholds_cm, weights, exponent):
    """Weighted threshold powers, no energy-by-sample dense allocation.

    Integer powers use cumulative moments and binary search; fractional
    powers use bounded chunks. All weights must be nonnegative.
    """
    e=np.asarray(energy_cm,float);v=np.asarray(thresholds_cm,float);w=np.asarray(weights,float)
    if (e.ndim!=1 or v.ndim!=1 or w.shape!=v.shape or not len(v)
            or np.any(w<0) or not all(np.all(np.isfinite(a)) for a in (e,v,w))
            or not np.isfinite(exponent) or exponent<0):raise ValueError('finite threshold measure required')
    if exponent in (0.,1.,2.,3.):
        from math import comb
        order=np.argsort(v);v=v[order];w=w[order];index=np.searchsorted(v,e,side='left')
        # Offset thresholds to reduce cancellation near their onset.
        offset=float(v[0]);v=v-offset;e=e-offset
        result=np.zeros(len(e));n=int(exponent)
        for k in range(n+1):
            moment=np.r_[0.,np.cumsum(w*v**k)]
            result+=(-1)**k*comb(n,k)*e**(n-k)*moment[index]
        return np.maximum(result,0.)
    result=np.zeros(len(e))
    for start in range(0,len(v),256):
        positive=np.maximum(e[:,None]-v[None,start:start+256],0.)
        result+=positive**exponent@w[start:start+256]
    return result


def _shell_crossings(lower, upper):
    """Flatten only sample/energy pairs whose radial shell is partly open."""
    counts = upper - lower
    samples = np.repeat(np.arange(len(counts)), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    energies = np.repeat(lower, counts) + np.arange(len(samples)) - first
    return samples, energies


def _shell_moments(lower):
    # Differences of t^3/3, t^5/5 and t^7/7 across [lower, lower+1].
    return (lower**2 + lower + 1/3,
            lower**4 + 2*lower**3 + 2*lower**2 + lower + 1/5,
            lower**6 + 3*lower**5 + 5*lower**4 + 5*lower**3
            + 3*lower**2 + lower + 1/7)


def _polynomial_shell_sum(energy, potential, centrifugal, weights, j, exponent):
    """Integrate t² [E-V-c t²]_+^n on [J,J+1], with t=|J|/hbar."""
    lower, upper = float(j), float(j) + 1.
    m2, m4, m6 = _shell_moments(lower)
    lo = np.searchsorted(energy, potential + centrifugal * lower**2, side='right')
    hi = np.searchsorted(energy, potential + centrifugal * upper**2)
    # Histogram coefficient increments at the first fully open grid point.
    # Center the polynomial at the earliest such point to reduce cancellation.
    result = np.zeros_like(energy)
    full = hi < len(energy)
    if np.any(full):
        first = int(hi[full].min())
        origin = energy[first]
        index, weight = hi[full] - first, weights[full]
        v, c = potential[full] - origin, centrifugal[full]
        x = energy[first:] - origin
        def accumulate(values):
            return np.cumsum(np.bincount(index, weight * values, minlength=len(x)))
        linear = m2 * v + m4 * c
        if exponent == 1:
            result[first:] = x * accumulate(m2) - accumulate(linear)
        else:
            result[first:] = (x**2 * accumulate(m2) - 2*x*accumulate(linear)
                              + accumulate(v*v*m2 + 2*v*c*m4 + c*c*m6))
    # A partial shell ends at t*=sqrt((E-V)/c). With y=1-t/t*, the
    # integrand is proportional to y^n(2-y)^n(1-y)^2. Evaluate its
    # primitive in y to retain accuracy arbitrarily near the opening.
    crossing = np.flatnonzero(hi > lo)
    for block in np.array_split(crossing, 1 + len(crossing)//1024):
        sample, index = _shell_crossings(lo[block], hi[block])
        sample = block[sample]
        excess = energy[index] - potential[sample]
        c = centrifugal[sample]
        stop = np.sqrt(excess / c)
        y = (excess - c*lower**2) / (c*stop*(stop+lower))
        if exponent == 1:
            primitive = y*y*(1 + y*(-5/3 + y*(1 - y/5)))
        else:
            primitive = y**3*(4/3 + y*(-3 + y*(13/5 + y*(-1 + y/7))))
        value = weights[sample] * stop**3 * excess**exponent * primitive
        result += np.bincount(index, value, minlength=len(energy))
    return np.maximum(result, 0.)


def _polar_shell_sum(energy, coefficient, weights, j):
    """Integrate the analytic separated-limit polar average over one J shell."""
    lower, upper = float(j), float(j) + 1.
    m2, m4, m6 = _shell_moments(lower)
    lo = np.searchsorted(energy, coefficient * lower**2, side='right')
    hi = np.searchsorted(energy, coefficient * upper**2)
    tail_weight = weights / np.sqrt(coefficient)
    x = np.maximum(energy, 0.)
    def cumulative(index, values):
        return np.cumsum(np.bincount(index, values, minlength=len(x)+1))
    suffix = cumulative(lo, tail_weight)
    result = (4/15 * (2*lower+1)) * x**2.5 * (suffix[-1] - suffix[:-1])
    result += (x*x*m2*cumulative(hi, weights)[:-1]
               - (2/3)*x*m4*cumulative(hi, weights*coefficient)[:-1]
               + m6/5*cumulative(hi, weights*coefficient**2)[:-1])
    crossing = np.flatnonzero(hi > lo)
    for block in np.array_split(crossing, 1 + len(crossing)//1024):
        sample, index = _shell_crossings(lo[block], hi[block])
        sample = block[sample]
        c = coefficient[sample]
        e = energy[index]
        stop = np.sqrt(e / c)
        # Below the opening the angular polynomial is fully sampled.
        below = (e*e*(stop**3-lower**3)/3 - 2*e*c*(stop**5-lower**5)/15
                 + c*c*(stop**7-lower**7)/35)
        above = 4/15 * e**2.5 * (upper-stop)*(upper+stop) / np.sqrt(c)
        result += np.bincount(index, weights[sample]*(below+above), minlength=len(energy))
    return np.maximum(result, 0.)


@dataclass(frozen=True)
class ResolvedSurfaceFlux:
    energy_cm: np.ndarray
    j: np.ndarray
    crp: np.ndarray  # [J,E], integrated shells [hbar*J,hbar*(J+1)]
    standard_error: np.ndarray
    reference: str
    provenance: dict
    replicate_crp: np.ndarray | None = None
    replicate_contact_crp: np.ndarray | None = None

    def as_microcanonical_flux(self):
        from .master_equation.molecular_inputs import ResolvedMicrocanonicalFlux
        return ResolvedMicrocanonicalFlux(np.tile(self.energy_cm,len(self.j)),
            np.repeat(self.j,len(self.energy_cm)),self.crp.ravel(),self.reference,
            ('relative_translation','fragment_rotation'),self.provenance)


def resolved_surface_flux(engine, facets, energy_cm, j, *, reference, seed=0, power=10,
                          replicates=4, shell_order=2, separated_asymptote=False,
                          angular_sampling='uniform', retain_contact_contributions=False,
                          shell_integration='quadrature', sample_start=0, cell_mask=None,
                          sample_design=None):
    """Integrate flux at fixed E and total-J shells, including entrance-state counts."""
    settings = dict(reference=reference, seed=seed, power=power, replicates=replicates,
                    shell_order=shell_order, separated_asymptote=separated_asymptote,
                    angular_sampling=angular_sampling, retain_contact_contributions=retain_contact_contributions,
                    shell_integration=shell_integration, sample_start=sample_start,
                    sample_design=sample_design)
    normal = engine.normalization
    if normal is None:
        return _resolved_surface_flux(engine, facets, energy_cm, j, cell_mask=cell_mask, **settings)
    from dataclasses import replace
    grid, indices, weights = normal.energy_grid(energy_cm)
    mask = None
    if cell_mask is not None:
        original = np.asarray(cell_mask, dtype=bool)
        if original.shape != (len(j), len(energy_cm)):
            raise ValueError('resolved cell mask must have shape (J, E)')
        mask = np.zeros((len(j), len(grid)), dtype=bool)
        for index in indices:
            mask[:, index] |= original
    raw = _resolved_surface_flux(engine, facets, grid, j, cell_mask=mask, **settings)
    def reduce(values):
        result = sum(weight*values[..., index] for weight, index in zip(weights, indices))
        return result if cell_mask is None else np.where(original, result, 0.)
    values = reduce(raw.replicate_crp)
    return replace(raw, energy_cm=np.asarray(energy_cm, float), crp=values.mean(axis=0),
        standard_error=values.std(axis=0, ddof=1)/np.sqrt(len(values)), replicate_crp=values,
        replicate_contact_crp=None if raw.replicate_contact_crp is None else reduce(raw.replicate_contact_crp),
        provenance={**raw.provenance, 'capture_normalization': normal.to_dict(),
                    'electronic_states_included': True, 'fragment_symmetry_divisors': normal.fragment_symmetry_numbers})


def _resolved_surface_flux(engine,facets,energy_cm,j,*,reference,seed=0,power=10,
                          replicates=4,shell_order=2,separated_asymptote=False,angular_sampling='uniform',
                          retain_contact_contributions=False,shell_integration='quadrature',
                          sample_start=0,cell_mask=None,sample_design=None):
    """Integrate a surface at fixed E and total-angular-momentum shells.

    Total angular momentum is semiclassical; this is not a quantum rotor
    channel diagonalization. A common origin and the complete finite J grid
    are required at downstream state-counting boundaries.
    """
    e=np.asarray(energy_cm,float);j=np.asarray(j,float);facets=tuple(facets)
    if (e.ndim!=1 or len(e)<2 or np.any(np.diff(e)<=0) or j.ndim!=1 or not len(j)
            or not np.all(np.isfinite(e)) or not np.all(np.isfinite(j)) or np.any(j<0)
            or not np.array_equal(j,np.unique(j)) or np.any(j!=np.floor(j))
            or not reference or not facets or not isinstance(power,int) or not 1<=power<=20
            or not isinstance(replicates,int) or replicates<2 or shell_order not in (2,3,4)
            or shell_integration not in ('quadrature','analytic')
            or sample_start not in (0, 2**(power-1))
            or angular_sampling not in ('uniform','locked-inertia','balanced-inertia')):
        raise ValueError('ordered E, distinct nonnegative integer J shells and bounded quadrature required')
    from .vrc_tst import PlaneFacet
    if separated_asymptote and (engine.surface_region != 'union' or
            any(isinstance(f, PlaneFacet) or f.shape_a or f.shape_b for f in facets)):
        raise ValueError('the separated-fragment limit requires the original spherical family')
    if cell_mask is not None:
        cell_mask = np.asarray(cell_mask, dtype=bool)
        if cell_mask.shape != (len(j), len(e)) or not np.any(cell_mask):
            raise ValueError('nonempty resolved cell mask with shape (J, E) required')
    ma,mb=sum(engine.a.masses_amu),sum(engine.b.masses_amu);mu=atomic_mass*ma*mb/(ma+mb)
    da,qa=_rotational_measure(engine.a);db,qb=_rotational_measure(engine.b)
    f=3+da+db;exponent=(f-4)/2
    if f<=4:raise ValueError('atom-atom capture uses the existing orbital partial-wave owner')
    analytic = shell_integration == 'analytic' and exponent in (1., 2.)
    polar_limit = angular_sampling == 'balanced-inertia' and separated_asymptote and exponent == 2.
    qcoefficient=(2*np.pi*mu/h**2)**1.5*qa*qb
    streams=[int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(replicates)]
    node,weight=np.polynomial.legendre.leggauss(shell_order)
    shellpoints=j[:,None]+(node[None,:]+1)/2
    shellweights=(weight[None,:]/2)*shellpoints**2*4*np.pi*hbar**3
    estimates=[]
    contact_estimates=[]
    energy_evaluations = 0
    relaxed_pose_evaluations = 0
    angular_cells = [(ji, slice(None), e) for ji in range(len(j))] if cell_mask is None else [
        (ji, cell_mask[ji], e[cell_mask[ji]]) for ji in np.flatnonzero(cell_mask.any(axis=1))]
    for stream in streams:
        sampler = qmc.Sobol(7, scramble=True, seed=stream)
        if sample_start:
            sampler.fast_forward(sample_start)
        u = sampler.random_base2(power - bool(sample_start))
        z=2*u[:,5]-1;phi=2*np.pi*u[:,6]
        direction=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
        result=np.zeros((len(j),len(e)))
        contact_result=np.zeros((len(facets),len(j),len(e)))if retain_contact_contributions else None
        for index,facet in enumerate(facets):
            importance_weight = np.ones(len(u))
            if sample_design is not None:
                if sample_start:
                    raise ValueError('adaptive designs require a complete frozen production stream')
                u, importance_weight = sample_design(stream, index, power)
                u = np.asarray(u, float)
                importance_weight = np.asarray(importance_weight, float)
                if (u.shape != (2**power, 7) or importance_weight.shape != (len(u),)
                        or np.any((u<0) | (u>=1)) or not np.all(np.isfinite(u))
                        or not np.all(np.isfinite(importance_weight)) or np.any(importance_weight<=0)):
                    raise ValueError('normalized adaptive cube design and positive inverse densities required')
                z=2*u[:,5]-1;phi=2*np.pi*u[:,6]
                direction=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
            before=result.copy()if retain_contact_contributions else None
            center,rotation,inverse_mass,exposed,radius,normal,torque_a,torque_b = (
                engine.surface_geometry(facets,index,u[:,:5],kinematics=True))
            if separated_asymptote:
                # Exact exposed-facet limit as every radius is translated to
                # infinity with its declared relative offset held fixed.
                normal=(center+np.einsum('nij,j->ni',rotation,facet.pivot_b_angstrom)-facet.pivot_a_angstrom)/facet.radius_angstrom
                from .vrc_tst import _minimum_domain_index
                scores=[]
                for other in facets:
                    displacement=(np.asarray(facet.pivot_a_angstrom)-np.asarray(other.pivot_a_angstrom)
                        +np.einsum('nij,j->ni',rotation,np.asarray(other.pivot_b_angstrom)-np.asarray(facet.pivot_b_angstrom)))
                    scores.append(np.einsum('ni,ni->n',normal,displacement)
                                  -other.radius_angstrom+facet.radius_angstrom)
                values = np.column_stack(scores)
                exposed = (_minimum_domain_index(values) if engine.domain_partition is None
                    else engine.domain_partition.separated_owners(values, facets)) == index
            active=np.flatnonzero(exposed)
            if not len(active):continue
            r=center[active]*1e-10;rot=rotation[active]
            ia=np.linalg.pinv(engine.a.inverse_inertia,rcond=1e-12,hermitian=True)
            ib=np.linalg.pinv(engine.b.inverse_inertia,rcond=1e-12,hermitian=True)
            locked=ia+np.einsum('nij,jk,nlk->nil',rot,ib,rot)
            area=4*np.pi*(radius[active]*1e-10)**2
            relaxed_potential = None
            if engine.relaxation is not None and not separated_asymptote:
                relaxed_potential, inverse_mass[active], locked, evaluated = engine.relaxed_samples(
                    active, center, rotation, normal, torque_a, torque_b)
                relaxed_pose_evaluations += evaluated
            common=(np.log(h*qcoefficient/(2*np.pi)**2/gamma(exponent+1))
                +exponent*np.log(CM_J)+.5*np.log(inverse_mass[active]))
            if separated_asymptote:
                parallel=np.einsum('ni,nij,nj->n',normal[active],locked,normal[active])
                if np.any(parallel<=0):raise ValueError('singular asymptotic rotor inertia')
                centrifugal=(.5*hbar**2/CM_J)*np.einsum('ni,ni->n',direction[active],normal[active])**2/parallel
                potential=np.zeros(len(active))
                logconstant=common+np.log(4*np.pi/mu)-.5*np.log(parallel)
            else:
                if relaxed_potential is None:
                    locked+=mu*(np.sum(r*r,axis=1)[:,None,None]*np.eye(3)-np.einsum('ni,nj->nij',r,r))
                sign,logdet=np.linalg.slogdet(locked)
                if np.any(sign<=0):raise ValueError('singular total-angular-momentum inertia')
                if angular_sampling in ('locked-inertia','balanced-inertia'):
                    # n=L u/|L u|, I=L L^T. dOmega_n/dOmega_u is
                    # sqrt(det I)/|L u|^3; it cancels the locked determinant
                    # in the phase-space density. This is exact importance
                    # sampling, retaining every angular direction.
                    transformed=np.einsum('nij,nj->ni',np.linalg.cholesky(locked),direction[active])
                    norm2=np.einsum('ni,ni->n',transformed,transformed)
                    centrifugal=.5*hbar**2/(CM_J*norm2)
                    if angular_sampling=='balanced-inertia':
                        inverse=np.linalg.inv(locked)
                        uniform_norm=np.einsum('ni,nij,nj->n',direction[active],inverse,direction[active])
                        uniform_centrifugal=.5*hbar**2*uniform_norm/CM_J
                        # Balance heuristic for equal uniform/ellipsoidal
                        # direction proposals. Both weights are bounded by 1;
                        # neither the narrow nor broad angular sector is lost.
                        log_ratio_uniform=-logdet/2-1.5*np.log(uniform_norm)
                        log_ratio_ellipsoid=-logdet/2+1.5*np.log(norm2)
                        uniform_weight=np.exp(-np.logaddexp(0.,log_ratio_uniform))
                        ellipsoid_weight=np.exp(-np.logaddexp(0.,log_ratio_ellipsoid))
                else:
                    inverse=np.linalg.inv(locked)
                    centrifugal=.5*hbar**2*np.einsum('ni,nij,nj->n',direction[active],inverse,direction[active])/CM_J
                if relaxed_potential is None:
                    xyz_b=np.einsum('nij,aj->nai',rot,engine.b.coordinates_angstrom)+center[active,None,:]
                    xyz_a=np.broadcast_to(engine.a.coordinates_angstrom,(len(active),*engine.a.coordinates_angstrom.shape))
                    xyz=np.concatenate((xyz_a,xyz_b),axis=1)
                    values=np.concatenate([np.asarray(engine.energy(xyz[k:k+engine.batch_size]),float)
                        for k in range(0,len(xyz),engine.batch_size)])
                else:
                    values = relaxed_potential
                potential = values * HARTREE_J/CM_J
                energy_evaluations += len(active)
                if potential.shape!=(len(active),) or not np.all(np.isfinite(potential)):
                    raise ValueError('finite interaction energies required')
                logconstant=common+np.log(area)-(1.5*np.log(norm2) if angular_sampling=='locked-inertia' else logdet/2)
            base=np.exp(logconstant)*importance_weight[active]/len(u)
            balanced = angular_sampling == 'balanced-inertia' and not separated_asymptote
            if balanced:
                potential = np.tile(potential, 2)
                centrifugal = np.r_[uniform_centrifugal, centrifugal]
                base = np.r_[base * uniform_weight, base * ellipsoid_weight]
            for ji, mask, energies in angular_cells:
                if analytic:
                    weights = base * (4*np.pi*hbar**3)
                    if polar_limit:
                        result[ji, mask] += _polar_shell_sum(
                            energies, .5*hbar**2/(CM_J*parallel), weights, j[ji])
                    else:
                        result[ji, mask] += _polynomial_shell_sum(
                            energies, potential, centrifugal, weights, j[ji], int(exponent))
                    continue
                for point,sw in zip(shellpoints[ji],shellweights[ji]):
                    if polar_limit:
                        # Exact polar-angle integral on the separated surface:
                        # integral_0^1 (E-b*z*z)_+^2 dz. Prefix moments cover
                        # b<=E; the complementary branch is 8 E^(5/2)/(15 sqrt b).
                        b=.5*hbar**2*point**2/(CM_J*parallel)
                        weight=base*sw;order=np.argsort(b);b=b[order];weight=weight[order]
                        threshold_index=np.searchsorted(b,energies,side='right');positive=np.maximum(energies,0.)
                        def prefix(v):return np.r_[0.,np.cumsum(v)]
                        p0,p1,p2=prefix(weight),prefix(weight*b),prefix(weight*b*b)
                        tail=prefix(weight/np.sqrt(b))
                        result[ji,mask]+=positive**2*p0[threshold_index]-2*positive*p1[threshold_index]/3+p2[threshold_index]/5+8*positive**2.5/15*(tail[-1]-tail[threshold_index])
                    else:
                        result[ji,mask]+=positive_power_sum(energies,potential+point**2*centrifugal,base*sw,exponent)
            if retain_contact_contributions:contact_result[index]=result-before
        estimates.append(result)
        if retain_contact_contributions:contact_estimates.append(contact_result)
    values=np.array(estimates)
    return ResolvedSurfaceFlux(e.copy(),j.copy(),values.mean(axis=0),values.std(axis=0,ddof=1)/np.sqrt(replicates),reference,
        dict(owner=__name__,surface_region=engine.surface_region,
            planar_facets=sum(isinstance(f, PlaneFacet) for f in facets),potential_id=engine.potential_id,seed=seed,power=power,replicates=replicates,
            fragment_relaxation=None if engine.relaxation is None else engine.relaxation.mode,
            shaped_facets=any(f.shape_a or f.shape_b for f in facets),
            classical_angular_shells=True,angular_definition='total J, I_A+I_B+orbital locked inertia',
            shell_edges_hbar='[J,J+1]',shell_order=shell_order,implicit_magnetic_factor=False,
            shell_integration='analytic' if analytic else 'quadrature',
            energy_evaluations=energy_evaluations,relaxed_pose_evaluations=relaxed_pose_evaluations,
            sample_start=sample_start,
            angular_vector_sampling=angular_sampling,internal_quantum_spectra_included=False,separated_asymptote=bool(separated_asymptote),fragment_symmetry_divisors=(1,1),
            adaptive_design_id=None if sample_design is None else sample_design.identity),replicate_crp=values,
        replicate_contact_crp=np.array(contact_estimates)if retain_contact_contributions else None)


def _paired_pilot(evaluate, parallel_map, surface_count, min_power, max_power, tolerance):
    """Reuse shared Sobol prefixes and refine only unresolved competitors."""
    indices = range(surface_count)
    initial = parallel_map(lambda index: evaluate(index, sample_power=min_power), indices)
    estimates = [value.replicate_crp.copy() for value in initial]
    shape = initial[0].crp.shape
    nrep = len(estimates[0])
    eligible = np.ones((surface_count, *shape), dtype=bool)
    work = [dict(power=min_power, surfaces=surface_count, cells=int(eligible.sum()),
                 energy_evaluations=sum(p.provenance['energy_evaluations'] for p in initial))]
    for level in range(min_power, max_power + 1):
        mean = np.stack([p.mean(axis=0) for p in estimates])
        selected = np.argmin(np.where(eligible, mean, np.inf), axis=0)
        if level == max_power:
            break
        # The replicate difference retains the cross-surface covariance.
        winner = np.zeros_like(estimates[0])
        for index, values in enumerate(estimates):
            mask = selected == index
            winner[:, mask] = values[:, mask]
        winner_mean = winner.mean(axis=0)
        for index, values in enumerate(estimates):
            difference = values - winner
            error = difference.std(axis=0, ddof=1) / np.sqrt(nrep)
            lower = mean[index] - winner_mean - 2*error
            eligible[index] &= (selected == index) | (lower < -tolerance * winner_mean)
        contested = eligible.sum(axis=0) > 1
        if not np.any(contested):
            break
        masks = eligible & contested
        def refine(index):
            return index, evaluate(index, sample_power=level+1,
                                   sample_start=2**level, cell_mask=masks[index])
        extra = parallel_map(refine, np.flatnonzero(masks.any(axis=(1, 2))))
        for index, value in extra:
            mask = masks[index]
            estimates[index][:, mask] = (estimates[index][:, mask] + value.replicate_crp[:, mask]) / 2
        work.append(dict(power=level+1, surfaces=len(extra), cells=int(masks.sum()),
                         energy_evaluations=sum(v.provenance['energy_evaluations'] for _, v in extra)))
    return selected, initial[0].provenance, work


def _surface_families_provenance(surfaces):
    from dataclasses import asdict
    from .vrc_tst import PlaneFacet

    records = {'surface_radii_angstrom': [
        [None if isinstance(facet, PlaneFacet) else facet.radius_angstrom for facet in surface]
        for surface in surfaces]}
    # Equal radius vectors do not identify a surface after pivot displacement.
    # Persist every frame vector and shape, including purely spherical families.
    records['surface_definitions'] = [
        [dict(asdict(facet), kind='plane' if isinstance(facet, PlaneFacet) else 'sphere')
         for facet in surface] for surface in surfaces]
    return records


def variational_resolved_flux(engine,surfaces,energy_cm,j,*,reference,seed=0,
                             power=10,replicates=4,shell_order=2,include_separated_asymptote=False,angular_sampling='uniform',
                             checkpoint_directory=None,retain_contact_contributions=False,
                             shell_integration='quadrature',pilot_min_power=None,
                             pilot_relative_tolerance=0.,surface_metadata=None,baseline_surface_count=None,
                             surface_map=None):
    """Select each (E,J) surface on pilots; independent production on support.

    Surface selection precedes energy/J summation. Production is restricted
    to the pilot-selected surfaces; it does not minimize noisy production
    estimates a second time. The finite radial domain is retained explicitly.
    """
    surfaces=tuple(tuple(s)for s in surfaces)
    if not surfaces:raise ValueError('nonempty surface family required')
    if (pilot_min_power is not None and (not isinstance(pilot_min_power,int)
            or not 1 <= pilot_min_power <= power)) or not np.isfinite(pilot_relative_tolerance) or pilot_relative_tolerance < 0:
        raise ValueError('finite pilot tolerance and valid nested Sobol powers required')
    surface_count = len(surfaces) + int(include_separated_asymptote)
    baseline_count = len(surfaces) if baseline_surface_count is None else baseline_surface_count
    if not 1 <= baseline_count <= len(surfaces):
        raise ValueError('invalid baseline surface count')
    metadata = (None,) * len(surfaces) if surface_metadata is None else tuple(surface_metadata)
    if len(metadata) != len(surfaces):
        raise ValueError('surface metadata must match the variational family')

    def evaluate(index, *, sample_power=power, sample_start=0, cell_mask=None, production=False):
        from copy import copy
        separated = bool(index == len(surfaces))
        position = baseline_count-1 if separated else index
        entry = metadata[position]
        local = engine
        if entry is not None:
            local = copy(engine)
            local.domain_partition = entry[0]
        return _checkpointed_surface_flux(local,surfaces[position],energy_cm,j,reference=reference,
            seed=seed+int(production),power=sample_power,replicates=replicates,shell_order=shell_order,
            separated_asymptote=separated,angular_sampling=angular_sampling,
            retain_contact_contributions=retain_contact_contributions and production,
            shell_integration=shell_integration,sample_start=sample_start,cell_mask=cell_mask,
            checkpoint_directory=checkpoint_directory)
    def parallel_map(function,items):
        if surface_map is not None:
            return list(surface_map(function, items))
        if engine.workers==1:return list(map(function,items))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=engine.workers) as pool:
            return list(pool.map(function,items))
    # The evaluator's thread-safety declaration is enforced by CanonicalVRC.
    if pilot_min_power is None:
        pilot=parallel_map(evaluate,range(surface_count))
        selected=np.argmin([p.crp for p in pilot],axis=0)
        pilot_provenance = pilot[0].provenance
        work = [dict(power=power,surfaces=surface_count,cells=surface_count*selected.size,
                     energy_evaluations=sum(p.provenance['energy_evaluations'] for p in pilot))]
    else:
        selected,pilot_provenance,work = _paired_pilot(
            evaluate,parallel_map,surface_count,pilot_min_power,power,pilot_relative_tolerance)
    result=np.zeros(selected.shape);error=np.zeros_like(result)
    replicate_result=np.zeros((replicates,*result.shape))
    contact_result=np.zeros((replicates,len(surfaces[0]),*result.shape))if retain_contact_contributions else None
    def produce(index):
        return index,evaluate(index,production=True,cell_mask=selected==index if pilot_min_power is not None else None)
    production_evaluations = 0
    for index,production in parallel_map(produce,np.unique(selected)):
        production_evaluations += production.provenance['energy_evaluations']
        active=selected==index;result[active]=production.crp[active];error[active]=production.standard_error[active]
        replicate_result[:,active]=production.replicate_crp[:,active]
        if retain_contact_contributions:
            entry = metadata[index] if index < len(surfaces) else None
            if entry is None:
                contact_result[:, :, active] = production.replicate_contact_crp[:, :, active]
            else:
                for child, parent in enumerate(entry[1]):
                    contact_result[:, parent, active] += production.replicate_contact_crp[:, child, active]
    return ResolvedSurfaceFlux(np.asarray(energy_cm,float),np.asarray(j,float),result,error,reference,
        {**pilot_provenance,'selection_seed':seed,'production_seed':seed+1,'surface_workers':engine.workers,
         'power':power,'pilot_work':work,'pilot_relative_tolerance':pilot_relative_tolerance,
         'pilot_energy_evaluations':sum(step['energy_evaluations'] for step in work),
         'production_energy_evaluations':production_evaluations,
         'include_separated_asymptote':bool(include_separated_asymptote),
         'separated_asymptote_surface_index':len(surfaces)if include_separated_asymptote else None,
         'minimum_before_thermal_average':True,'selected_surface_indices':selected.tolist(),
         **_surface_families_provenance(surfaces),
         'baseline_surface_count':baseline_count,
         'boundary_selected_positive_cells':int(np.sum(((selected==0)|(selected==baseline_count-1))&(result>0)))},
        replicate_crp=replicate_result,replicate_contact_crp=contact_result)


def _checkpointed_surface_flux(engine,facets,energy_cm,j,*,checkpoint_directory=None,cell_mask=None,**settings):
    """Reuse only complete surface integrals with identical physics and code."""
    if checkpoint_directory is None:
        return resolved_surface_flux(engine,facets,energy_cm,j,cell_mask=cell_mask,**settings)
    import hashlib,json,os,logging
    from dataclasses import asdict
    from pathlib import Path
    folder=Path(checkpoint_directory);folder.mkdir(parents=True,exist_ok=True)
    identity=dict(schema='matrix.vrc.resolved_surface_checkpoint.v1',
        implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        surface_implementation=hashlib.sha256(Path(__file__).with_name('vrc_tst.py').read_bytes()).hexdigest(),
        potential_id=engine.potential_id,settings=settings,
        domain_partition=None if engine.domain_partition is None else engine.domain_partition.to_dict(),
        cell_mask_sha256=None if cell_mask is None else hashlib.sha256(np.packbits(cell_mask).tobytes()).hexdigest(),
        energy_cm=np.asarray(energy_cm).tolist(),j=np.asarray(j).tolist(),
        fragments=[dict(coordinates=v.coordinates_angstrom.tolist(),masses=v.masses_amu.tolist())for v in (engine.a,engine.b)],
        facets=[asdict(v) for v in facets],surface_region=engine.surface_region,
        normalization=None if engine.normalization is None else engine.normalization.to_dict(),
        relaxation=None if engine.relaxation is None else engine.relaxation.identity)
    if engine.normalization is not None:
        identity['normalization_implementation'] = hashlib.sha256(
            Path(__file__).with_name('vrc_normalization.py').read_bytes()).hexdigest()
    if engine.relaxation is not None:
        identity['relaxed_pose_identity'] = engine.relaxation.pose_identity
    key=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    path=folder/(key+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False)as data:
            if str(data['identity'])!=json.dumps(identity,sort_keys=True):raise ValueError('changed surface checkpoint')
            contact=data['replicate_contact_crp']
            return ResolvedSurfaceFlux(data['energy_cm'],data['j'],data['crp'],data['standard_error'],
                str(data['reference']),json.loads(str(data['provenance'])),data['replicate_crp'],contact if contact.size else None)
    if engine.relaxation is not None and engine.cache_directory is None:
        from copy import copy
        engine = copy(engine)
        engine.cache_directory = folder
    value=resolved_surface_flux(engine,facets,energy_cm,j,cell_mask=cell_mask,**settings)
    import threading
    temporary=path.with_name(key+'.'+str(os.getpid())+'.'+str(threading.get_ident())+'.tmp')
    with temporary.open('wb')as handle:
        np.savez_compressed(handle,identity=json.dumps(identity,sort_keys=True),
            energy_cm=value.energy_cm,j=value.j,crp=value.crp,standard_error=value.standard_error,
            reference=value.reference,provenance=json.dumps(value.provenance),replicate_crp=value.replicate_crp,
            replicate_contact_crp=value.replicate_contact_crp if value.replicate_contact_crp is not None else np.empty(0))
    os.replace(temporary,path)
    logging.getLogger(__name__).info('Completed surface %s seed %s power %s',facets[0].radius_angstrom,settings['seed'],settings['power'])
    return value


def combine_electronic_capture_sectors(sectors):
    """Sum independently variational, already normalized, disjoint PES sectors.

    The keyed results must use the same entrance energy reference and
    reactant partition. Each sector may have its own thresholds, symmetry
    number and potential. Pair replicate indices to retain covariance when
    the sectors use common quadrature streams.
    """
    from .vrc_normalization import CaptureNormalization

    items = tuple(sectors.items())
    if not items or any(not isinstance(name, str) or not name.strip() for name, _ in items):
        raise ValueError('distinct named electronic sectors required')
    first = items[0][1]
    keys = ('fragment_a_levels', 'fragment_b_levels', 'fragment_symmetry_numbers')
    values, evidence = [], {}
    common = None
    for name, result in items:
        data = result.provenance.get('capture_normalization')
        if data is None or result.replicate_crp is None:
            raise ValueError('each sector requires explicit normalization and production replicates')
        normalization = CaptureNormalization(**data)
        reactants = {key: getattr(normalization, key) for key in keys}
        if common is None:
            common = reactants
        if (reactants != common or result.reference != first.reference
                or not np.array_equal(result.energy_cm, first.energy_cm)
                or not np.array_equal(result.j, first.j)
                or result.replicate_crp.shape != first.replicate_crp.shape
                or result.replicate_crp.shape[0] < 2):
            raise ValueError('electronic sectors require matching reference, grids, reactants and replicate count')
        values.append(result.replicate_crp)
        evidence[name] = result.provenance
    samples = np.sum(values, axis=0)
    provenance = dict(owner=__name__+'.combine_electronic_capture_sectors',
        capture_normalization=CaptureNormalization(**common).to_dict(),
        fragment_symmetry_divisors=common['fragment_symmetry_numbers'],
        electronic_states_included=True, electronic_sectors=evidence)
    return ResolvedSurfaceFlux(first.energy_cm, first.j, samples.mean(axis=0),
        samples.std(axis=0, ddof=1)/np.sqrt(len(samples)), first.reference, provenance,
        replicate_crp=samples)


def thermal_resolved_rate(result,fragment_a,fragment_b,temperatures_kelvin):
    """Thermal average of the retained E,J CRPs; no implicit missing-J tail."""
    from scipy.integrate import trapezoid
    t=np.asarray(temperatures_kelvin,float)
    q=rigid_partition_per_cm3(fragment_a,fragment_b,t)
    normalization = result.provenance.get('capture_normalization')
    if normalization is not None:
        from .vrc_normalization import CaptureNormalization
        q *= CaptureNormalization(**normalization).reactant_factor(t)
    return np.array([trapezoid(result.crp.sum(axis=0)*np.exp(-result.energy_cm*CM_J/(Boltzmann*v)),
        result.energy_cm*CM_J)/(h*partition)for v,partition in zip(t,q)])


def thermal_resolved_statistics(result,fragment_a,fragment_b,temperatures_kelvin):
    """Sum correlated E,J counts inside each independent production replicate."""
    from dataclasses import replace
    if result.replicate_crp is None or len(result.replicate_crp)<2:
        raise ValueError('independent production replicates required for rate uncertainty')
    values=np.array([thermal_resolved_rate(replace(result,crp=row),fragment_a,fragment_b,temperatures_kelvin)
        for row in result.replicate_crp])
    return dict(mean=values.mean(axis=0),standard_error=values.std(axis=0,ddof=1)/np.sqrt(len(values)),replicate_rates=values)

@dataclass(frozen=True)
class EnergySurfaceFlux:
    """Rigid-fragment positive flux with angular momentum integrated out."""
    energy_cm: np.ndarray
    crp: np.ndarray
    standard_error: np.ndarray
    replicate_crp: np.ndarray
    reference: str
    provenance: dict

    def as_microcanonical_flux(self):
        from .master_equation.molecular_inputs import MicrocanonicalFlux
        return MicrocanonicalFlux(self.energy_cm,self.crp,self.reference,
            ('relative_translation','fragment_rotation'),self.provenance)


def energy_surface_flux(engine, facets, energy_cm, *, reference, seed=0,
                        power=10, replicates=4, open_threshold_cm=0.):
    """J-integrated counts with the same normalization as the resolved counts."""
    settings = dict(reference=reference, seed=seed, power=power,
                    replicates=replicates, open_threshold_cm=open_threshold_cm)
    normal = engine.normalization
    if normal is None:
        return _energy_surface_flux(engine, facets, energy_cm, **settings)
    from dataclasses import replace
    grid, indices, weights = normal.energy_grid(energy_cm)
    raw = _energy_surface_flux(engine, facets, grid, **settings)
    values = sum(weight*raw.replicate_crp[..., index] for weight, index in zip(weights, indices))
    return replace(raw, energy_cm=np.asarray(energy_cm, float), crp=values.mean(axis=0),
        standard_error=values.std(axis=0, ddof=1)/np.sqrt(len(values)), replicate_crp=values,
        provenance={**raw.provenance, 'capture_normalization': normal.to_dict(),
                    'electronic_states_included': True, 'fragment_symmetry_divisors': normal.fragment_symmetry_numbers})


def _energy_surface_flux(engine, facets, energy_cm, *, reference, seed=0,
                        power=10, replicates=4, open_threshold_cm=0.):
    """Integrate all momenta analytically, retaining energy and orientations.

    This is the J-integrated measure, not an invented distribution over J.
    The physical entrance threshold is explicit. Samples reuse CanonicalVRC's
    normalized orientation measure, kinetic factor, exposed domains and cache.
    """
    energy=np.asarray(energy_cm,float);facets=tuple(facets)
    if (energy.ndim!=1 or len(energy)<2 or not np.all(np.isfinite(energy))
            or np.any(np.diff(energy)<=0) or not facets or not reference
            or not isinstance(power,int) or not 1<=power<=20
            or not isinstance(replicates,int) or replicates<2
            or not np.isfinite(open_threshold_cm)):
        raise ValueError('ordered energies, physical threshold, reference and bounded quadrature required')
    ma,mb=sum(engine.a.masses_amu),sum(engine.b.masses_amu)
    mu=atomic_mass*ma*mb/(ma+mb)
    da,qa=_rotational_measure(engine.a);db,qb=_rotational_measure(engine.b)
    exponent=(2+da+db)/2
    coefficient=h*(2*np.pi*mu/h**2)**1.5*qa*qb/np.sqrt(2*np.pi)/gamma(exponent+1)*CM_J**exponent
    streams=[int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(replicates)]
    values=[]
    for stream in streams:
        result=np.zeros(len(energy))
        for index,facet in enumerate(facets):
            v,inverse_mass,exposed=engine._samples(facets,stream,index,power)
            active=np.flatnonzero(exposed)
            if len(active):
                weights=np.sqrt(inverse_mass[active])/len(v)
                result+=4*np.pi*(facet.radius_angstrom*1e-10)**2*coefficient*positive_power_sum(
                    energy,v[active]*HARTREE_J/CM_J,weights,exponent)
        result[energy<=open_threshold_cm]=0.
        values.append(result)
    values=np.asarray(values)
    return EnergySurfaceFlux(energy,values.mean(axis=0),values.std(axis=0,ddof=1)/np.sqrt(replicates),
        values,reference,dict(owner=__name__+'.energy_surface_flux',potential_id=engine.potential_id,
            seed=seed,power=power,replicates=replicates,open_threshold_cm=float(open_threshold_cm),
            angular_momentum='integrated analytically; no fixed-J information',
            internal_quantum_spectra_included=False,fragment_symmetry_divisors=(1,1)))


def variational_energy_flux(engine,surfaces,energy_cm,*,reference,seed=0,
                            power=10,replicates=4,open_threshold_cm=0.):
    """Pilot energy-wise surface selection followed by independent production."""
    surfaces=tuple(tuple(s) for s in surfaces)
    if not surfaces:raise ValueError('nonempty radial surface family required')
    settings=dict(reference=reference,power=power,replicates=replicates,open_threshold_cm=open_threshold_cm)
    if engine.workers>1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=engine.workers) as pool:
            pilot=list(pool.map(lambda s: energy_surface_flux(engine,s,energy_cm,seed=seed,**settings),surfaces))
    else:
        pilot=[energy_surface_flux(engine,s,energy_cm,seed=seed,**settings) for s in surfaces]
    selected=np.argmin([p.crp for p in pilot],axis=0)
    values=np.zeros((replicates,len(energy_cm)))
    for index in np.unique(selected):
        production=energy_surface_flux(engine,surfaces[index],energy_cm,seed=seed+1,**settings)
        active=selected==index;values[:,active]=production.replicate_crp[:,active]
    return EnergySurfaceFlux(pilot[0].energy_cm,values.mean(axis=0),values.std(axis=0,ddof=1)/np.sqrt(replicates),
        values,reference,{**pilot[0].provenance, 'selection_seed':seed,'production_seed':seed+1,
        'minimum_before_thermal_average':True,'selected_surface_indices':selected.tolist(),
        **_surface_families_provenance(surfaces),
        'boundary_selected_positive_cells':int(np.sum(((selected==0)|(selected==len(surfaces)-1))&(values.mean(axis=0)>0)))})
