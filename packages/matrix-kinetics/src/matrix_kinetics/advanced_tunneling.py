"""SCT/ZCT and finite-domain Miller/HDCPT2 thermal flux.

SCT follows the centrifugal-dominant effective mass (Bao & Truhlar 2017,
eqs. 79--86); Miller uses dimensionless hyperbolic action, never a bound
reactive occupation. Energy origins and local support are explicit.
"""
from dataclasses import dataclass
from math import comb
import numpy as np
from scipy.integrate import quad, simpson, trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import expit, log_expit, logsumexp
from .rates import C_CM_S, HC_OVER_KB_CM_K


def _vector(value, name, *, minimum=1, positive=False):
    a = np.asarray(value)
    if (a.ndim != 1 or len(a) < minimum or np.iscomplexobj(a)
            or not np.all(np.isfinite(a)) or (positive and np.any(a <= 0))):
        raise ValueError(f'{name}: finite real vector required')
    return np.array(a, dtype=float, copy=True)


def _positive(value, name):
    if isinstance(value, bool) or not np.isscalar(value) or not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)


def kinetic_scale_cm():
    """hbar^2/(amu*bohr^2*h*c) for s in bohr sqrt(amu)."""
    from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
    return HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE


@dataclass(frozen=True)
class SCTPath:
    """Finite adiabatic channel in a declared kinetic coordinate.

    Endpoint maxima require an explicit opt-in for channels whose largest
    supplied energy is a lead threshold. This does not extend path support
    or assert absence of a barrier outside the supplied interval.
    """
    arc_bohr_sqrt_amu: np.ndarray
    adiabatic_potential_cm: np.ndarray
    effective_mass_ratio: np.ndarray
    turning_distance_bohr_sqrt_amu: np.ndarray
    curvature_norm: np.ndarray
    transverse_energy_model: str
    basis_id: str
    transverse_mode_definition: str = 'unspecified'
    allow_subbarrier_extrema: bool = False
    allow_endpoint_maximum: bool = False

    def __post_init__(self):
        s = _vector(self.arc_bohr_sqrt_amu, 'arc', minimum=5)
        v = _vector(self.adiabatic_potential_cm, 'potential', minimum=5)
        mass = _vector(self.effective_mass_ratio, 'effective mass', positive=True)
        turn = _vector(self.turning_distance_bohr_sqrt_amu, 'turning distance')
        curv = _vector(self.curvature_norm, 'curvature')
        if any(a.shape != s.shape for a in (v,mass,turn,curv)) or np.any(np.diff(s) <= 0):
            raise ValueError('ordered arc and matching path arrays required')
        if np.any(mass > 1) or np.any(turn < 0) or np.any(curv < 0) or not self.basis_id:
            raise ValueError('mass in (0,1], nonnegative geometry and basis identity required')
        if (not isinstance(self.transverse_mode_definition,str) or self.transverse_mode_definition
                not in {'curvilinear_surface','covariant','unspecified'}):
            raise ValueError('invalid transverse mode definition')
        top = int(np.argmax(v))
        if not isinstance(self.allow_subbarrier_extrema,bool):
            raise ValueError('explicit boolean subbarrier-extrema control required')
        if not isinstance(self.allow_endpoint_maximum,bool):
            raise ValueError('explicit boolean endpoint-maximum control required')
        if ((top in (0,len(v)-1) and not self.allow_endpoint_maximum) or (not self.allow_subbarrier_extrema and
                (np.any(np.diff(v[:top+1]) <= 0) or np.any(np.diff(v[top:]) >= 0)))):
            raise ValueError('a single monotone-sided adiabatic barrier is required')
        for key,value in zip(('arc_bohr_sqrt_amu','adiabatic_potential_cm',
                'effective_mass_ratio','turning_distance_bohr_sqrt_amu','curvature_norm'),
                (s,v,mass,turn,curv)):
            value.setflags(write=False)
            object.__setattr__(self,key,value)


def build_sct_path(arc_bohr_sqrt_amu, electronic_potential_cm, geometries, *,
                   transverse_zero_point_cm=None, basis_id, allow_subbarrier_extrema=False):
    """Build an adiabatic path with one declared transverse-mode definition.

    Optional unregularized anharmonic ZPE comes from ground-only VPT2 on
    the local constrained transverse ESALC-I fields. HDCPT2 is used only for
    excited-state partition functions. The turning distance remains harmonic
    (eq. 84), independently of that ground-energy correction.
    """
    from matrix_gf.tunneling_path import InternalPathGeometry
    s = _vector(arc_bohr_sqrt_amu,'arc',minimum=5)
    electronic = _vector(electronic_potential_cm,'electronic potential',minimum=5)
    if len(geometries) != len(s) or electronic.shape != s.shape or np.any(np.diff(s) <= 0):
        raise ValueError('one geometry per ordered arc point required')
    if not all(isinstance(g,InternalPathGeometry) for g in geometries):
        raise TypeError('covariant InternalPathGeometry records required')
    definitions={g.transverse_mode_definition for g in geometries}
    if len(definitions)!=1 or not definitions <= {'curvilinear_surface','covariant'}:
        raise ValueError('one consistent transverse mode definition required along the path')
    n = len(geometries[0].frequencies_cm)
    if any(len(g.frequencies_cm) != n for g in geometries):
        raise ValueError('constant transverse dimensionality required')
    w = np.array([g.frequencies_cm for g in geometries])
    b = np.array([g.curvature_components for g in geometries])
    if np.any(w <= 0) or not np.all(np.isfinite(w)) or not np.all(np.isfinite(b)):
        raise ValueError('finite stable transverse modes and curvature required')
    k = np.linalg.norm(b,axis=1)
    turning = np.zeros(len(s))
    active = k > 0
    if np.any(active):
        omega = np.sqrt(np.sum((b[active]/k[active,None])**2*w[active]**2,axis=1))
        turning[active] = np.sqrt(kinetic_scale_cm()/omega)
        # Direction is undefined at zero curvature: use adjacent directional limits.
        turning[~active] = np.interp(s[~active],s[active],turning[active])
    derivative = np.gradient(turning,s,edge_order=2)
    a = k*turning
    exponent = np.minimum(-2*a-a*a+derivative*derivative,0.)
    mass = np.exp(exponent)
    if np.any(mass == 0):
        raise ValueError('SCT effective mass underflow: path outside numerical domain')
    if transverse_zero_point_cm is None:
        zpe = .5*w.sum(axis=1)
        model_name = 'harmonic_transverse_ground_state'
    else:
        zpe = _vector(transverse_zero_point_cm,'anharmonic zero-point energy')
        if zpe.shape != s.shape:
            raise ValueError('one perturbative ground energy per path node required')
        model_name = 'unregularized_perturbative_transverse_ground_state'
    return SCTPath(s,electronic+zpe,mass,turning,k,model_name,basis_id,definitions.pop(),allow_subbarrier_extrema)


def sct_log_transmission(path, energy_cm, *, model='sct', epsabs=1e-9):
    """Uniformized transmission, with reflected above-barrier continuation.

    The threshold is max(endpoint adiabatic energies). Paths must extend far
    enough that these declared endpoints represent their physical asymptotes.
    There is no extrapolation of V(s) or its mass outside the path.
    """
    if not isinstance(path,SCTPath) or model not in {'sct','zct'}:
        raise ValueError('SCTPath and explicit sct/zct model required')
    if not np.isfinite(energy_cm):
        raise ValueError('finite transmission energy required')
    epsabs = _positive(epsabs,'action absolute tolerance')
    s,v = path.arc_bohr_sqrt_amu,path.adiabatic_potential_cm
    peak = int(np.argmax(v)); top = float(v[peak]); floor = float(max(v[0],v[-1]))
    E = float(energy_cm)
    if E <= floor:
        return -np.inf
    if E == top:
        return -np.log(2.)
    if E > top:
        reflected = 2*top-E
        return float(np.log1p(-np.exp(sct_log_transmission(path,reflected,model=model,epsabs=epsabs))))
    potential = PchipInterpolator(s,v,extrapolate=False)
    mass = PchipInterpolator(s,path.effective_mass_ratio if model=='sct' else np.ones(len(s)),extrapolate=False)
    if path.allow_subbarrier_extrema:
        # Integrate each forbidden interval explicitly; never replace the
        # supplied potential by a monotone envelope. This is an action-only
        # semiclassical model, not coherent multibarrier scattering.
        roots=np.unique(potential.solve(E,extrapolate=False))
        roots=roots[np.isfinite(roots)&(roots>=s[0])&(roots<=s[-1])]
        intervals=[(a,b) for a,b in zip(roots[:-1],roots[1:])
                   if b>a and float(potential((a+b)/2))>E]
        if not intervals:raise ValueError('no forbidden interval below the barrier top')
    else:
        left = brentq(lambda q: float(potential(q))-E,s[0],s[peak])
        right = brentq(lambda q: float(potential(q))-E,s[peak],s[-1])
        intervals=[(left,right)]
    def integrand(q):
        return np.sqrt(max(0.,2*float(mass(q))*(float(potential(q))-E)/kinetic_scale_cm()))
    action=error=0.
    for left,right in intervals:
        value,estimate = quad(integrand,left,right,points=s[(s>left)&(s<right)].tolist(),
                            epsabs=epsabs,epsrel=1e-8,limit=max(100,2*len(s)))
        action+=value;error+=estimate
    if error > max(10*epsabs,1e-6*action):
        raise RuntimeError('SCT imaginary-action quadrature did not converge')
    return float(log_expit(-2*action))


def sct_transmission(path, energies_cm, **controls):
    return np.exp([sct_log_transmission(path,e,**controls) for e in _vector(energies_cm,'energies')])


def sct_thermal_correction(path, temperatures_K, *, model='sct', classical_rates_s1=None):
    """kappa relative to classical passage of the SAME ground adiabatic barrier.

    A supplied CVT/TST rate must already contain its transverse partition
    functions, barrier/ZPE convention and degeneracy; those are not reapplied.
    The reflected continuation reaches exactly P=1, allowing an exact tail.
    """
    temperatures = _vector(temperatures_K,'temperatures',positive=True)
    v = path.adiabatic_potential_cm
    top = float(max(v)); floor = float(max(v[0],v[-1])); end = 2*top-floor
    values=[]; errors=[]
    for T in temperatures:
        beta = HC_OVER_KB_CM_K/T
        def integrand(E):
            logvalue = sct_log_transmission(path,E,model=model)-beta*(E-top)
            if logvalue > 700:
                raise FloatingPointError('thermal correction exceeds floating-point range')
            return np.exp(logvalue)
        extrema=path.adiabatic_potential_cm[1:-1][
            np.diff(path.adiabatic_potential_cm)[:-1]*np.diff(path.adiabatic_potential_cm)[1:]<0]
        breaks=sorted(set([top]+[float(e) for e in extrema if floor<e<end]))
        integral,error = quad(integrand,floor,end,points=breaks,epsabs=1e-7,epsrel=1e-6,limit=150)
        if error > max(1e-6,1e-5*integral):
            raise RuntimeError('SCT thermal quadrature did not converge')
        values.append(beta*integral+np.exp(-beta*(end-top)))
        errors.append(beta*error)
    out=dict(schema='matrix.kinetics.sct_thermal.v1',model=model,temperatures_K=temperatures,
        tunneling_factors=np.array(values),quadrature_error=np.array(errors),
        asymptote_threshold_cm=floor,adiabatic_barrier_top_cm=top,
        maximum_curvature_turning_product=float(np.max(path.curvature_norm*path.turning_distance_bohr_sqrt_amu)),
        transverse_energy_model=path.transverse_energy_model,basis_id=path.basis_id,
        harmonic_turning_distance=True,asymptotes_supplied_by_caller=True)
    out['transverse_mode_definition']=path.transverse_mode_definition
    out['subbarrier_extrema_retained']=path.allow_subbarrier_extrema
    out['coherent_multibarrier_scattering']=False
    if classical_rates_s1 is not None:
        rates=_vector(classical_rates_s1,'classical rates',positive=True)
        if rates.shape!=temperatures.shape:
            raise ValueError('one classical rate per temperature required')
        out['rates_s1']=rates*np.array(values)
    return out


def rates_from_cumulative_probability(energies_cm, cumulative_probability, *,
                                      temperatures_K, log_reactant_partition,
                                      reactant_density_per_cm=None, path_degeneracy=1.):
    """Finite energy-window k(T) and optionally k(E)=c*N(E)/rho_cm(E).

    E and Q_R must share an absolute energy origin. N already includes every
    transverse state and ZPE. No TS partition or barrier factor is reapplied.
    Missing low/high energy tails are not silently supplied.
    """
    energy=_vector(energies_cm,'energies',minimum=3)
    N=_vector(cumulative_probability,'cumulative probability',minimum=3)
    T=_vector(temperatures_K,'temperatures',positive=True)
    q=_vector(log_reactant_partition,'log reactant partition')
    deg=_positive(path_degeneracy,'path degeneracy')
    if (energy.shape!=N.shape or np.any(np.diff(energy)<=0) or np.any(N<0) or q.shape!=T.shape):
        raise ValueError('ordered energy grid, nonnegative N and matching partition temperatures required')
    beta=HC_OVER_KB_CM_K/T
    with np.errstate(divide='ignore'):
        logs=np.log(N)[:,None]-energy[:,None]*beta-q
    shift=np.max(logs,axis=0); safe=np.where(np.isfinite(shift),shift,0.)
    integral=trapezoid(np.exp(logs-safe),x=energy,axis=0)
    with np.errstate(divide='ignore',over='raise'):
        lograte=np.log(deg*C_CM_S)+safe+np.log(integral)
        rate=np.exp(lograte)
    out=dict(schema='matrix.kinetics.cumulative_rates.v1',temperatures_K=T,
        rates_s1=rate,log_rates_s1=[float(x) if np.isfinite(x) else None for x in lograte],energy_window_cm=[energy[0],energy[-1]],
        finite_window=True,tails_included=False)
    if reactant_density_per_cm is not None:
        rho=_vector(reactant_density_per_cm,'reactant DOS',positive=True)
        if rho.shape!=energy.shape:
            raise ValueError('DOS must match transmission grid')
        out['microcanonical_rates_s1']=deg*C_CM_S*N/rho
    return out


def miller_cumulative_probability(normal_form, energies_cm, bath_states, **controls):
    """Use TRINITY's certified local matrix-channel transmission unchanged."""
    from matrix_trinity.transition_state import transition_state_transmission
    energies=_vector(energies_cm,'energies')
    rows=[transition_state_transmission(normal_form,e,bath_states,**controls) for e in energies]
    return dict(schema='matrix.kinetics.miller_cumulative.v1',energies_cm=energies,
        cumulative_probability=np.array([r['cumulative_probability'] for r in rows]),
        channels=rows,global_scattering_claimed=False)


def transverse_hdc_energy_model(native_field, *, basis_id, alpha=1., beta_cm2=5e5):
    """Existing HDCPT2 polynomial from a stationary transverse ESALC-I field.

    The field owner must provide the constrained transverse expansion, including
    metric derivatives and pseudopotential. The reactive mode is not included.
    """
    from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
    from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
    from matrix_trinity.hdc_polynomial import sam_hdc_polynomial_energy
    w,_,f3,f4,g1,g2=_modalize_sonic_field(native_field)
    modal=SAMVPT2Field(w,f3,f4,g1,g2,native_field.pseudopotential_cm,
                       native_field.quartic_coverage,basis_id)
    from dataclasses import replace
    from matrix_trinity.ground_state_energy import anharmonic_zero_point_energy
    excited_model=sam_hdc_polynomial_energy(modal,alpha=alpha,beta_cm2=beta_cm2)
    # Keep prescribed HDC excitation spacings; set an independent exact-order ZPE.
    return replace(excited_model,zero_point_cm=anharmonic_zero_point_energy(native_field)['zero_point_cm'])


def miller_hdc_thermal_flux(normal_form, *, action_interval, temperatures_K,
                            log_reactant_partition, max_total_quanta,
                            reactant_floor_cm, method='wang_landau',
                            action_points=33, replicas=3, seed=61453,
                            alpha=1., beta_cm2=5e5, sampling_controls=None,
                            path_degeneracy=1., maximum_enumerated_states=100000,
                            occupation_tail='none', tail_reference_action=0.):
    """Finite-action thermal flux using existing HDCPT2 and Wang--Landau.

    Integration by parts gives integral P'(I) Z(I) dI + P(lo)Z(lo)-P(hi)Z(hi),
    multiplied by c/(beta Q_R). End terms are essential on a finite interval.
    This integrates dE/dI * P(I)*exp(-beta E(I)) on each channel without
    estimating an energy derivative from a sampled DOS. HDC occupation energies
    define a prescribed scalar-channel model, not HDC matrix eigenvalues.

    ``occupation_tail='matched_spt'`` completes the finite bath with the
    resident disjoint harmonic cones. Boundary energies retain their full
    reactive-action dependence; the last-gap tail spacings are frozen at the
    explicitly declared reference action. Every tail channel therefore shares
    its anchor's certified positive reactive slope. This is an occupation
    completion model, not a physical SCT continuation or a Gaussian PES fit.
    """
    from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
    from matrix_trinity.quantum_wang_landau import sample_hdcpt2_quantum_wang_landau
    interval=_vector(action_interval,'action interval',minimum=2)
    T=_vector(temperatures_K,'temperatures',positive=True)
    logq=_vector(log_reactant_partition,'log reactant partition')
    if (interval.shape!=(2,) or interval[0]>=interval[1] or logq.shape!=T.shape
            or not np.isfinite(reactant_floor_cm)):
        raise ValueError('ordered action interval, energy floor and matching Q_R required')
    for number,name,lower in ((max_total_quanta,'quanta',1),(action_points,'action points',5),
                              (replicas,'replicas',2),(maximum_enumerated_states,'maximum states',1)):
        if isinstance(number,bool) or not isinstance(number,int) or number<lower:
            raise ValueError(f'{name} must be an integer >= {lower}')
    if action_points%2!=1 or method not in {'wang_landau','enumeration'}:
        raise ValueError('odd action grid and explicit wang_landau/enumeration method required')
    if occupation_tail not in {'none','matched_spt'}:
        raise ValueError('occupation_tail must be none or matched_spt')
    if occupation_tail=='matched_spt' and (not np.isfinite(tail_reference_action)
            or not interval[0]<=tail_reference_action<=interval[1]):
        raise ValueError('finite tail reference action inside integration interval required')
    deg=_positive(path_degeneracy,'path degeneracy')
    actions=np.linspace(*interval,action_points)
    from dataclasses import replace
    from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
    def energy_model(action):
        excited=transition_state_hdc_polynomial_energy(normal_form,action,alpha=alpha,beta_cm2=beta_cm2)
        return replace(excited,zero_point_cm=saddle_channel_ground_energy(normal_form,action))
    models=[energy_model(a) for a in actions]
    n=len(models[0].fundamentals_cm)
    # The QNF is degree four. Retained Z3 must be transverse; then HDC self
    # energies do not depend on I and only the scalar E0 can be quadratic in I.
    reactive=normal_form.field.reaction_mode
    for powers,value in normal_form.normal_cubic.items():
        if value and any(powers[2*reactive:2*reactive+2]):
            raise ValueError('action-dependent retained cubic needs a separate HDC slope certificate')
    def packed(model):
        return np.r_[model.zero_point_cm,model.fundamentals_cm,model.x_matrix_cm.ravel()]
    at0=energy_model(0.)
    atminus=energy_model(-1.)
    atplus=energy_model(1.)
    coeff0=packed(at0); coeff1=(packed(atplus)-packed(atminus))/2
    coeff2=(packed(atplus)+packed(atminus))/2-coeff0
    scale=max(1.,float(np.max(abs(coeff0))),float(np.max(abs(coeff1))))
    tol=1e-9*scale
    if np.max(abs(coeff2[1:]))>tol:
        raise ValueError('only scalar quadratic reactive action is supported')
    for a,m in zip(actions,models):
        if not np.allclose(packed(m),coeff0+a*coeff1+a*a*coeff2,atol=tol,rtol=1e-10):
            raise ValueError('HDC model is not the certified action polynomial')
        cutoff,_=_certified_polynomial_cutoff(m.fundamentals_cm,m.x_matrix_cm,m.y_tensor_cm,max_total_quanta)
        if cutoff!=max_total_quanta:
            raise ValueError('HDC occupation support leaves its positive-energy domain')
    slope0=min(coeff1[0]+2*interval*coeff2[0])
    linear_lower=max_total_quanta*min(0.,float(np.min(coeff1[1:1+n])))
    xprime=coeff1[1+n:].reshape(n,n)
    quadratic_lower=max_total_quanta**2*float(np.minimum(xprime,0.).sum())
    minimum_slope=slope0+linear_lower+quadratic_lower
    if minimum_slope<=tol:
        raise ValueError('positive HDC channel slopes not certified on finite occupation/action domain')
    if models[0].zero_point_cm < reactant_floor_cm:
        raise ValueError('action interval extends below the declared reactant energy floor')
    count=comb(n+max_total_quanta,max_total_quanta)
    controls=dict(sampling_controls or {})
    allowed={'energy_bins','steps','flatness_fraction','minimum_visits_per_bin',
             'check_interval','walkers','device','precision'}
    if set(controls)-allowed:
        raise ValueError('unknown Wang--Landau controls')
    beta=HC_OVER_KB_CM_K/T
    # Shift E and Q by the same reference for numerical stability.
    origin=models[0].zero_point_cm
    shifted_q=logq+beta*origin
    samples=[]; diagnostics=[]
    tail_logZ=None;tail_info=None
    if occupation_tail=='matched_spt':
        from matrix_trinity.statistical_partition import matched_occupation_partition
        matched=matched_occupation_partition(energy_model(tail_reference_action),
            inverse_temperatures=beta,max_total_quanta=max_total_quanta,
            max_partition_states=maximum_enumerated_states)
        if matched['explicit_budget_limited']:
            raise MemoryError('matched tail anchor acquisition exceeds the explicit state budget')
        anchors=matched['tail_anchor_states'];gaps=matched['tail_frequencies_cm']
        factors=[]
        for anchor,gap in zip(anchors,gaps):
            active=int(np.max(np.flatnonzero(anchor)))
            logproduct=-np.log(-np.expm1(-beta[:,None]*gap[active:])).sum(axis=1)
            factors.append(np.log(np.expm1(logproduct)))
        logf=np.asarray(factors)
        tail_logZ=np.asarray([logsumexp(
            -beta[None,:]*(m.energies(anchors)[:,None]-origin)+logf,axis=0) for m in models])
        tail_info=dict(model='disjoint_last_gap_harmonic_cones',
            reference_action=float(tail_reference_action),anchor_states=anchors,
            tail_frequencies_cm=[gap[np.isfinite(gap)] for gap in gaps],
            first_active_modes=[int(np.max(np.flatnonzero(a))) for a in anchors],
            reactive_dependence='full anchor energy; fixed positive tail gaps',
            infinite_occupation_support=True,physical_remote_PES_tail_certified=False)
    states=None
    if method=='enumeration':
        if count>maximum_enumerated_states:
            raise MemoryError('enumerated HDC bath exceeds maximum_enumerated_states')
        def shell(prefix,remaining,modes):
            if modes==0:
                yield prefix
            else:
                for value in range(remaining+1):
                    yield from shell(prefix+[value],remaining-value,modes-1)
        states=np.array(list(shell([],max_total_quanta,n)),dtype=int)
    for r in range(replicas if method=='wang_landau' else 1):
        logZ=[]; node_info=[]
        for i,model in enumerate(models):
            if method=='enumeration':
                energies=model.energies(states)-origin
                logZ.append(logsumexp(-energies[:,None]*beta,axis=0))
            else:
                result=sample_hdcpt2_quantum_wang_landau(model,max_total_quanta=max_total_quanta,
                    temperatures_K=tuple(T),seed=seed+r*action_points+i,**controls)
                if result.max_total_quanta!=max_total_quanta or not np.all(result.partition_sums>0):
                    raise RuntimeError('Wang--Landau changed the common occupation domain')
                if result.refinement_count<1:
                    raise RuntimeError('Wang--Landau has not completed a histogram refinement')
                logZ.append(np.log(result.partition_sums)-beta*(model.zero_point_cm-origin))
                node_info.append(dict(final_log_modification_factor=result.final_log_modification_factor,
                    refinement_count=result.refinement_count,acceptance_rate=result.acceptance_rate,
                    visited_bins=int(np.count_nonzero(result.visited_bins)),state_count=result.state_count))
        logZ=np.asarray(logZ)
        if tail_logZ is not None:logZ=np.logaddexp(logZ,tail_logZ)
        shifted=logZ-shifted_q
        if np.max(shifted)>700:
            raise FloatingPointError('HDC partition ratio exceeds floating-point range')
        ratio=np.exp(shifted)
        P=expit(2*np.pi*actions); derivative=2*np.pi*P*(1-P)
        integral=simpson(derivative[:,None]*ratio,x=actions,axis=0)+P[0]*ratio[0]-P[-1]*ratio[-1]
        if np.any(integral<=0):
            raise RuntimeError('nonpositive finite-action flux: refine action grid or Wang--Landau sampling')
        samples.append(deg*C_CM_S*integral/beta)
        diagnostics.append(node_info)
    samples=np.asarray(samples)
    stderr=(samples.std(axis=0,ddof=1)/np.sqrt(len(samples)) if len(samples)>1 else np.zeros(len(T)))
    return dict(schema='matrix.kinetics.miller_hdc_thermal.v1',method=method,
        temperatures_K=T,rates_s1=samples.mean(axis=0),standard_error_s1=stderr,
        replica_rates_s1=samples,action_interval=interval,action_points=action_points,
        finite_action_window=True,global_rate_claimed=False,reactant_floor_cm=float(reactant_floor_cm),
        occupation_cutoff=max_total_quanta,occupation_count=count,
        occupation_tail=occupation_tail,occupation_tail_details=tail_info,
        minimum_certified_slope_cm=float(minimum_slope),sampling_diagnostics=diagnostics,
        low_action_boundary_probability=float(expit(2*np.pi*interval[0])),
        missing_low_action_flux_bounded=False,
        model='fixed_action_hdcpt2_occupation_polynomial',
        unstable_mode_sampled=False,barrier_and_zpe_counted_once=True,
        ground_origin='unregularized_perturbative_vacuum',hdc_applies_to_excitation_spacings=True,
        statistical_error_excludes_action_grid_and_occupation_truncation=True)


def miller_hdc_frozen_observables(normal_form, *, action_interval,temperatures_K,
        max_total_quanta,reactant_floor_cm,energies_cm=None,action_order=128,
        sampling_controls=None,seed=61453,max_cached_observations=4096):
    """Miller channel flux and N(E) measured in the existing frozen REWL.

    The WL energy is H(I=0,n). Observables are the complete positive-action
    flux integral for each sampled occupation, and optionally its energy-
    resolved transmission on the SAME finite action domain. No reweighting
    by bin-centre energies and no diagonalization during a move are used.
    Scalar ground energies come from the resonance-free perturbative vacuum.
    A fixed finite HDC bath is returned, with a frozen-only ladder error.
    Harmonic-cone completion and rotational convolution remain explicit caller
    operations; the low occupation vacuum is an exact statistical anchor.
    """
    from dataclasses import replace
    from numpy.polynomial.legendre import leggauss
    from matrix_trinity.hdc_polynomial import transition_state_hdc_polynomial_energy
    from matrix_trinity.ground_state_energy import saddle_channel_ground_energy
    from matrix_sentinel.quantum_wang_landau import _certified_polynomial_cutoff
    from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
    interval=_vector(action_interval,'action interval',minimum=2)
    T=_vector(temperatures_K,'temperatures',positive=True)
    if interval.shape!=(2,) or not interval[0]<0<interval[1] or not np.isfinite(reactant_floor_cm):
        raise ValueError('finite action interval straddling zero and reactant floor required')
    if (isinstance(max_total_quanta,bool) or not isinstance(max_total_quanta,int) or max_total_quanta<1
            or isinstance(action_order,bool) or not isinstance(action_order,int) or action_order<16):
        raise ValueError('positive occupation cutoff and quadrature order >=16 required')
    if (isinstance(max_cached_observations,bool) or not isinstance(max_cached_observations,int)
            or max_cached_observations<1):raise ValueError('positive observation cache budget required')
    def model(I):
        return replace(transition_state_hdc_polynomial_energy(normal_form,I),
                       zero_point_cm=saddle_channel_ground_energy(normal_form,I))
    zero,minus,plus=model(0.),model(-1.),model(1.)
    def pack(m):return np.r_[m.zero_point_cm,m.fundamentals_cm,m.x_matrix_cm.ravel()]
    c0=pack(zero);c1=(pack(plus)-pack(minus))/2;c2=(pack(plus)+pack(minus))/2-c0
    n=len(zero.fundamentals_cm);tol=1e-9*max(1.,np.max(abs(c0)),np.max(abs(c1)))
    if np.max(abs(c2[1:]))>tol:raise ValueError('only scalar quadratic reactive action supported')
    reactive=normal_form.field.reaction_mode
    if any(value and any(powers[2*reactive:2*reactive+2])
           for powers,value in normal_form.normal_cubic.items()):
        raise ValueError('reactive retained cubic requires an independent slope certificate')
    for I in interval:
        m=model(I)
        if not np.allclose(pack(m),c0+I*c1+I*I*c2,atol=tol,rtol=1e-10):
            raise ValueError('unsupported action dependence in HDC model')
        if _certified_polynomial_cutoff(m.fundamentals_cm,m.x_matrix_cm,m.y_tensor_cm,max_total_quanta)[0]!=max_total_quanta:
            raise ValueError('requested HDC bath leaves its positive-energy domain')
    lower=(min(c1[0]+2*interval*c2[0])+max_total_quanta*min(0.,min(c1[1:1+n]))
        +max_total_quanta**2*np.minimum(c1[1+n:].reshape(n,n),0.).sum())
    if lower<=tol:raise ValueError('positive channel slopes not certified')
    if model(interval[0]).zero_point_cm<reactant_floor_cm:
        raise ValueError('finite action domain crosses reactant ground threshold')
    beta=HC_OVER_KB_CM_K/T;origin=zero.zero_point_cm
    nodes,weights=leggauss(action_order);half=np.diff(interval)[0]/2
    actions=interval.mean()+half*nodes;weights=weights*half
    energy_grid=None if energies_cm is None else _vector(energies_cm,'energy grid',minimum=2)
    if energy_grid is not None and np.any(np.diff(energy_grid)<=0):raise ValueError('ordered energy grid required')
    cache={}
    def evaluate(states):
        a=np.asarray(states,dtype=np.int64);keys=[tuple(s) for s in a]
        missing=list(dict.fromkeys(k for k in keys if k not in cache))
        if len(set(keys))>max_cached_observations:
            raise MemoryError('frozen observable batch exceeds cache budget')
        if len(cache)+len(missing)>max_cached_observations:
            cache.clear();missing=list(dict.fromkeys(keys))
        if missing:
            s=np.asarray(missing,dtype=np.int64);A=zero.energies(s)-origin
            B=(plus.energies(s)-minus.energies(s))/2;C=c2[0]
            E=A[:,None]+B[:,None]*actions+C*actions**2
            derivative=B[:,None]+2*C*actions
            thermal=np.einsum('si,sit,i->st',derivative*expit(2*np.pi*actions),
                np.exp(-E[:,:,None]*beta),weights,optimize=True)
            upper_energy=A+B*interval[1]+C*interval[1]**2
            thermal+=np.exp(-upper_energy[:,None]*beta)*expit(2*np.pi*interval[1])/beta
            probabilities=None
            if energy_grid is not None:
                deficit=energy_grid[None,:]-origin-A[:,None]
                disc=B[:,None]**2+4*C*deficit
                if abs(C)<1e-10:I=deficit/B[:,None]
                else:
                    I=2*deficit/(B[:,None]+np.sqrt(np.maximum(disc,0.)))
                inside=(disc>=0)&(I>=interval[0])
                probabilities=np.where(inside,expit(2*np.pi*np.minimum(I,interval[1])),0.)
                probabilities=np.where(energy_grid[None,:]>=origin+upper_energy[:,None],
                                       expit(2*np.pi*interval[1]),probabilities)
            for i,key in enumerate(missing):cache[key]=(thermal[i],None if probabilities is None else probabilities[i])
        return keys
    def thermal_callback(states):return np.array([cache[k][0] for k in evaluate(states)])
    def probability_callback(states):return np.array([cache[k][1] for k in evaluate(states)])
    callbacks={'Miller_thermal_flux':thermal_callback}
    if energy_grid is not None:callbacks['Miller_transmission']=probability_callback
    controls=dict(sampling_controls or {})
    if set(controls)&{'inverse_temperatures','max_total_quanta','observables','seed'}:
        raise ValueError('sampling controls duplicate explicit physical arguments')
    # A Q(I=0) energy-tail certificate does not also certify a channel-flux
    # observable. Sample its complete certified occupation-energy range.
    controls.setdefault('energy_max_cm',_certified_polynomial_cutoff(
        zero.fundamentals_cm,zero.x_matrix_cm,zero.y_tensor_cm,max_total_quanta)[1])
    sampling=sample_integer_windowed_wang_landau(zero.fundamentals_cm,zero.x_matrix_cm,
        inverse_temperatures=beta,max_total_quanta=max_total_quanta,observables=callbacks,seed=seed,**controls)
    if (not sampling.diagnostics['measurement_complete']
            or sampling.diagnostics['physical_max_total_quanta']!=max_total_quanta):
        raise RuntimeError('frozen REWL did not measure the complete requested domain')
    if sampling.diagnostics['energy_range_truncated']:
        raise ValueError('partition-only energy truncation does not certify the Miller flux observable')
    density=sampling.diagnostics['density_of_states_by_ladder']
    ground=np.zeros((1,n),dtype=np.int64)
    def assemble(name,callback):
        entry=sampling.microcanonical_properties[name]
        values=entry['mean_by_ladder'].copy()
        # The ground energy bin is isolated by the owner. Its known vacuum
        # observable replaces a stochastic estimate; no excited bin is reset.
        values[:,0]=callback(ground)[0]
        if np.any((density>1e-10)&~np.all(np.isfinite(values.reshape(*values.shape[:2],-1)),axis=2)):
            raise RuntimeError('unmeasured nonempty frozen observable bin; increase measurement budget')
        result=np.einsum('lb,lb...->l...',density,np.nan_to_num(values))
        if np.max(abs(result.imag))>1e-12*max(np.max(abs(result.real)),np.finfo(float).tiny):
            raise FloatingPointError('real Miller observable acquired a nonzero imaginary component')
        return result.real
    thermal=assemble('Miller_thermal_flux',thermal_callback)
    out=dict(schema='matrix.kinetics.miller_frozen_observables.v1',temperatures_K=T,
        energy_origin_cm=origin,scaled_thermal_flux_by_ladder=thermal,
        scaled_thermal_flux=thermal.mean(axis=0),scaled_thermal_flux_standard_error=thermal.std(axis=0,ddof=1)/np.sqrt(len(thermal)),
        action_interval=interval,action_order=action_order,minimum_certified_slope_cm=lower,
        occupation_cutoff=max_total_quanta,occupations_cached=len(cache),sampling=sampling,
        adaptive_samples_used=False,ground_origin='resonance-free perturbative vacuum',
        unstable_mode_sampled=False,global_physical_rate_claimed=False)
    out['upper_action_completion']='saturated P(I_hi), integrated analytically to infinite energy'
    if energy_grid is not None:
        crp=assemble('Miller_transmission',probability_callback)
        out.update(energies_cm=energy_grid,cumulative_probability=crp.mean(axis=0),
            cumulative_probability_by_ladder=crp,finite_action_transmission=True)
    return out


def sct_hdc_cvt_rates(path, electronic_potential_cm, transverse_models, *,
                      temperatures_K, log_reactant_partition, max_total_quanta,
                      sampling_controls=None, replicas=3, seed=61453,
                      path_degeneracy=1., model='sct'):
    """CVT on the supplied path with HDC excited-state Wang--Landau sums.

    The absolute channel ground energy remains the unregularized perturbative
    ZPE. Excitation spacings follow the supplied HDC polynomial. The minimum
    canonical flux selects a dividing surface separately at each temperature;
    standard ground-adiabatic SCT/ZCT kappa then multiplies that CVT rate.
    Finite occupation support and replica error are explicit, not certified
    convergence of the infinite partition function or of the reaction path.
    """
    from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
    from matrix_trinity.quantum_wang_landau import sample_hdcpt2_quantum_wang_landau
    T=_vector(temperatures_K,'temperatures',positive=True)
    q=_vector(log_reactant_partition,'reactant log partition')
    electronic=_vector(electronic_potential_cm,'electronic potential')
    if (q.shape!=T.shape or electronic.shape!=path.arc_bohr_sqrt_amu.shape
            or len(transverse_models)!=len(electronic)):
        raise ValueError('one transverse model per path node and one Q_R per temperature required')
    if isinstance(replicas,bool) or not isinstance(replicas,int) or replicas<2:
        raise ValueError('at least two independent sampling replicas required')
    if isinstance(max_total_quanta,bool) or not isinstance(max_total_quanta,int) or max_total_quanta<1:
        raise ValueError('positive integer common occupation cutoff required')
    controls=dict(sampling_controls or {})
    allowed={'energy_bins','steps','flatness_fraction','minimum_visits_per_bin',
             'check_interval','walkers','device','precision'}
    if set(controls)-allowed:
        raise ValueError('unknown Wang--Landau controls')
    for i,energy in enumerate(transverse_models):
        if (not isinstance(energy,HDCPolynomialEnergy)
                or energy.coordinate_id!=f'{path.basis_id}:{i}'
                or not np.isclose(electronic[i]+energy.zero_point_cm,
                                  path.adiabatic_potential_cm[i],rtol=0,atol=1e-8)):
            raise ValueError('HDC model needs the matching node gauge and perturbative ground origin')
    deg=_positive(path_degeneracy,'path degeneracy')
    beta=HC_OVER_KB_CM_K/T
    result=[]; surfaces=[]; sampling=[]
    correction=sct_thermal_correction(path,T,model=model)
    for r in range(replicas):
        rows=[]; rowinfo=[]
        for i,energy in enumerate(transverse_models):
            dos=sample_hdcpt2_quantum_wang_landau(energy,
                max_total_quanta=max_total_quanta,temperatures_K=tuple(T),
                seed=seed+r*len(electronic)+i,**controls)
            if dos.max_total_quanta!=max_total_quanta or dos.refinement_count<1:
                raise RuntimeError('Wang--Landau refinement/common occupation support not satisfied')
            # Q_trans = exp(-beta E0_PT)*Q_exc_HDC, with no second ZPE factor.
            lograte=np.log(deg*C_CM_S/beta)+dos.log_partition_vibrational-beta*electronic[i]-q
            rows.append(lograte)
            rowinfo.append(dict(refinement_count=dos.refinement_count,
                final_log_modification_factor=dos.final_log_modification_factor,
                occupation_count=dos.state_count))
        rows=np.asarray(rows)
        selected=np.argmin(rows,axis=0)
        if np.any((selected==0)|(selected==len(rows)-1)):
            raise ValueError('CVT dividing surface lies at a path endpoint: extend the supplied path')
        rates=np.exp(rows[selected,np.arange(len(T))])*correction['tunneling_factors']
        if not np.all(np.isfinite(rates)):
            raise FloatingPointError('SCT/CVT rate exceeds floating-point range')
        result.append(rates);surfaces.append(selected);sampling.append(rowinfo)
    result=np.asarray(result)
    return dict(schema='matrix.kinetics.sct_hdc_cvt.v1',temperatures_K=T,
        rates_s1=result.mean(axis=0),standard_error_s1=result.std(axis=0,ddof=1)/np.sqrt(replicas),
        replica_rates_s1=result,variational_node_indices=np.asarray(surfaces),
        tunneling_factors=correction['tunneling_factors'],sampling_diagnostics=sampling,
        transverse_mode_definition=path.transverse_mode_definition,
        occupation_cutoff=max_total_quanta,finite_path=True,
        ground_origin='unregularized_perturbative_zpe',
        excited_energies='prescribed_hdcpt2_polynomial',
        statistical_error_excludes_path_and_occupation_truncation=True)
