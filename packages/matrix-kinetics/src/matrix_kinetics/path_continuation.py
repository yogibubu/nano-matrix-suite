"""Experimental C1 continuation of local SCTST by actual SCT or ZCT path tails.

An action-equivalent central Eckart segment encodes A/B/C of a local QNF.
Outer tails come from the supplied physical path, not fitted Eckart tails.
Value/slope matching selects joins without an arbitrary switching window.
The local zero-curvature assessment bounds the action omitted relative to
that SCT model; it is not a bound against exact multidimensional dynamics.
"""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator,CubicSpline,PPoly
from scipy.optimize import brentq
from .advanced_tunneling import kinetic_scale_cm
from .quartic_path_core import constant_mass_coordinate


class _FinitePathSource:
    """Keep exact supplied boundary samples on a finite scalar polynomial.

    Horner evaluation at the final knot can differ from the interpolation
    datum by an ulp. Only exact boundary coordinates use the supplied datum;
    outside points, derivatives and root operations retain the polynomial's
    original domain and behavior.
    """
    def __init__(self,polynomial,boundary_values):
        values=np.asarray(boundary_values)
        if values.shape!=(2,) or np.iscomplexobj(values) or not np.all(np.isfinite(values)):
            raise ValueError('two finite real source boundary values required')
        self._polynomial=polynomial
        self._boundary_values=np.array(values,dtype=float,copy=True)
        self._boundary_values.setflags(write=False)

    def __getattr__(self,name):
        # Unpickling can query attributes before the polynomial is restored.
        try:polynomial=object.__getattribute__(self,'_polynomial')
        except AttributeError:raise AttributeError(name) from None
        return getattr(polynomial,name)

    def __call__(self,x,nu=0,extrapolate=None):
        values=self._polynomial(x,nu=nu,extrapolate=extrapolate)
        if nu==0:
            coordinates=np.asarray(x)
            values=np.where(coordinates==self.x[0],self._boundary_values[0],values)
            values=np.where(coordinates==self.x[-1],self._boundary_values[1],values)
        return values


@dataclass(frozen=True)
class ActionEquivalentEckartCore:
    A_cm: float
    B_cm: float
    C_cm: float
    rho: float=1.

    def __post_init__(self):
        values=np.array([self.A_cm,self.B_cm,self.C_cm,self.rho])
        if np.iscomplexobj(values) or not np.all(np.isfinite(values)) or self.B_cm<=0 or self.C_cm<=0 or self.rho<1:
            raise ValueError('finite A, positive B/C, and exoergic rho>=1 required')

    @property
    def depth_cm(self):return self.B_cm**2/(4*self.C_cm)*(1-1/self.rho+1/self.rho**2)

    @property
    def alpha(self):return self.B_cm*(1+self.rho)/(self.rho*np.sqrt(2*kinetic_scale_cm()*self.depth_cm))

    def potential(self,x):
        z=np.exp(self.alpha*np.asarray(x))/self.rho;r=self.rho
        return self.A_cm-self.depth_cm+self.depth_cm*((1-r*r)*z/(1+z)+(1+r)**2*z/(1+z)**2)

    def derivative(self,x):
        z=np.exp(self.alpha*np.asarray(x))/self.rho;r=self.rho
        return self.depth_cm*self.alpha*((1-r*r)*z/(1+z)**2+(1+r)**2*z*(1-z)/(1+z)**3)

    def turning_point(self,E,side):
        eps=(E-self.A_cm+self.depth_cm)/self.depth_cm;r=self.rho
        roots=np.roots([1-r*r-eps,2*(1+r-eps),-eps])
        real=roots.real[(abs(roots.imag)<1e-8)&(roots.real>0)]
        points=np.sort(np.log(real*r)/self.alpha)
        if len(points)!=2:raise ValueError('two central turning points required')
        return float(points[0 if side<0 else -1])

    def turning_point_at_drop(self,drop,side):
        """Invert a fractional depth without subtracting two large energies."""
        if side not in (-1,1) or not np.isfinite(drop) or not 0<=drop<1:
            raise ValueError('fractional depth in [0,1) and side +/-1 required')
        y=np.sqrt(drop);r=self.rho
        value=(np.log1p(-y)-np.log1p(y/r)) if side<0 else (np.log1p(y)-np.log1p(-y/r))
        return float(value/self.alpha)


def finite_action(potential,E,left,right,breaks=(),order=24):
    """Classical action on one connected forbidden interval with known roots."""
    points=np.array(breaks);points=points[(points>left)&(points<right)]
    edges=np.r_[left,points,right]
    from numpy.polynomial.legendre import leggauss
    nodes,weights=leggauss(order);angle=(nodes+1)*np.pi/2
    half=np.diff(edges)/2;mid=(edges[1:]+edges[:-1])/2
    x=mid[:,None]-half[:,None]*np.cos(angle)
    integrand=np.sqrt(np.maximum(0.,2*(potential(x)-E)/kinetic_scale_cm()))*np.sin(angle)
    return float(np.pi/2*np.sum(half*(integrand@weights)))



class C1PathContinuation:
    def __init__(self,path,core,*,join_samples=129,join_policy='first_outward',contact_tolerance_cm=0.,allow_source_extrema=False,source_interpolation='pchip',contact_mismatch_budget_cm=None,saddle_resolution_cm=0.):
        if not isinstance(core,ActionEquivalentEckartCore):raise TypeError('action-equivalent core required')
        if join_policy not in ('first_outward','unique'):
            raise ValueError('join_policy must be first_outward or unique')
        if not isinstance(join_samples,(int,np.integer)) or join_samples<3:
            raise ValueError('join_samples must be an integer >=3 (legacy compatibility only)')
        if not np.isfinite(contact_tolerance_cm) or contact_tolerance_cm<0:
            raise ValueError('nonnegative finite contact energy tolerance required')
        if not isinstance(allow_source_extrema,bool):raise ValueError('explicit boolean source-extrema control required')
        self.allow_source_extrema=allow_source_extrema
        self.contact_tolerance_cm=float(contact_tolerance_cm)
        if not np.isfinite(saddle_resolution_cm) or saddle_resolution_cm<0:
            raise ValueError('nonnegative finite saddle resolution required')
        self.saddle_resolution_cm=float(saddle_resolution_cm)
        budget=contact_tolerance_cm if contact_mismatch_budget_cm is None else contact_mismatch_budget_cm
        if np.isnan(budget) or budget<0:raise ValueError('nonnegative contact mismatch budget required')
        self.contact_mismatch_budget_cm=float(budget)
        self.path=path;self.core=core;self.x=constant_mass_coordinate(path)
        if source_interpolation not in ('pchip','cubic_spline'):
            raise ValueError('source_interpolation must be pchip or cubic_spline')
        self.source_interpolation=source_interpolation
        interpolator=PchipInterpolator if source_interpolation=='pchip' else CubicSpline
        boundaries=path.adiabatic_potential_cm[[0,-1]]
        self.source=_FinitePathSource(
            interpolator(self.x,path.adiabatic_potential_cm,extrapolate=False),boundaries)
        self.slope=self.source.derivative()
        stationary=np.asarray(self.slope.roots(extrapolate=False))
        self.source_stationary_points=stationary[np.isfinite(stationary)&(stationary>=self.x[0])&(stationary<=self.x[-1])]
        checks=np.unique(np.r_[self.x,self.source_stationary_points])
        actual_peak=float(checks[np.argmax(self.source(checks))])
        self.peak=0. if allow_source_extrema else actual_peak
        self.join_policy=join_policy;self.joins=[]
        mid=(checks[1:]+checks[:-1])/2;derivatives=self.slope(mid)
        self._source_monotone=(np.all(derivatives[mid<actual_peak]>=-1e-10) and np.all(derivatives[mid>actual_peak]<=1e-10))
        floor=max(min(float(self.source(self.x[0])),float(self.source(self.x[-1]))),core.A_cm-core.depth_cm)
        ceiling=min(core.A_cm,float(max(self.source(checks))))
        if floor>=ceiling:raise ValueError('no open common subbarrier interval')
        if not self._source_monotone and not allow_source_extrema:
            raise ValueError('multiple source extrema require a separate continuation protocol')
        for side in [-1,1]:
            side_floor=max(float(self.source(self.x[0 if side<0 else -1])),core.A_cm-core.depth_cm)
            all_candidates=self._join_candidates(side,side_floor,ceiling)
            # A glancing intersection inside the declared saddle resolution
            # can appear/disappear when a smooth source is refined. Preserve
            # its diagnostics, but determine the tail from resolved roots.
            resolved_ceiling=ceiling-self.saddle_resolution_cm
            candidates=[q for q in all_candidates if q['energy_cm']<resolved_ceiling]
            unresolved=[q for q in all_candidates if q['energy_cm']>=resolved_ceiling]
            if not candidates:
                contact=self._finite_contact(side,side_floor,resolved_ceiling) if contact_tolerance_cm>0 and join_policy!='unique' else None
                if contact is None:
                    raise ValueError('no C1 source/core join on '+('reactant' if side<0 else 'product')+' side')
                contact['unresolved_saddle_intersections']=unresolved
                self.joins.append(contact)
                continue
            if join_policy=='unique' and len(candidates)!=1:
                raise ValueError('ambiguous C1 source/core join under unique policy')
            # Follow the local core from its saddle towards the asymptote and
            # use its FIRST value/slope intersection. This topological rule
            # uses neither a reference rate nor a fitted switching window.
            chosen=max(candidates,key=lambda item:item['energy_cm'])
            self.joins.append(dict(**chosen,number_of_intersections=len(candidates),
                candidates=candidates,unresolved_saddle_intersections=unresolved))
        self.left=self.x[0]-self.joins[0]['shift'];self.right=self.x[-1]-self.joins[1]['shift']
        # Translate the polynomial knots, not each query back to source space.
        # A subtract/add round trip can otherwise leave a closed source interval
        # by an ulp. Coefficients and physical support stay unchanged; no fit,
        # extrapolation or tolerance-based clipping is introduced.
        self._translated_sources=[]
        for join in self.joins:
            knots=self.source.x-join['shift']
            if np.any(np.diff(knots)<=0):
                raise ValueError('source translation is unresolved at the supplied knot spacing')
            self._translated_sources.append(_FinitePathSource(PPoly.construct_fast(
                self.source.c,knots,extrapolate=False,axis=self.source.axis),boundaries))

    def _join_candidates(self,side,floor,ceiling):
        """Isolate every C1 intersection on every cubic source segment.

        Write v=(1+rho)z/(1+z)-1, so V=A-D*v**2. Then
        core_slope**2/K = F(y)+side*H(y)*sqrt(y), y=(A-V)/D,
        K=4*D**2*alpha**2/(1+rho)**2. On a PCHIP segment V is cubic:
        F=y*((rho-y)**2+(rho-1)**2*y), H=2*(rho-1)*y*(rho-y).
        For rho=1 the equation is degree <=9; otherwise squaring gives degree
        <=18 and the original unsquared slopes remove extraneous roots.
        Segment coordinates are normalized to [-1,1] for conditioning. Unlike
        energy-grid sign scans this also finds close pairs and tangent roots.
        """
        from numpy.polynomial import Polynomial,Chebyshev
        core=self.core;r=core.rho;D=core.depth_cm
        scale=4*D*D*core.alpha**2/(1+r)**2
        candidates=[]
        for k,(a,b) in enumerate(zip(self.x[:-1],self.x[1:])):
            if (side<0 and a>=self.peak) or (side>0 and b<=self.peak):continue
            bounds=[float(self.source(a)),float(self.source(b))]
            if self.source_interpolation=='cubic_spline':
                extrema=self.source_stationary_points[(self.source_stationary_points>a)&(self.source_stationary_points<b)]
                bounds.extend(self.source(extrema).tolist())
            if max(bounds)<=floor or min(bounds)>=ceiling:continue
            half=(b-a)/2
            V=Polynomial(self.source.c[:,k][::-1])(Polynomial([half,half]))
            dy=V.deriv()/half;y=(core.A_cm-V)/D
            F=y*((r-y)**2+(r-1)**2*y)
            L=dy**2/scale-F
            H=2*(r-1)*y*(r-y)
            equation=L if r==1 else L**2-H**2*y
            norm=np.max(abs(equation.coef))
            if norm==0:
                raise ValueError('ambiguous continuum of C1 intersections')
            roots=(equation/norm).convert(kind=Chebyshev).roots()
            for t in roots:
                if abs(t.imag)>2e-6 or not -1-1e-9<=t.real<=1+1e-9:continue
                t=float(np.clip(t.real,-1,1));x=a+(t+1)*half
                E=float(self.source(x))
                if not floor+1e-9<E<ceiling-1e-9:continue
                z=core.turning_point(E,side)
                residual=abs(float(self.slope(x)))-abs(float(core.derivative(z)))
                if abs(residual)>max(2e-7,2e-10*abs(float(self.slope(x)))):continue
                if not self._admissible_source_join(x,E,side):continue
                if any(abs(x-item['source_x'])<1e-8 for item in candidates):continue
                candidates.append(dict(energy_cm=E,core_x=z,source_x=x,
                    shift=x-z,slope_residual=residual))
        return sorted(candidates,key=lambda item:item['energy_cm'],reverse=True)

    def _finite_contact(self,side,floor,ceiling):
        """C1 quadratic contact bridge for a resolved near miss, never a fit.

        A direct tangency can disappear under source refinement. Permit a
        bridge only at an INTERIOR local minimum of the absolute slope
        mismatch, with |delta slope|*|core turning distance| <= the declared
        contact energy scale. This is a protocol tolerance, not a rigorous
        potential-error bound. Its energy span equals that scale. Its
        spatial width 2*deltaE/(|dV_core|+|dV_source|) is fixed by the two
        endpoint slopes; the resulting quadratic is strictly monotone.
        Core A/B/C and the entire outer source shape are preserved. The source
        translation is fixed by the bridge, as for an exact intersection.
        No endpoint minimum, rate fit, clipping, or automatic tolerance growth.
        """
        from scipy.optimize import minimize_scalar
        tolerance=self.contact_tolerance_cm
        def residual(E):
            try:
                y=self.source_turning_point(E,side);z=self.core.turning_point(E,side)
            except ValueError:return np.inf
            return abs(float(self.slope(y)))-abs(float(self.core.derivative(z)))
        energies=np.unique(np.r_[floor,ceiling,np.asarray(self.source(self.x)),np.asarray(self.source(self.source_stationary_points))])
        energies=energies[(energies>=floor)&(energies<=ceiling)]
        contacts=[];trials=list(energies[1:-1])
        for lo,hi in zip(energies[:-1],energies[1:]):
            if hi-lo<1e-6:continue
            trial=minimize_scalar(lambda E:abs(residual(E)),bounds=(lo+1e-9,hi-1e-9),method='bounded',
                                  options={'xatol':1e-8})
            trials.append(float(trial.x))
        for E in trials:
            delta=1e-3
            if not floor+tolerance/2<E<ceiling-tolerance/2:continue
            error=abs(residual(E))
            if not np.isfinite(error):continue
            if error>min(abs(residual(E-delta)),abs(residual(E+delta)))+1e-9:continue
            z=self.core.turning_point(E,side)
            if error*abs(z)>self.contact_mismatch_budget_cm:continue
            inner=E+tolerance/2;outer=E-tolerance/2
            xi=self.core.turning_point(inner,side);ys=self.source_turning_point(outer,side)
            di=float(self.core.derivative(xi));do=float(self.slope(ys))
            if side*di>=0 or side*do>=0:continue
            if not self._admissible_source_join(ys,outer,side):continue
            width=2*tolerance/(abs(di)+abs(do));xo=xi+side*width
            contacts.append(dict(energy_cm=inner,core_x=xi,source_x=ys,shift=ys-xo,
                number_of_intersections=0,candidates=[],slope_residual=0.,
                contact_energy_cm=E,unbridged_slope_residual=residual(E),
                slope_mismatch_energy_scale_cm=error*abs(z),bridge_outer_energy_cm=outer,
                bridge_outer_x=xo,bridge_linear=di,bridge_quadratic=(do-di)/(2*(xo-xi)),
                bridge_energy_span_cm=tolerance,method='finite monotone quadratic C1 contact'))
        return min(contacts,key=lambda item:(abs(item['unbridged_slope_residual']),-item['contact_energy_cm'])) if contacts else None

    def _admissible_source_join(self,x,E,side):
        if self.allow_source_extrema:
            return side*x>0 and side*float(self.slope(x))<0
        if self._source_monotone:return True
        values=np.asarray(self.source(self.x))
        outer=values[self.x<x] if side<0 else values[self.x>x]
        sequence=np.r_[outer,E] if side<0 else np.r_[E,outer]
        if np.any(side*np.diff(sequence)>1e-8):return False
        inner=values[(self.x>min(x,self.peak))&(self.x<max(x,self.peak))]
        return not len(inner) or min(inner)>=E-1e-8

    def source_turning_point(self,E,side):
        if self._source_monotone and not self.allow_source_extrema:
            bounds=(self.x[0],self.peak) if side<0 else (self.peak,self.x[-1])
            return brentq(lambda x:float(self.source(x))-E,*bounds,xtol=1e-12)
        roots=np.asarray(self.source.solve(E,extrapolate=False))
        roots=roots[roots<=self.peak] if side<0 else roots[roots>=self.peak]
        if not len(roots):raise ValueError('no source turning point on requested side')
        if self.allow_source_extrema:
            roots=roots[side*self.slope(roots)<0]
            if not len(roots):raise ValueError('no outgoing source turning point on requested side')
            return float(roots[np.argmin(abs(roots))])
        return float(min(roots) if side<0 else max(roots))

    def potential(self,x):
        values=np.asarray(x);flat=values.ravel();out=np.asarray(self.core.potential(flat)).copy()
        for side,join,source in zip([-1,1],self.joins,self._translated_sources):
            outer=join.get('bridge_outer_x',join['core_x'])
            tail=side*(flat-outer)>0
            out[tail]=source(flat[tail])
            if 'bridge_outer_x' in join:
                bridge=(side*(flat-join['core_x'])>0)&~tail
                t=flat[bridge]-join['core_x']
                out[bridge]=join['energy_cm']+join['bridge_linear']*t+join['bridge_quadratic']*t*t
        return out.reshape(values.shape)

    def action(self,E,*,order=24):
        if self.allow_source_extrema and not self._source_monotone:
            raise ValueError('nonmonotone continuation requires coherent operator transmission')
        if not max(float(self.source(self.x[0])),float(self.source(self.x[-1])))<E<self.core.A_cm:
            raise ValueError('open subbarrier energy required')
        l,r=self.joins
        def turning(join,side):
            if E>=join['energy_cm']:return self.core.turning_point(E,side)
            if 'bridge_outer_x' in join and E>join['bridge_outer_energy_cm']:
                return brentq(lambda x:float(self.potential(x))-E,
                              *sorted([join['core_x'],join['bridge_outer_x']]),xtol=1e-12)
            return self.source_turning_point(E,side)-join['shift']
        left=turning(l,-1);right=turning(r,1)
        # Keep the interpolant knots and C1 joins as integration breakpoints.
        knots=np.r_[self.x[self.x<l['source_x']]-l['shift'],l.get('bridge_outer_x',l['core_x']),l['core_x'],r['core_x'],r.get('bridge_outer_x',r['core_x']),self.x[self.x>r['source_x']]-r['shift']]
        return finite_action(self.potential,E,left,right,np.unique(knots),order)

    def metadata(self):
        return dict(experimental=True,matching='C1 value and slope intersection',join_policy=self.join_policy,
            root_isolation='segmentwise polynomial; no energy search grid',
            free_switching_window=False,contact_tolerance_cm=self.contact_tolerance_cm,joins=self.joins,
            source_extrema_retained=self.allow_source_extrema,source_interpolation=self.source_interpolation,
            saddle_resolution_cm=self.saddle_resolution_cm,
            contact_mismatch_budget_cm=self.contact_mismatch_budget_cm if np.isfinite(self.contact_mismatch_budget_cm) else None,
            coherent_operator_required=self.allow_source_extrema and not self._source_monotone,
            contact_control='declared protocol energy scale; not an absolute potential-error certificate',
            contact_policy='minimum absolute slope mismatch at an interior local minimum; highest-energy tie',
            core='SCTST A/B/C action-equivalent Eckart middle segment',
            tail='actual supplied path in its constant-mass action coordinate',
            quantum_ordering='classical action representation; A already contains the channel quantum scalar',
            absolute_molecular_accuracy_qualified=False)


def curvature_tail_action_bound(path,energies,*,left_arc,right_arc):
    """Bound |log P_ZCT/P_SCT| by 2*omitted action outside declared joins.

    Uses the supplied SCT effective mass, including any turning-distance
    derivative contribution. The norm accounts for possible cancellation.
    It certifies closeness to this SCT model, not correctness of either model.
    """
    s=path.arc_bohr_sqrt_amu;V=PchipInterpolator(s,path.adiabatic_potential_cm)
    m=PchipInterpolator(s,path.effective_mass_ratio)
    from numpy.polynomial.legendre import leggauss
    nodes,weights=leggauss(24)
    edges=np.unique(np.r_[s,left_arc,right_arc]);edges=edges[(edges>=s[0])&(edges<=s[-1])]
    half=np.diff(edges)/2;mid=(edges[1:]+edges[:-1])/2
    keep=(mid<=left_arc)|(mid>=right_arc);half=half[keep];mid=mid[keep]
    x=mid[:,None]+half[:,None]*nodes
    potentials=V(x);difference=abs(1-np.sqrt(m(x)));errors=[]
    for E in np.asarray(energies):
        integrand=np.sqrt(np.maximum(0.,2*(potentials-E)/kinetic_scale_cm()))*difference
        errors.append(float(np.sum(half*(integrand@weights))))
    errors=np.array(errors)
    return dict(energies_cm=np.asarray(energies),omitted_action_upper_bound=errors,
        log_probability_error_upper_bound=2*errors,
        relative_probability_error_upper_bound=np.expm1(2*errors),
        bound_against='supplied SCT effective-mass model, not exact multidimensional scattering')


def select_zero_curvature_tails(path,energies,*,protected_interval,probability_budget=.05,
                               curvature_candidates=(.1,.05,.025,.0125,.00625,0.)):
    """Select the largest predeclared curvature cutoff passing an action bound.

    The common central interval stays unchanged. On outer tails, a C2 rule
    uses ZCT for kappa*t <= cutoff/2 and SCT for kappa*t >= cutoff. The
    bound is maximal at the lowest energy, hence covers all higher energies.
    No exact quantum probability or rate enters the selection.
    """
    from dataclasses import replace
    from numpy.polynomial.legendre import leggauss
    s=path.arc_bohr_sqrt_amu;V=PchipInterpolator(s,path.adiabatic_potential_cm)
    m=path.effective_mass_ratio;index=path.curvature_norm*path.turning_distance_bohr_sqrt_amu
    left,right=map(float,protected_interval)
    if not s[0]<left<0<right<s[-1] or not 0<probability_budget<1:
        raise ValueError('central protected interval and positive relative probability budget required')
    energies=np.asarray(energies,float)
    if energies.ndim!=1 or not len(energies) or not np.all(np.isfinite(energies)):
        raise ValueError('finite nonempty energy vector required')
    boundary_index=PchipInterpolator(s,index)([left,right])
    nodes,weights=leggauss(32);half=np.diff(s)/2;mid=(s[1:]+s[:-1])/2
    x=mid[:,None]+half[:,None]*nodes
    reference=PchipInterpolator(s,m)(x);amplitude=np.sqrt(np.maximum(0.,2*(V(x)-min(energies))/kinetic_scale_cm()))
    history=[]
    for cutoff in curvature_candidates:
        if cutoff<0:raise ValueError('nonnegative curvature cutoffs required')
        if cutoff>min(boundary_index):continue
        if cutoff==0:weight=np.zeros(len(s))
        else:
            t=np.clip((index-cutoff/2)/(cutoff/2),0.,1.)
            weight=1-t**3*(10-15*t+6*t*t)
            weight[(s>=left)&(s<=right)]=0.
        candidate=m+(1-m)*weight
        difference=abs(np.sqrt(PchipInterpolator(s,candidate)(x))-np.sqrt(reference))
        omitted=float(np.sum(half*((amplitude*difference)@weights)))
        bound=float(np.expm1(2*omitted));history.append(dict(curvature_cutoff=cutoff,relative_probability_bound=bound))
        if bound<=probability_budget:
            return replace(path,effective_mass_ratio=candidate),dict(curvature_cutoff=cutoff,
                probability_budget=probability_budget,relative_probability_error_bound=bound,
                omitted_action_bound=omitted,applies_to_all_energies_at_or_above_cm=float(min(energies)),
                protected_interval=[left,right],tested_cutoffs=history,
                pure_ZCT_arc_fraction=float(np.trapezoid((weight==1).astype(float),s)/(s[-1]-s[0])),transition_arc_fraction=float(np.trapezoid(((weight>0)&(weight<1)).astype(float),s)/(s[-1]-s[0])),
                independent_of_quantum_reference=True,bound_against='supplied SCT action model')
    raise ValueError('curvature candidates must include the unchanged SCT limit to provide a fallback')
