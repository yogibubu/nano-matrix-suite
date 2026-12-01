"""Experimental spatial SCTST core / SCT-tail effective one-dimensional operator.

This is distinct from energy-only action interpolation. The central operator
has a prescribed quartic quantum normal form. Outside a C2 replacement
window, the SCT potential and constant-mass action coordinate are retained.
Scattering on this effective 1D operator is not exact molecular scattering.
"""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from .advanced_tunneling import SCTPath,kinetic_scale_cm


@dataclass(frozen=True)
class QuarticNormalFormCore:
    energy_zero_action_cm: float
    action_linear_cm: float
    action_quadratic_cm: float

    def __post_init__(self):
        values=np.asarray([self.energy_zero_action_cm,self.action_linear_cm,self.action_quadratic_cm])
        if np.iscomplexobj(values) or not np.all(np.isfinite(values)) or self.action_linear_cm<=0:
            raise ValueError('finite coefficients and positive local reactive action slope required')

    def potential(self,x):
        """Effective potential whose quantum QNF is A+B*I+C*I**2 through order 4.

        For a symmetric quartic barrier the resonant quartic operator contributes
        C*(I**2-1/4). Thus its physical operator top is A+C/4, not A.
        This scalar avoids counting the quantum normal-form constant twice.
        """
        K=kinetic_scale_cm();A=self.energy_zero_action_cm;B=self.action_linear_cm;C=self.action_quadratic_cm
        x=np.asarray(x)
        return A+C/4-B*B*x*x/(2*K)+2*B*B*C*x**4/(3*K*K)

    def require_decreasing_quartic(self,radius):
        if radius<=0 or not np.isfinite(radius):raise ValueError('positive finite core radius required')
        C=self.action_quadratic_cm
        if C>0 and radius>=np.sqrt(3*kinetic_scale_cm()/(8*C)):
            raise ValueError('quartic core reaches its spurious outer minimum')


def constant_mass_coordinate(path,center_arc=0.,order=12):
    if not isinstance(path,SCTPath):raise TypeError('SCTPath required')
    s=path.arc_bohr_sqrt_amu
    if not s[0]<center_arc<s[-1]:raise ValueError('center must lie inside the supplied path')
    from numpy.polynomial.legendre import leggauss
    nodes,weights=leggauss(order)
    ratios=path.effective_mass_ratio
    # The integral of a constant metric is exact. Quadrature/cumulative sums
    # must not move the supplied endpoints even by an ulp when the mass is one.
    if np.all(ratios==ratios[0]):
        return (s-center_arc)*np.sqrt(ratios[0])
    half=np.diff(s)/2;mid=(s[1:]+s[:-1])/2
    mass=PchipInterpolator(s,path.effective_mass_ratio,extrapolate=False)
    increments=half*(np.sqrt(mass(mid[:,None]+half[:,None]*nodes))@weights)
    x=np.r_[0.,np.cumsum(increments)]
    x-=float(PchipInterpolator(s,x)(center_arc))
    return x


class SpatialQuarticCompletion:
    """Replace the actual central contribution, including for deep trajectories.

    Bounds are in the constant-mass coordinate and must be selected without
    fitting quantum rate data. The quartic is used only before its outer
    reversal. No potential extrema are clipped or removed.
    """
    def __init__(self,path,core,window,*,center_arc=0.):
        if not isinstance(core,QuarticNormalFormCore):raise TypeError('quartic normal-form core required')
        self.x=constant_mass_coordinate(path,center_arc)
        bounds=np.asarray(window)
        if (bounds.shape!=(4,) or np.iscomplexobj(bounds) or not np.all(np.isfinite(bounds)) or
            not self.x[0]<bounds[0]<bounds[1]<0<bounds[2]<bounds[3]<self.x[-1]):
            raise ValueError('ordered outer/inner bounds straddling the core required')
        core.require_decreasing_quartic(float(max(abs(bounds))))
        self.window=tuple(map(float,bounds));self.core=core;self.path=path
        self.source=PchipInterpolator(self.x,path.adiabatic_potential_cm,extrapolate=False)

    def weight(self,x):
        x=np.asarray(x);lo,li,ri,ro=self.window
        left=np.clip((x-lo)/(li-lo),0.,1.);right=np.clip((ro-x)/(ro-ri),0.,1.)
        smooth=lambda t:t**3*(10+t*(-15+6*t))
        return smooth(left)*smooth(right)

    def potential(self,x):
        x=np.asarray(x);w=self.weight(x)
        return (1-w)*self.source(x)+w*self.core.potential(x)

    def metadata(self):
        return dict(schema='matrix.kinetics.spatial_quartic_completion.v1',experimental=True,
            model='quantum_QNF4_core_with_SCT_tail_effective_1D_operator',
            constant_mass_coordinate='dx=sqrt(m_SCT(s))*ds',window=self.window,
            central_quantum_constant_correction_cm=self.core.action_quadratic_cm/4,
            central_operator_normal_form_order=4,core_replacement_persists_in_deep_tunneling=True,
            spatial_weight='compact_quintic_C2',tail_unchanged_outside_window=True,
            exact_multidimensional_scattering=False)


def discrete_1d_transmission(grid,potential,energies,*,check_flux=False):
    """Vectorized nearest-neighbour resolvent, with two explicit open leads.

    The grid only samples the supplied effective analytic/interpolated model;
    no electronic energies are acquired. No reflected above-barrier action is
    assumed. Uniform lattice refinement is a separate convergence control.
    """
    x=np.asarray(grid);V=np.asarray(potential);E=np.asarray(energies)
    if (x.ndim!=1 or len(x)<5 or V.shape!=x.shape or E.ndim!=1 or
            not all(np.all(np.isfinite(v)) for v in (x,V,E)) or
            not np.allclose(np.diff(x),x[1]-x[0],rtol=1e-8,atol=1e-12) or x[1]<=x[0]):
        raise ValueError('finite uniform grid, potential and energy array required')
    hopping=kinetic_scale_cm()/(2*(x[1]-x[0])**2)
    def self_energy(v):
        z=E-v-2*hopping;root=np.sqrt(z*z-4*hopping*hopping+0j)
        sigma=(z-root)/2
        return np.where(abs(sigma)>hopping*(1+1e-12),(z+root)/2,sigma)
    left,right=self_energy(V[0]),self_energy(V[-1]);gleft,gright=-2*left.imag,-2*right.imag
    opened=(gleft>0)&(gright>0)
    active=np.where(opened)[0];logT=np.full(E.shape,-np.inf);flux=None
    if len(active):
        energy=E[active];l=left[active];r=right[active]
        pivot=energy-V[0]-2*hopping-l;logdet=np.log(abs(pivot))
        for v in V[1:-1]:
            pivot=energy-v-2*hopping-hopping*hopping/pivot;logdet+=np.log(abs(pivot))
        pivot=energy-V[-1]-2*hopping-hopping*hopping/pivot-r;logdet+=np.log(abs(pivot))
        result=np.log(gleft[active]*gright[active])+2*((len(x)-1)*np.log(hopping)-logdet)
        if np.max(result)>1e-6:raise RuntimeError('discrete scattering transmission exceeds unity')
        logT[active]=np.minimum(result,0.)
        if check_flux:
            g=1/(energy-V[-1]-2*hopping-r)
            for v in V[-2:0:-1]:g=1/(energy-v-2*hopping-hopping*hopping*g)
            g00=1/(energy-V[0]-2*hopping-l-hopping*hopping*g)
            reflection=abs(1-1j*gleft[active]*g00)**2
            flux=float(np.max(abs(reflection+np.exp(logT[active])-1)))
    return dict(log_transmission=logT,maximum_flux_error=flux,
        physical_model='one-dimensional effective operator',grid_points=len(x))
