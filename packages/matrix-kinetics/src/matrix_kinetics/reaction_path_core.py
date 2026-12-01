"""Reaction-energy and path-length constraints for a local SCTST barrier.

These are local action representatives for use inside a spatial continuation.
The supplied physical tails retain ownership of the separated-channel limits.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import PchipInterpolator
from .path_continuation import ActionEquivalentEckartCore


class ReactionAsymmetricCore:
    """Match A/B/C and the signed product-minus-reactant energy difference."""
    def __init__(self, A_cm, B_cm, C_cm, *, reaction_energy_cm):
        if not np.isfinite(reaction_energy_cm) or np.iscomplexobj(reaction_energy_cm):
            raise ValueError('finite real product-minus-reactant energy required')
        symmetric = ActionEquivalentEckartCore(A_cm, B_cm, C_cm)
        q = abs(float(reaction_energy_cm))
        ratio = q/symmetric.depth_cm
        if not np.isfinite(ratio):
            raise ValueError('reaction energy exceeds the finite core scale')
        # A finite bracket follows from D(rho)>=3/4 D(1), rho>=1.
        upper = np.sqrt(1+4*ratio/3)+1
        rho = 1. if q == 0 else brentq(
            lambda r: (r*r-1)*(1-1/r+1/r**2)-ratio,1.,upper,
            xtol=1e-13,rtol=1e-14)
        self.base = ActionEquivalentEckartCore(A_cm,B_cm,C_cm,rho)
        self.orientation = -1 if reaction_energy_cm > 0 else 1
        self.reaction_energy_cm = float(reaction_energy_cm)
        self.A_cm,self.B_cm,self.C_cm = float(A_cm),float(B_cm),float(C_cm)
        self.depth_cm,self.rho = self.base.depth_cm,self.base.rho

    def potential(self,x):
        return self.base.potential(self.orientation*np.asarray(x))

    def derivative(self,x):
        return self.orientation*self.base.derivative(self.orientation*np.asarray(x))

    def turning_point(self,E,side):
        if side not in (-1,1):
            raise ValueError('side must be -1 or +1')
        if np.ndim(E)!=0 or np.iscomplexobj(E) or not np.isfinite(E):
            raise ValueError('one finite real turning energy required')
        return float(self._branches(np.sqrt((self.A_cm-E)/self.depth_cm))[side==1])

    def turning_point_at_drop(self,drop,side):
        if side not in (-1,1) or not np.isfinite(drop) or not 0<=drop<1:
            raise ValueError('fractional depth in [0,1) and side +/-1 required')
        return float(self._branches(np.sqrt(drop))[side==1])

    def _branches(self,y):
        """Stable vectorized inverse in the common two-sided energy interval."""
        y=np.asarray(y,float);r=self.rho;a=self.base.alpha
        if not np.all(np.isfinite(y)) or np.any(y<0) or np.any(y>=1):
            raise ValueError('turning level outside common local barrier depth')
        left=(np.log1p(-y)-np.log1p(y/r))/a
        right=(np.log1p(y)-np.log1p(-y/r))/a
        return (left,right) if self.orientation==1 else (-right,-left)

    def _branch_derivatives(self,y):
        y=np.asarray(y,float);r=self.rho;a=self.base.alpha
        left=(-1/(1-y)-1/(r+y))/a
        right=(1/(1+y)+1/(r-y))/a
        return (left,right) if self.orientation==1 else (-right,-left)

    def metadata(self):
        return dict(schema='matrix.kinetics.reaction_constrained_core.v1',
                    reaction_energy_definition='product minus reactant',
                    reaction_energy_cm=self.reaction_energy_cm,rho=self.rho,
                    orientation=self.orientation,reference='local A/B/C and reaction energy')


class PathLengthShearedCore:
    """Redistribute local turning-point width without changing its action.

    The two inverse branches receive the SAME displacement, so their width
    and hence their classical forbidden action remain unchanged. Inside the
    inner depth fraction the original local field is exactly retained.
    Across the transition, positive increments of width are apportioned
    according to the supplied two path lengths. This derivative construction
    guarantees monotone branches, rather than repairing folded potentials.
    The representation is deliberately local, ending at the outer fraction;
    it is not extrapolated to replace physical separated-channel tails.
    """
    def __init__(self,core,*,left_length,right_length,inner_drop_fraction=.1,
                 outer_drop_fraction=.8,quadrature_order=24,
                 allocation_levels=None,right_increment_fractions=None):
        if not isinstance(core,ReactionAsymmetricCore):
            raise TypeError('reaction-constrained local core required')
        lengths=np.array([left_length,right_length])
        if np.iscomplexobj(lengths) or not np.all(np.isfinite(lengths)) or np.any(lengths<=0):
            raise ValueError('positive finite path lengths required')
        if not 0<inner_drop_fraction<outer_drop_fraction<1:
            raise ValueError('ordered inner/outer depth fractions required')
        if not isinstance(quadrature_order,int) or quadrature_order<8:
            raise ValueError('integer quadrature order >=8 required')
        self.base=core
        self.A_cm,self.B_cm,self.C_cm=core.A_cm,core.B_cm,core.C_cm
        self.depth_cm=core.depth_cm
        self.inner_drop_fraction=float(inner_drop_fraction)
        self.outer_drop_fraction=float(outer_drop_fraction)
        self.turning_point_energy_floor_cm=self.A_cm-self.outer_drop_fraction*self.depth_cm
        self.lengths=lengths.astype(float)
        self.right_fraction=float(lengths[1]/sum(lengths))
        self.y0,self.y1=np.sqrt([inner_drop_fraction,outer_drop_fraction])
        q,qw=np.polynomial.legendre.leggauss(quadrature_order)
        self.q,self.qw=(q+1)/2,qw/2
        self._allocation=None
        if allocation_levels is None and right_increment_fractions is not None:
            raise ValueError('allocation levels and fractions must be supplied together')
        if allocation_levels is not None:
            if np.iscomplexobj(allocation_levels) or np.iscomplexobj(right_increment_fractions):
                raise ValueError('real allocation levels and fractions required')
            levels=np.asarray(allocation_levels,float);fractions=np.asarray(right_increment_fractions,float)
            if (levels.ndim!=1 or len(levels)<2 or fractions.shape!=levels.shape
                    or not np.all(np.isfinite(levels)) or not np.all(np.isfinite(fractions))
                    or np.any(np.diff(levels)<=0) or np.any(fractions<=0) or np.any(fractions>=1)
                    or abs(levels[0]-inner_drop_fraction)>1e-12
                    or abs(levels[-1]-outer_drop_fraction)>1e-12):
                raise ValueError('ordered allocation levels covering the transition and fractions in (0,1) required')
            self._allocation=PchipInterpolator(levels,fractions,extrapolate=False)
            self._integration_edges=np.sqrt(levels)
        else:
            self._integration_edges=np.array([self.y0,self.y1])
        edges=self._integration_edges
        z=edges[:-1,None]+np.diff(edges)[:,None]*self.q
        integrals=np.diff(edges)*np.sum(self._integrand(z)*self.qw,axis=-1)
        self._prefix=np.r_[0.,np.cumsum(integrals)]
        # Seeds for exact Newton inversion, not a tabulated potential.
        y=np.linspace(0.,self.y1,257)
        l,r=self._branches(y)
        if np.any(np.diff(l)>=0) or np.any(np.diff(r)<=0):
            raise ArithmeticError('nonmonotone inverse branches')
        self._seeds=[PchipInterpolator(l[::-1],y[::-1],extrapolate=False),
                     PchipInterpolator(r,y,extrapolate=False)]
        self._limits=(float(l[-1]),float(r[-1]))

    def _fraction(self,y):
        if self._allocation is None:
            return self.right_fraction
        levels=np.clip(np.asarray(y)**2,self.inner_drop_fraction,self.outer_drop_fraction)
        return self._allocation(levels)

    def _integrand(self,z):
        t=np.clip((z*z-self.inner_drop_fraction)/(self.outer_drop_fraction-self.inner_drop_fraction),0.,1.)
        h=t**3*(10+t*(-15+6*t))
        dl,dr=self.base._branch_derivatives(z)
        return h*(self._fraction(z)*(dr-dl)-dr)

    def _shear(self,y):
        y=np.asarray(y,float)
        end=np.maximum(y,self.y0)
        indices=np.minimum(np.searchsorted(self._integration_edges,end,side='right')-1,len(self._integration_edges)-2)
        start=self._integration_edges[indices]
        z=start[...,None]+(end-start)[...,None]*self.q
        return self._prefix[indices]+(end-start)*np.sum(self._integrand(z)*self.qw,axis=-1)

    @classmethod
    def from_reaction_path(cls,core,path,*,inner_drop_fraction=.1,outer_drop_fraction=.8,geometry_nodes=65):
        """Allocate width increments from the two IRC branches at equal drops.

        Levels are measured below the source energy at the saddle. The two
        nearest roots straddling s=0 bound its connected forbidden component.
        Implicit inverse slopes determine the two incremental lengths. Source
        gaps or missing branches are rejected; no tail extrapolation occurs.
        """
        from .quartic_path_core import constant_mass_coordinate
        if not isinstance(geometry_nodes,int) or geometry_nodes<9:
            raise ValueError('at least nine geometric interpolation levels required')
        x=constant_mass_coordinate(path)
        source=PchipInterpolator(x,path.adiabatic_potential_cm,extrapolate=False)
        derivative=source.derivative();top=float(source(0.))
        levels=np.linspace(inner_drop_fraction,outer_drop_fraction,geometry_nodes)
        fractions=[]
        for drop in levels:
            roots=np.asarray(source.solve(top-drop*core.depth_cm,extrapolate=False))
            left=roots[np.isfinite(roots)&(roots<0)]
            right=roots[np.isfinite(roots)&(roots>0)]
            if not len(left) or not len(right):
                raise ValueError('two acquired IRC branches required at every allocation level')
            dl=float(derivative(max(left)));dr=-float(derivative(min(right)))
            if dl<=0 or dr<=0:
                raise ValueError('monotone outward IRC branches required')
            fractions.append(dl/(dl+dr))
        result=cls(core,left_length=-x[0],right_length=x[-1],inner_drop_fraction=inner_drop_fraction,
                   outer_drop_fraction=outer_drop_fraction,quadrature_order=8,
                   allocation_levels=levels,right_increment_fractions=fractions)
        result.geometry_nodes=geometry_nodes
        return result

    def _branches(self,y):
        l,r=self.base._branches(y);c=self._shear(y)
        return l+c,r+c

    def _branch_derivatives(self,y):
        dl,dr=self.base._branch_derivatives(y)
        t=np.clip((np.asarray(y)**2-self.inner_drop_fraction)/
                  (self.outer_drop_fraction-self.inner_drop_fraction),0.,1.)
        h=t**3*(10+t*(-15+6*t))
        shift=h*(self._fraction(y)*(dr-dl)-dr)
        return dl+shift,dr+shift

    def turning_point(self,E,side):
        if side not in (-1,1):
            raise ValueError('side must be -1 or +1')
        drop=(self.A_cm-E)/self.depth_cm
        roundoff=8*np.finfo(float).eps*max(abs(self.A_cm),abs(E),self.depth_cm)/self.depth_cm
        if not np.isfinite(drop) or drop < -roundoff or drop>self.outer_drop_fraction+max(1e-12,roundoff):
            raise ValueError('turning level outside local representation')
        return self.turning_point_at_drop(float(np.clip(drop,0.,self.outer_drop_fraction)),side)

    def turning_point_at_drop(self,drop,side):
        if side not in (-1,1) or not np.isfinite(drop) or not 0<=drop<=self.outer_drop_fraction:
            raise ValueError('fractional depth outside local representation')
        return float(self._branches(np.sqrt(drop))[side==1])

    def potential(self,x):
        x=np.asarray(x)
        if np.iscomplexobj(x) or not np.all(np.isfinite(x)):
            raise ValueError('finite real positions required')
        if np.any(x<self._limits[0]-1e-12) or np.any(x>self._limits[1]+1e-12):
            raise ValueError('outside local representation; use physical tails')
        flat=x.astype(float).ravel();y=np.zeros(len(flat))
        for i,select in enumerate([flat<0,flat>=0]):
            if not np.any(select):continue
            target=np.clip(flat[select],self._limits[0],self._limits[1])
            u=np.asarray(self._seeds[i](target))
            for _ in range(6):
                value=self._branches(u)[i]
                derivative=self._branch_derivatives(u)[i]
                u=np.clip(u-(value-target)/derivative,0.,self.y1)
            residual=np.max(abs(self._branches(u)[i]-target))
            if residual>1e-10:
                raise ArithmeticError('inverse local-core iteration failed')
            y[select]=u
        return (self.A_cm-self.depth_cm*y*y).reshape(x.shape)

    def metadata(self):
        return dict(**self.base.metadata(),path_lengths=self.lengths.tolist(),
                    right_increment_fraction=self.right_fraction,
                    shear='positive turning-width increments; common branch displacement',
                    inner_drop_fraction=self.inner_drop_fraction,
                    outer_drop_fraction=self.outer_drop_fraction,
                    allocation=('equal-source-energy IRC inverse slopes' if self._allocation is not None else 'global two-branch path lengths'),
                    shear_schema='matrix.kinetics.irc_width_shear.v1',
                    geometry_nodes=getattr(self,'geometry_nodes',None),
                    global_tail_extrapolation=False)
