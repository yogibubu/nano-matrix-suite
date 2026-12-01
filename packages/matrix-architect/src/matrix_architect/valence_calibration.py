"""Native amplitudes and algebraic two-state calibration from adiabatic jets."""
import numpy as np
from .asymptotic_pic_hessian import NativeCorrectionHessianDesign
from .native_pic_field import NativePicPoint
from .reactive_valence import ValenceExchangeCoupling
from matrix_chem import BOHR_TO_ANGSTROM


def invert_two_state_coupling_jet(values, first, second):
    """Positive H from H**2=(V_R-E)(V_P-E), including exact first/second jets.

    Arrays contain (V_R,V_P,E); all use the same energy and coordinate units.
    Both diagonal gaps must be positive. The inversion fixes a diabatic gauge,
    not unique physical diabatic surfaces. No absolute-value repair is used.
    """
    e,g,h=map(lambda x:np.asarray(x,float),(values,first,second))
    if (e.shape!=(3,) or g.ndim!=2 or g.shape[0]!=3 or h.shape!=(3,g.shape[1],g.shape[1])
            or not all(np.all(np.isfinite(x)) for x in (e,g,h))):
        raise ValueError('consistent finite reactant/product/adiabatic jets required')
    a,b=e[:2]-e[2]
    if min(a,b)<=0:raise ValueError('both diabatic energies must exceed the adiabatic reference')
    ga,gb=g[:2]-g[2];ha,hb=h[:2]-h[2]
    value=np.sqrt(a*b);gp=b*ga+a*gb
    hp=b*ha+a*hb+np.outer(ga,gb)+np.outer(gb,ga)
    gradient=gp/(2*value);hessian=hp/(2*value)-np.outer(gp,gp)/(4*value**3)
    return value,gradient,(hessian+hessian.T)/2


class NativeValenceAmplitude:
    """Resident native polynomial multiplied by the formation-aware bond gate.

    Local Gaussian support switches remain on common valence bonds. They are
    replaced on changing bonds and virtual reference distances by the global
    exchange gate, which activates formation and suppresses separated channels.
    Radial variables retain the original inverse-power ZAFF functions.
    """
    def __init__(self,parent,factors,states,reference_distances,inverse_widths,coefficients=None,*,exchange_gate=None):
        self.parent=parent;self.factors=tuple(tuple(f) for f in factors);self.states=tuple(states)
        if len(self.states)!=2:raise ValueError('two valence states required by this amplitude')
        self.gate=ValenceExchangeCoupling(states,[[0.,1.],[1.,0.]],reference_distances,inverse_widths) if exchange_gate is None else exchange_gate
        if not callable(self.gate) or tuple(getattr(self.gate,'states',()))!=self.states:
            raise ValueError('exchange gate must use the same valence states and atom order')
        self.kernel=NativeCorrectionHessianDesign(parent.primitives,parent.field,
            [tuple((f.primitive_index,f.form,f.power,f.harmonic,f.window_start,f.window_end) for f in term) for term in self.factors])
        common=set(self.states[0].bonds)&set(self.states[1].bonds)
        self.replaced_supports=tuple(i for i,p in enumerate(parent.primitives)
            if p.kind=='bond' and tuple(sorted(p.atoms)) not in common)
        for i in self.replaced_supports:
            if self.kernel.radial_parameters[i].form!='inverse_power_stretch':
                raise ValueError('formation-aware native amplitudes require inverse-power radial variables')
            self.kernel.alpha[i]=0.
        self.coefficients=np.zeros(len(self.factors)) if coefficients is None else np.asarray(coefficients,float).copy()
        if self.coefficients.shape!=(len(self.factors),) or not np.all(np.isfinite(self.coefficients)):
            raise ValueError('one finite coefficient per amplitude term required')
        self.atoms=parent.atoms

    def design(self,xyz):
        e,g,h=self.kernel.value(np.asarray(xyz,float));g=g*BOHR_TO_ANGSTROM;h=h*BOHR_TO_ANGSTROM**2
        gate=self.gate(xyz);v=gate.matrix[0,1];a=gate.gradient[0,1];b=gate.hessian[0,1]
        return v*e,v*g+a[:,None]*e[None,:],v*h+b[:,:,None]*e[None,None,:]+np.einsum('i,jt->ijt',a,g)+np.einsum('it,j->ijt',g,a)

    def __call__(self,xyz):
        e,g,h=self.kernel.weighted_value(np.asarray(xyz,float),self.coefficients)
        g=g*BOHR_TO_ANGSTROM;h=h*BOHR_TO_ANGSTROM**2
        gate=self.gate(xyz);v=gate.matrix[0,1];a=gate.gradient[0,1];b=gate.hessian[0,1]
        return NativePicPoint(float(v*e),v*g+e*a,v*h+e*b+np.outer(g,a)+np.outer(a,g))

    def coupling_jet(self,xyz):
        from types import SimpleNamespace
        p=self(xyz);d=np.size(xyz)
        matrix=np.zeros((2,2));gradient=np.zeros((2,2,d));hessian=np.zeros((2,2,d,d))
        matrix[0,1]=matrix[1,0]=p.energy_hartree
        gradient[0,1]=gradient[1,0]=p.gradient_hartree_per_bohr
        hessian[0,1]=hessian[1,0]=p.hessian_hartree_per_bohr2
        return SimpleNamespace(matrix=matrix,gradient=gradient,hessian=hessian)


class OverlapShiftedValenceField:
    """An explicit common diabatic-gauge shift which vanishes on separation."""
    def __init__(self,parent,gate,shift_hartree):
        if not np.isfinite(shift_hartree) or shift_hartree<0:raise ValueError('finite nonnegative diabatic overlap shift required')
        self.parent=parent;self.gate=gate;self.shift=float(shift_hartree);self.atoms=parent.atoms
    def __call__(self,xyz):
        p=self.parent(xyz);q=self.gate(xyz)
        return NativePicPoint(p.energy_hartree+self.shift*q.matrix[0,1],
            p.gradient_hartree_per_bohr+self.shift*q.gradient[0,1],
            p.hessian_hartree_per_bohr2+self.shift*q.hessian[0,1])


def native_exchange_local_design(first,second,factors,cubic_keys,quartic_keys,gate_value,gate_first):
    """Exact TS jets of native products starting at degree three.

    The formation gate contributes its first derivative to the quartic jet
    of cubic products. Products starting at degree five have zero four-jet;
    finite-difference remnants are not treated as observable response.
    """
    from .native_modal_derivatives import native_modal_derivative_design
    factors=tuple(factors);keys3=tuple(cubic_keys);keys4=tuple(quartic_keys)
    if any(sum(f.power for f in term)<3 for term in factors):
        raise ValueError('local exchange design requires degree-three or higher products')
    g=np.asarray(gate_first,float);u=np.asarray(first,float)
    if g.shape!=(u.shape[1],) or not np.all(np.isfinite(g)) or not np.isfinite(gate_value):
        raise ValueError('finite coordinate-aligned gate jet required')
    c=native_modal_derivative_design(first,second,factors,keys3)
    q=native_modal_derivative_design(first,second,factors,keys4)
    lookup={tuple(sorted(k)):i for i,k in enumerate(keys3)}
    q*=gate_value
    for row,key in enumerate(keys4):
        for position,axis in enumerate(key):
            rest=tuple(sorted(key[:position]+key[position+1:]))
            q[row]+=g[axis]*c[lookup[rest]]
    return gate_value*c,q
