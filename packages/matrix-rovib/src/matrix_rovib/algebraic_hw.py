"""Closed second-order HW amplitudes in harmonic angular-polynomial convention.

The molecular owner normal_rovib supplies bare force/metric/dipole monomials.
This evaluator substitutes the two contact generators analytically; it never
builds vibrational state matrices, diagonalizes a vibrational Hamiltonian, or
uses a dressed H31 as a bare vertex. Ordered left/right angular words remain
separate until contraction with the direction cosines.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np


def angular_word_id(left, right):
    g=len(left)+len(right)
    if g>4 or any(a not in (0,1,2) for a in left+right):
        raise ValueError("Cartesian words through total degree four required")
    lc=rc=0
    for a in left: lc=3*lc+a
    for a in right: rc=3*rc+a
    return sum((h+1)*3**h for h in range(g))+len(left)*3**g+lc*3**len(right)+rc


@dataclass(frozen=True)
class AlgebraicHWDipoleOrders:
    coefficients_debye: np.ndarray  # (order, molecular component, 547 words)
    lower: tuple
    upper: tuple
    resonance_tolerance_cm: float
    coordinate_kind: str
    denominator_convention: str = "harmonic_angular_polynomial"

    def __post_init__(self):
        c=np.array(self.coefficients_debye,dtype=complex,copy=True)
        if c.shape!=(3,3,547) or not np.isfinite(c).all():
            raise ValueError("finite order/component/word coefficients required")
        c.setflags(write=False)
        object.__setattr__(self,"coefficients_debye",c)

    def contract(self, lower_angular, upper_angular, direction_cosines):
        """Return the three coherent amplitude orders; square only their sum."""
        l,u=(np.asarray(a,complex) for a in (lower_angular,upper_angular))
        if any(a.ndim!=3 or a.shape[0]!=3 or a.shape[1]!=a.shape[2]
               or not np.isfinite(a).all() for a in (l,u)):
            raise ValueError("three finite square angular matrices at each endpoint required")
        phi=np.asarray(direction_cosines,complex)
        if phi.shape!=(3,l.shape[1],u.shape[1]) or not np.isfinite(phi).all():
            raise ValueError("finite common-frame direction cosines required")
        out=np.zeros((3,l.shape[1],u.shape[1]),complex)
        for g in range(5):
            for nl in range(g+1):
                for left in product(range(3),repeat=nl):
                    ll=np.eye(l.shape[1],dtype=complex)
                    for a in left: ll=ll@l[a]
                    for right in product(range(3),repeat=g-nl):
                        rr=np.eye(u.shape[1],dtype=complex)
                        for a in right: rr=rr@u[a]
                        k=angular_word_id(left,right)
                        for a in range(3):
                            out+=self.coefficients_debye[:,a,k,None,None]*(ll@phi[a]@rr)
        return out


def _matrix_element(keys,lower,upper):
    # Exact finite harmonic factorial product, evaluated without a state basis.
    value=1.
    for i,ni in enumerate(upper):
        v=ni
        for r,s in reversed(keys):
            if v<s[i]: return 0.
            for k in range(s[i]): value*=np.sqrt(v-k)
            v-=s[i]
            for k in range(r[i]): value*=np.sqrt(v+k+1)
            v+=r[i]
        if v!=lower[i]: return 0.
    return value


def algebraic_hw_dipole_orders(operators, lower, upper, *,
        resonance_tolerance_cm=.01, method="algebraic"):
    """Complete two-generator-substituted HW expression, including normalization.

    The algebraic path uses paired endpoint weights.
    The control evaluates the expanded endpoint expression.

    Accepts only the existing bare molecular Taylor owner. Resonant monomials
    are retained before any division. This returns perturbative coefficients,
    not a certificate of converged molecular line intensities. It uses harmonic
    denominators, not the distinct exact-equilibrium-rotor convention.
    """
    from .normal_rovib import NormalRovibOperators
    if not isinstance(operators,NormalRovibOperators):
        raise TypeError("bare NormalRovibOperators required")
    n=len(operators.frequencies_cm)
    def occupation(x):
        a=np.asarray(x)
        if a.shape!=(n,) or not np.isfinite(a).all() or np.any(a<0) or np.any(a!=np.floor(a)):
            raise ValueError("nonnegative integer endpoint occupations required")
        return tuple(int(i) for i in a)
    lo,up=occupation(lower),occupation(upper)
    tol=float(resonance_tolerance_cm)
    if not np.isfinite(tol) or tol<=0: raise ValueError("positive finite resonance tolerance required")
    if method not in ("algebraic", "algebraic_control"):
        raise ValueError("select algebraic or algebraic_control")
    bank = _molecular_bank(operators)
    return _evaluate_molecular_bank(
        bank, operators.frequencies_cm, lo, up, tol, operators.coordinate_kind, method
    )


def _molecular_bank(operators):
    """Bare angular and vibrational words shared by the Hamiltonian and dipole."""
    v1=(operators.h30,*operators.c21,*operators.rotational_orders[1])
    v2=(operators.h40,*operators.c31_bare,*operators.rotational_orders[2])
    bank={}
    for ix,polys in enumerate((v1,v2)):
        for a,p in enumerate(polys):
            for key,c in p.terms.items():
                row=bank.setdefault(key,[np.zeros(13,complex),np.zeros(13,complex),np.zeros((3,3),float)])
                row[ix][a]+=c
    for order,polys in enumerate(operators.dipole_orders):
        for a,p in enumerate(polys):
            for key,c in p.terms.items():
                if abs(c.imag)>1e-12: raise ValueError("real Cartesian electric dipole required")
                row=bank.setdefault(key,[np.zeros(13,complex),np.zeros(13,complex),np.zeros((3,3),float)])
                row[2][order,a]+=c.real
    return bank


def _evaluate_molecular_bank(bank, frequencies, lower, upper, tolerance, coordinate_kind, method="algebraic", retained_shifts=()):
    """Evaluate the closed amplitudes from a bare normal-ordered molecular bank."""
    words = ((), (0,), (1,), (2,), *product(range(3), repeat=2))
    expanded = method == "algebraic_control"
    target_shift = tuple(l-u for l,u in zip(lower, upper))
    result = np.zeros((3, 3, 547), complex)
    h1 = {}
    h2 = {}
    dipoles = [{}, {}, {}]
    for key, (first, second, dipole) in bank.items():
        shift = tuple(r-s for r,s in zip(*key))
        frequencies_change = sum(k*w for k,w in zip(shift, frequencies))
        for table,values in ((h1,first),(h2,second)):
            if np.any(values):
                angular = tuple((words[a], c) for a,c in enumerate(values) if c)
                table.setdefault(shift, []).append((key, frequencies_change, angular))
        for order, value in enumerate(dipole):
            if np.any(value):
                dipoles[order].setdefault(shift, []).append((key,value))
    retained = set(retained_shifts)

    def inverse(gap, shift):
        return 1/gap if abs(gap)>tolerance and shift not in retained else 0.
    for order, group in enumerate(dipoles):
        for d,c in group.get(target_shift,()):
            result[order,:,0] += _matrix_element((d,),lower,upper)*c
    for order, hamiltonian, group in ((1,h1,dipoles[0]),(2,h1,dipoles[1]),(2,h2,dipoles[0])):
        for d_shift, entries in group.items():
            missing = tuple(t-d for t,d in zip(target_shift,d_shift))
            for k,x,aa in hamiltonian.get(missing,()):
                f = inverse(x, missing)
                if not f:
                    continue
                for d,c in entries:
                    left = _matrix_element((k,d),lower,upper)*f
                    right = -_matrix_element((d,k),lower,upper)*f
                    for a,v in aa:
                        result[order,:,angular_word_id(a,())] += c*v*left
                        result[order,:,angular_word_id((),a)] += c*v*right
    # All three placements have the same net occupation change.
    for d_shift, entries in dipoles[0].items():
        two_shifts = tuple(t-d for t,d in zip(target_shift,d_shift))
        for k_shift, first_entries in h1.items():
            h_shift = tuple(t-k for t,k in zip(two_shifts,k_shift))
            for h,y,bb in h1.get(h_shift,()):
                fy = inverse(y, h_shift)
                for k,x,aa in first_entries:
                    fx = inverse(x, k_shift)
                    total = inverse(x+y, two_shifts)
                    norm = fx*fy
                    if expanded:
                        contact = total*((1-bool(fx)/2)*fy-(1-bool(fy)/2)*fx)
                        left_weight = norm/2-contact
                        right_weight = norm/2+contact
                    else:
                        pair = (fx if fx else -fy)*total if total else norm/2
                        left_weight = right_weight = pair
                    for d,c in entries:
                        l = _matrix_element((k,h,d),lower,upper)*left_weight if left_weight else 0.
                        right_keys = (d,k,h) if expanded else (d,h,k)
                        r = _matrix_element(right_keys,lower,upper)*right_weight if right_weight else 0.
                        middle = -_matrix_element((k,d,h),lower,upper)*norm if norm else 0.
                        if not (l or r or middle):
                            continue
                        for a,v in aa:
                            for b,t in bb:
                                z = c*v*t
                                result[2,:,angular_word_id(a+b,())] += z*l
                                result[2,:,angular_word_id((),a+b if expanded else b+a)] += z*r
                                result[2,:,angular_word_id(a,b)] += z*middle
    return AlgebraicHWDipoleOrders(result, lower, upper, tolerance, coordinate_kind)
