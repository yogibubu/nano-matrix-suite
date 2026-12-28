"""Nine rectilinear octics at the principal Watson H08 order.

The native equations consume physical primitives, not oscillator tensors or
fitted constants. RtOcti remains the independent Gaussian control. The
lower rotational contacts are explicit rational arithmetic maps.
"""
from dataclasses import dataclass, replace
from itertools import combinations_with_replacement, permutations
from math import comb, prod

import numpy as np

from .quartic_beta import QuarticBetaPrimitives, quartic_beta_primitives_from_normal_field
from ._principal_octic import _molecular_operators, _contact
from .ram import CM1_TO_MHZ

_NAMES = ('LJ', 'LJJK', 'LJK', 'LKKJ', 'LK', 'l1', 'l2', 'l3', 'l4')


@dataclass(frozen=True)
class RectilinearOcticResult:
    """Signed energy coefficients, in the explicitly selected LOCK convention.

    Quartics are signed Hamiltonian multipliers, like native LOCK and
    Gaussian RtRHam, rather than positive conventional D constants.
    Leading octics are independent of vibrational occupation at this order.
    """
    rotation_cm: np.ndarray
    quartic_cm: np.ndarray
    sextic_cm: np.ndarray
    octic_cm: np.ndarray
    raw_angular_cm: dict[int, np.ndarray]
    reduction: str
    convention: str
    axis_order: tuple[int, int, int]
    names: tuple[str, ...] = _NAMES
    representation: str = 'Ir'

    @property
    def octic_MHz(self):
        return self.octic_cm * CM1_TO_MHZ

    def apply_to_lock(self, parameters):
        """Replace the octics of a matching existing native LOCK rotor."""
        from .native_rotor import NativeRotorParameters
        if not isinstance(parameters, NativeRotorParameters):
            raise TypeError('NativeRotorParameters required')
        if self.convention != 'native' or parameters.reduction.upper() != self.reduction:
            raise ValueError('matching native LOCK reduction/convention required')
        if (parameters.representation != self.representation
                or parameters.watson_convention != self.leading_parameters().watson_convention):
            raise ValueError('matching representation and Watson convention required')
        return replace(parameters, octic_MHz=tuple(self.octic_MHz))

    def leading_parameters(self):
        """Construct the matched principal-order native rotor, all three grades."""
        from .native_rotor import NativeRotorParameters
        convention = ('spectroscopic' if self.convention == 'gaussian' else
                      'native' if self.representation == 'Ir' else 'principal-native')
        inverse_order = np.argsort(self.axis_order)
        return NativeRotorParameters(
            *(self.rotation_cm[inverse_order] * CM1_TO_MHZ),
            quartic_MHz=tuple(self.quartic_cm * CM1_TO_MHZ),
            sextic_MHz=tuple(self.sextic_cm * CM1_TO_MHZ),
            octic_MHz=tuple(self.octic_MHz), reduction=self.reduction,
            representation=self.representation, watson_convention=convention,
        )


def rectilinear_octic_constants(primitives, *, reduction='A', convention='native', representation='Ir'):
    """Explicit principal nonlinear octics from complete supplied F3/F4.

    Input convention is QuarticBetaPrimitives: cm^-1, raw dimensionless-q
    derivatives, orthonormal rectilinear modes. m1,m2,kinetic_constant are
    required to compute all third inverse-inertia derivatives on demand.
    No supplied force component is removed. Repeated frequencies are allowed.

    'gaussian' uses the actual Fortran RtRHam S basis. 'native' uses the
    existing native sextic basis and the complete S octic basis. A is common.
    A symmetric source returns its complete Weyl angular operator, including
    nonaxial terms, plus an explicitly labeled axial projection.
    """
    if not isinstance(primitives, QuarticBetaPrimitives):
        raise TypeError('QuarticBetaPrimitives required')
    p=primitives;red=str(reduction).upper()
    if red not in ('A','S') or convention not in ('native','gaussian'):
        raise ValueError('select A/S reduction and native/gaussian convention')
    if p.m1 is None or p.m2 is None or p.kinetic_constant is None:
        raise ValueError('physical m1, m2 and kinetic_constant required')
    from .native_rotor import normalize_representation

    rep = normalize_representation(representation)
    order = {'Ir': (0, 1, 2), 'IIr': (1, 2, 0), 'IIIr': (2, 0, 1)}.get(rep)
    if order is None:
        raise ValueError('choose the right-handed Ir, IIr or IIIr representation')
    B = p.rotation_cm
    near=[(a,b) for a,b in ((0,1),(0,2),(1,2)) if abs(B[a]-B[b])<=1e-10*max(B)]
    if len(near)>1:
        raise ValueError('a spherical top requires its full symmetry-adapted rotational Hamiltonian')
    if near:
        unique=3-sum(near[0]);order=(unique,(unique+1)%3,(unique+2)%3)
    ids=list(order)
    w = p.frequencies_cm
    inverse_inertia = np.diag(2 * B / p.kinetic_constant)
    b3 = np.empty((len(w),) * 3 + (3, 3))
    for i, j, k in combinations_with_replacement(range(len(w)), 3):
        derivative = -inverse_inertia @ (
            p.m1[i] @ p.b2_cm[j, k] + p.m2[j, k] @ p.b1_cm[i]
            + p.m1[j] @ p.b2_cm[i, k] + p.m2[i, k] @ p.b1_cm[j]
            + p.m1[k] @ p.b2_cm[i, j] + p.m2[i, j] @ p.b1_cm[k]
        )
        for indices in set(permutations((i, j, k))):
            b3[indices] = derivative
    h = _molecular_operators(
        w, B[ids], p.coriolis[ids], p.b1_cm[..., ids, :][..., :, ids],
        p.b2_cm[..., ids, :][..., :, ids], b3[..., ids, :][..., :, ids],
        _unpack_force(p.cubic_cm, len(w), 3), _unpack_force(p.quartic_cm, len(w), 4),
    )
    raw = {g: np.array([polynomial.get(e, 0.) for e in _powers_through_eight()])
           for g, polynomial in zip((4, 6, 8), h[1:], strict=True)}
    if near:
        axial, _ = _axial_projection(8, raw[8])
        return SymmetricOcticResult(B[ids], raw, axial, order, red, convention)
    index = 1 if red == 'A' else 2 if convention == 'gaussian' else 3
    coefficients = tuple(np.asarray(c) for c in _contact(B[ids], index, *h))
    return RectilinearOcticResult(B[ids], *coefficients, raw, red, convention, order, representation=rep)


def rectilinear_octic_constants_from_normal_field(
    coordinates_angstrom, masses_amu, modes_mw, frequencies_cm, cubic_cm, quartic_cm,
    *, reduction="A", convention="native", representation="Ir",
):
    """Principal constants from geometry, isotope masses and a normal force field."""
    field = quartic_beta_primitives_from_normal_field(
        coordinates_angstrom, masses_amu, modes_mw, frequencies_cm, cubic_cm, quartic_cm,
    )
    return rectilinear_octic_constants(field, reduction=reduction, convention=convention,
                                      representation=representation)


def _unpack_force(packed, n, rank):
    dense = np.zeros((n,) * rank)
    indices = sorted(combinations_with_replacement(range(n), rank), key=lambda word: word[::-1])
    for word, value in zip(indices, packed, strict=True):
        if value:
            for index in set(permutations(word)):
                dense[index] = value
    return dense


def _axial_projection(degree, raw):
    axial = np.zeros(degree // 2 + 1)
    for (a, b, c), coefficient in zip(_powers_through_eight(), raw):
        if a + b + c == degree and not (a % 2 or b % 2 or c % 2):
            weight = prod(range(1, b, 2)) * prod(range(1, c, 2)) / prod(range(2, b+c+1, 2))
            axial[a//2] += weight * coefficient
    projected = np.zeros(9)
    for k, value in enumerate(axial):
        for j in range(k, len(axial)):
            projected[j] += value * comb(degree//2-k, j-k) * (-1)**(j-k)
    return projected, axial


def _powers_through_eight():
    return tuple((a,b,g-a-b) for g in range(9) for a in range(g+1) for b in range(g-a+1))


def _angular_terms(coefficients):
    return tuple((*e,float(v)) for e,v in zip(_powers_through_eight(),coefficients) if v != 0)


@dataclass(frozen=True)
class SymmetricOcticResult:
    """Full principal symmetric-top operator in its unique-axis frame.

    All real Weyl coefficients, including trigonal and other nonaxial terms,
    are retained. The axial projection is a report, rather than a replacement
    for the complete Hamiltonian. No asymmetric-top denominator is used.
    """
    rotation_cm: np.ndarray
    raw_angular_cm: dict[int, np.ndarray]
    axial_octic_cm: np.ndarray
    axis_order: tuple[int,int,int]
    reduction: str = 'S'
    convention: str = 'native'

    @property
    def octic_cm(self):
        """The explicitly labeled axial projection, alongside the full operator."""
        return self.axial_octic_cm

    @property
    def octic_MHz(self):
        return self.axial_octic_cm*CM1_TO_MHZ

    def apply_to_lock(self,parameters):
        """Scalar compatibility for a genuinely axial source; full tops use leading_parameters."""
        from .native_rotor import NativeRotorParameters
        if not isinstance(parameters,NativeRotorParameters):
            raise TypeError('NativeRotorParameters required')
        if self.convention!='native' or parameters.reduction.upper()!=self.reduction:
            raise ValueError('matching native LOCK reduction/convention required')
        if parameters.representation!='Ir' or self.axis_order!=(0,1,2):
            raise ValueError('matching native unique-axis frame required')
        # The old scalar helper remains valid only when there is no nonaxial term.
        for g,raw in self.raw_angular_cm.items():
            _, radial = _axial_projection(g, raw)
            residual = max(abs(value - (radial[a//2] * comb((g-a)//2, b//2)
                           if not (a % 2 or b % 2 or c % 2) else 0.))
                           for (a, b, c), value in zip(_powers_through_eight(), raw) if a+b+c == g)
            if residual > max(1e-27, 1e-7 * np.max(abs(raw))):
                raise ValueError('use leading_parameters for the complete nonaxial symmetric operator')
        return replace(parameters,octic_MHz=tuple(self.octic_MHz))

    def leading_parameters(self):
        """Feed the complete matching leading operator to native LOCK."""
        from .native_rotor import NativeRotorParameters
        full=sum(self.raw_angular_cm.values())*CM1_TO_MHZ
        return NativeRotorParameters(*(self.rotation_cm*CM1_TO_MHZ),
            angular_terms_MHz=_angular_terms(full), reduction='S')

    def hamiltonian(self,J):
        from .native_rotor import rotational_hamiltonian
        return rotational_hamiltonian(self.leading_parameters(),J)

    def attach_to_coupled(self, base, blocks):
        """Extend the existing principal coupled B0/H24 operator by H06/H08.

        Input data use principal_coupled_quartic_blocks' cm^-1 convention.
        Existing vibrational shifts/interactions are retained, and molecular
        axes are permuted into the same unique-axis frame as the high terms.
        """
        high=self.raw_angular_cm[6]+self.raw_angular_cm[8]
        lookup={e:i for i,e in enumerate(_powers_through_eight())}
        full=high.astype(complex,copy=True)
        for e,v in zip(base['angular_powers'],base['coefficients_cm']):
            full[lookup[tuple(e[k] for k in self.axis_order)]]+=v
        newbase=dict(base,angular_powers=_powers_through_eight(),coefficients_cm=full)
        newblocks=tuple(dict(block,angular_powers=tuple(
            tuple(e[k] for k in self.axis_order) for e in block['angular_powers'])) for block in blocks)
        return newbase,newblocks


@dataclass(frozen=True)
class LinearOcticResult:
    """Aliev linear D,H,L; physical rotational variable X=J(J+1)-ell^2."""
    B_cm: float
    D_cm: float
    H_cm: float
    L_cm: float

    @property
    def L_MHz(self):
        return self.L_cm*CM1_TO_MHZ

    def hamiltonian(self,J,ell=0):
        if (isinstance(J,(bool,np.bool_)) or isinstance(ell,(bool,np.bool_))
                or int(J)!=J or int(ell)!=ell or J<abs(ell)):
            raise ValueError('integer J >= abs(ell) required')
        x=J*(J+1)-ell*ell
        return np.array([[(self.B_cm*x-self.D_cm*x*x+self.H_cm*x**3+self.L_cm*x**4)*CM1_TO_MHZ]])

    def coupled_correction(self,J,ells):
        """Leading sextic/octic addition for an existing coupled linear block."""
        ells=np.asarray(ells)
        if (isinstance(J,(bool,np.bool_)) or int(J)!=J or J<0 or ells.ndim!=1
                or not np.all(np.isfinite(ells)) or np.any(ells!=np.floor(ells))):
            raise ValueError('integer J and finite integer ell components required')
        physical=ells[np.abs(ells)<=J];x=J*(J+1)-physical**2
        return np.diag((self.H_cm*x**3+self.L_cm*x**4)*CM1_TO_MHZ)


def linear_octic_constants(frequencies_cm,B_cm,inertia_response,cubic_cm,quartic_cm):
    """Direct Aliev (1986), Eqs.(5),(12), in the dimensionless normal-mode convention.

    C_i=inertia_response_i=-B_,i/omega_i. Perpendicular components have C=0.
    Frequencies and raw dimensionless-q force derivatives use cm^-1; complete
    symmetric tensors or the existing colex-packed format are accepted.
    """
    from .quartic_beta import _array, _force

    w = np.asarray(frequencies_cm, dtype=float)
    n = len(w) if w.ndim == 1 else 0
    if not 1 <= n <= 384 or not np.isfinite(w).all() or np.any(w <= 0) or not np.isfinite(B_cm) or B_cm <= 0:
        raise ValueError('positive finite linear frequencies and B required')
    c = _array(inertia_response, (n,), 'linear inertia response')
    f3 = _unpack_force(_force(cubic_cm, n, 3), n, 3)
    f4 = _unpack_force(_force(quartic_cm, n, 4), n, 4)
    d = 0.5 * (w @ (c**2))
    s = np.sum(c**2 / w)
    force_response = 0.5 * np.einsum('ijk,j,k->i', f3, c, c, optimize=True)
    response = 4 * w * c * (d / B_cm - B_cm**2 / w**2) + force_response
    cubic = (c @ force_response) / 3
    quartic = np.einsum('ijkl,i,j,k,l->', f4, c, c, c, c, optimize=True) / 24
    h = 4 * d**2 / B_cm - 2 * B_cm**2 * s + cubic
    octic = -8 * d**3 / B_cm**2 + quartic + 8 * B_cm * d * s - np.sum(response**2 / w) / 2
    return LinearOcticResult(float(B_cm), float(d), float(h), float(octic))


@dataclass(frozen=True)
class OcticForceSensitivity:
    """Derivatives with respect to unique permutation-symmetric raw forces.

    Indices are zero based. Jacobians are (cm^-1)/(cm^-1), with one
    independent force value varied across its entire permutation orbit.
    The symmetric-top result refers to its explicitly axial projection.
    A covariance or error model is required to turn these into uncertainties.
    """
    cubic_indices: tuple[tuple[int, ...], ...]
    quartic_indices: tuple[tuple[int, ...], ...]
    cubic_jacobian: np.ndarray
    quartic_jacobian: np.ndarray
    quartic_contributions_cm: np.ndarray
    kinematic_cm: np.ndarray
    cubic_linear_cm: np.ndarray
    cubic_quadratic_cm: np.ndarray
    quartic_cm: np.ndarray
    total_cm: np.ndarray


def octic_force_sensitivity(primitives, *, reduction='A', convention='native'):
    """Extract exact force-polynomial coefficients of the principal octics.

    Reuses RtO8Pr: at this order each octic is affine in F4 and quadratic
    in F3. Polarization therefore extracts its coefficients and derivatives
    exactly, up to floating-point rounding; no step-size extrapolation or
    electronic calculation is involved. Molecular geometry, frequencies and
    inertia/Coriolis quantities are held fixed. No force component is dropped.
    """
    from itertools import combinations_with_replacement
    if not isinstance(primitives, QuarticBetaPrimitives):
        raise TypeError('QuarticBetaPrimitives required')
    p = primitives
    n = len(p.frequencies_cm)
    words = lambda rank: tuple(sorted(
        combinations_with_replacement(range(n), rank), key=lambda q: q[::-1]))
    cwords, qwords = words(3), words(4)
    z3, z4 = np.zeros_like(p.cubic_cm), np.zeros_like(p.quartic_cm)
    def evaluate(c, q):
        return rectilinear_octic_constants(
            replace(p, cubic_cm=c, quartic_cm=q),
            reduction=reduction, convention=convention).octic_cm.copy()
    base = evaluate(z3, z4)
    plus, minus = evaluate(p.cubic_cm, z4), evaluate(-p.cubic_cm, z4)
    total = evaluate(p.cubic_cm, p.quartic_cm)
    jc = np.empty((len(cwords), 9))
    jq = np.empty((len(qwords), 9))
    for i in range(len(cwords)):
        cplus, cminus = p.cubic_cm.copy(), p.cubic_cm.copy()
        cplus[i] += 1.
        cminus[i] -= 1.
        jc[i] = (evaluate(cplus, z4) - evaluate(cminus, z4)) / 2
    for i in range(len(qwords)):
        unit = z4.copy()
        unit[i] = 1.
        jq[i] = evaluate(z3, unit) - base
    return OcticForceSensitivity(
        cwords, qwords, jc, jq, jq*p.quartic_cm[:, None], base,
        (plus-minus)/2, (plus+minus)/2-base, total-plus, total)


from itertools import product
from math import factorial

def rectilinear_octic_constants_from_tensors(frequencies_cm, potential, metric, *,
                                              reduction="A", representation="Ir"):
    """Read the same ordinary Taylor monomials as the LOCK contraction path.

    The potential maps powers to coefficients in cm^-1. The metric maps powers
    to full contravariant kinetic matrices in cm^-1, ordered (modes, a, b, c).
    Missing monomial keys are zero. The field must be in rectilinear normal
    coordinates and supply the quadratic and cubic rotational metric terms.
    """
    w = np.asarray(frequencies_cm, dtype=float)
    n = w.size
    if not n or w.shape != (n,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("positive harmonic wavenumbers in a vector are required")
    identity = np.eye(n,dtype=int)
    reference = np.asarray(metric[(0,)*n],dtype=float)
    if reference.shape != (n+3,n+3):
        raise ValueError("kinetic metric must contain the vibrational and rotational blocks")
    B = np.diag(reference)[n:]/2
    if np.any(B <= 0) or not np.allclose(reference,np.diag(np.r_[w,2*B]),rtol=0,atol=1e-8):
        raise ValueError("equilibrium metric must be in a common principal frame and harmonic modes")

    def derivatives(rank, coefficients, block):
        values = np.empty((n,)*rank + (() if block is None else (3,3)))
        for indices in product(range(n),repeat=rank):
            powers = tuple(np.sum(identity[list(indices)],axis=0))
            value = coefficients.get(powers)
            values[indices] = 0 if value is None else (
                (value if block is None else np.asarray(value)[n:,n:]/2)
                * np.prod([factorial(k) for k in powers])
            )
        return values

    linear_metric = np.asarray([metric.get(tuple(e),np.zeros_like(reference)) for e in identity])
    mixed = linear_metric[:,:n,n:] / (2*B)
    zeta = mixed.transpose(2,1,0) * np.sqrt(w[None,None,:]/w[None,:,None])
    return rectilinear_octic_constants(
        w,B,zeta,linear_metric[:,n:,n:]/2,derivatives(2,metric,"rotation"),
        derivatives(3,metric,"rotation"),derivatives(3,potential,None),
        derivatives(4,potential,None),reduction=reduction,representation=representation,
    )
