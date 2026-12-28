"""Principal Watson quartic beta sums from molecular primitive derivatives.

D(v) = D(0) - sum_i beta_i v_i. All input energies/derivatives are cm^-1,
q=(a+a†)/sqrt(2), with raw symmetric force derivatives (no factorials).
The ordinary path evaluates the literal molecular sums shared with rotlib.
The explicit reference path uses the independent fixed-degree canonical
contact; the pre-existing arbitrary-state response API remains unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations_with_replacement
from math import comb, pi
import ctypes as C

import numpy as np

from ._lock_beta_backend import lock_beta_library
from .ram import CM1_TO_MHZ

_F = np.asfortranarray
_I = lambda x: C.byref(C.c_int64(int(x)))
_R = lambda x: C.byref(C.c_double(float(x)))
_P = lambda x: x.ctypes.data_as(C.c_void_p)
_NAMES = {"A": ("DeltaJ", "DeltaJK", "DeltaK", "deltaJ", "deltaK"),
          "S": ("DJ", "DJK", "DK", "d1", "d2")}


def _array(value, shape, name):
    out = np.array(value, dtype=np.float64, order="F", copy=True)
    if out.shape != shape or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return out


def _force(value, n, rank):
    out = np.asarray(value, dtype=float)
    if out.shape == (comb(n+rank-1, rank),):
        if not np.all(np.isfinite(out)):
            raise ValueError("finite packed force derivatives required")
        return _F(out)
    out = _array(out, (n,)*rank, f"rank-{rank} force field")
    if any(not np.allclose(out, out.swapaxes(0, j), rtol=1e-11, atol=1e-11)
           for j in range(1, rank)):
        raise ValueError("raw force derivatives must be permutation symmetric")
    words = sorted(combinations_with_replacement(range(n), rank), key=lambda q: q[::-1])
    return _F(np.array([out[word] for word in words]))


@dataclass(frozen=True)
class QuarticBetaPrimitives:
    """Physical rotational inverse-inertia derivatives in principal a,b,c axes.

    b3_iik[i,k] is the raw third derivative with indices i,i,k. m1,m2
    are physical effective-inertia derivatives, needed only by the explicit
    canonical control/coupled construction. These are geometry derivatives,
    not effective-Hamiltonian inputs. Complete supplied forces are preserved.
    """
    frequencies_cm: np.ndarray
    rotation_cm: np.ndarray
    cubic_cm: np.ndarray
    quartic_cm: np.ndarray
    coriolis: np.ndarray
    b1_cm: np.ndarray
    b2_cm: np.ndarray
    b3_iik_cm: np.ndarray | None
    m1: np.ndarray | None = None
    m2: np.ndarray | None = None
    kinetic_constant: float | None = None

    def __post_init__(self):
        w = np.array(self.frequencies_cm, float, copy=True)
        n = len(w) if w.ndim == 1 else 0
        if not 1 <= n <= 384 or np.any(~np.isfinite(w)) or np.any(w <= 0):
            raise ValueError("one to 384 positive finite frequencies required")
        specs = {"frequencies_cm": (w, (n,)), "rotation_cm": (self.rotation_cm, (3,)),
                 "coriolis": (self.coriolis, (3,n,n)), "b1_cm": (self.b1_cm, (n,3,3)),
                 "b2_cm": (self.b2_cm, (n,n,3,3)),
                 "b3_iik_cm": (self.b3_iik_cm, (n,n,3,3))}
        if np.any(np.asarray(self.rotation_cm) <= 0):
            raise ValueError("three positive nonlinear rotational constants required")
        if self.m1 is not None:
            specs["m1"] = (self.m1, (n,3,3))
        if self.m2 is not None:
            specs["m2"] = (self.m2, (n,n,3,3))
        for name, (value, shape) in specs.items():
            if name == "b3_iik_cm" and value is None:
                continue
            array = _array(value, shape, name)
            if name in ("b1_cm", "b2_cm", "b3_iik_cm", "m1", "m2"):
                if not np.allclose(array, array.swapaxes(-1,-2), rtol=1e-10, atol=1e-12):
                    raise ValueError(f"{name} must have symmetric rotational axes")
            if name in ("b2_cm", "m2") and not np.allclose(
                    array, array.swapaxes(0,1), rtol=1e-10, atol=1e-12):
                raise ValueError(f"{name} must have symmetric mode derivatives")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if not np.allclose(self.coriolis, -self.coriolis.swapaxes(1,2), atol=1e-11):
            raise ValueError("antisymmetric Coriolis pairs required")
        for name, rank in (("cubic_cm",3), ("quartic_cm",4)):
            array = _force(getattr(self,name), n, rank).copy(order="F")
            array.setflags(write=False)
            object.__setattr__(self,name,array)
        if self.kinetic_constant is not None and (
                not np.isfinite(self.kinetic_constant) or self.kinetic_constant <= 0):
            raise ValueError("positive finite kinetic constant required")


def quartic_beta_primitives_from_normal_field(coordinates_angstrom, masses_amu,
                                            modes_mw, frequencies_cm, cubic_cm, quartic_cm):
    """Produce derivatives from an acquired nonlinear rectilinear normal field.

    Mode vectors have shape (mode,atom,Cartesian) and are mass weighted and
    orthonormal. Cubic/quartic inputs are dimensionless-q raw derivatives in
    cm^-1, already in exactly these modes/phases. No new electronic work,
    force-field rescaling, coordinate-jet differentiation or tensor completion
    is performed.
    """
    from matrix_rovib.isotopic_cubic import rovibrational_kinematics_from_modes
    from matrix_chem import BOHR_TO_ANGSTROM
    from matrix_chem.physical_constants import Phy, get_physical_constants
    mass = np.asarray(masses_amu, float)
    w = np.asarray(frequencies_cm, float)
    if (mass.ndim != 1 or w.ndim != 1 or len(w) != 3*len(mass)-6
            or not np.all(np.isfinite(w)) or np.any(w <= 0)):
        raise ValueError("complete positive nonlinear vibrational mode set required")
    kin = rovibrational_kinematics_from_modes(coordinates_angstrom,mass,modes_mw)
    n, na = len(w), len(mass)
    if n < 1 or kin.modes_principal_mw.shape[0] != n:
        raise ValueError("one normal mode for each harmonic frequency required")
    crd = _F(kin.coordinates_principal_A.T)
    evec = _F(kin.modes_principal_mw.transpose(2,1,0)/np.sqrt(mass)[None,:,None])
    arrays = [_F(np.zeros(s)) for s in [(3,), (3,n,n), (n,3,3), (n,n,3,3),
              (n,3,3), (n,n,3,3), (n,n,3,3), (3,na,3), (3,na,3,n)]]
    axes, mass, w = _F(np.array([1,2,3],np.int64)), _F(mass), _F(w)
    constants = get_physical_constants()
    # hbar**2/(h*c), with the mass in u and the coordinates in Å.
    k = constants[Phy.PLANCK] / (
        4 * pi**2 * constants[Phy.TO_KG] * constants[Phy.M_PER_B]**2 * constants[Phy.C_LIGHT]
    ) * BOHR_TO_ANGSTROM**2
    err = C.c_int64(-1)
    lock_beta_library().lock_beta_normal_field(_I(na),_I(n),_P(axes),_P(mass),_P(crd),_P(evec),
                                 _P(w),_R(k),_R(1),*[_P(a) for a in arrays],C.byref(err))
    if err.value:
        raise ValueError(f"normal field is not a qualified nonlinear Eckart field (code {err.value})")
    b,z,m1,m2,b1,b2,b3,_,_ = arrays
    return QuarticBetaPrimitives(w,b,cubic_cm,quartic_cm,z,b1,b2,b3,m1,m2,k)


@dataclass(frozen=True)
class QuarticBetaResult:
    beta_cm: np.ndarray  # mode x constant; occupations count each supplied mode
    targets: tuple[int,...]
    names: tuple[str,...]
    reduction: str
    method: str
    parts_cm: dict[str,np.ndarray]
    representation: str = "Ir"

    @property
    def beta_MHz(self):
        return self.beta_cm*CM1_TO_MHZ

    @property
    def beta_kHz(self):
        return self.beta_MHz*1000

    def state_quartics_MHz(self, ground_quartics_MHz, occupations):
        """D(v)=D(0)-sum beta_i v_i; ground values must already be B0-based."""
        base = _array(ground_quartics_MHz, (len(self.names),), "ground quartics")
        v = _array(occupations, (len(self.targets),), "occupations")
        if np.any(v < 0) or np.any(v != np.floor(v)):
            raise ValueError("nonnegative integer occupations required")
        return base-v@self.beta_MHz

    def apply_to_lock(self, ground_parameters, occupations):
        """Return existing LOCK NativeRotorParameters with the quartics for v.

        Isolated asymmetric states in the selected representation; rotational constants/alpha shifts,
        sextics, octics and available spin properties remain the caller's inputs.
        Coupled/degenerate states must retain the full operator block instead.
        """
        from .native_rotor import NativeRotorParameters
        if not isinstance(ground_parameters, NativeRotorParameters):
            raise TypeError("LOCK NativeRotorParameters required")
        if (ground_parameters.reduction.upper() != self.reduction
                or ground_parameters.representation != self.representation or len(self.names) != 5):
            raise ValueError("matching Watson reduction and representation required")
        return replace(ground_parameters,quartic_MHz=tuple(self.state_quartics_MHz(
            ground_parameters.quartic_MHz,occupations)))


def _normal_form(p, maximum_workspace_bytes):
    if p.m1 is None or p.m2 is None or p.kinetic_constant is None:
        raise ValueError("m1, m2 and kinetic_constant required for canonical control/coupled blocks")
    n = len(p.frequencies_cm)
    nl = sum(comb(2*n+m-1,m)*comb(min(4,6-m)+3,3) for m in range(5))
    if nl*128 > maximum_workspace_bytes:
        raise MemoryError("principal contact workspace exceeds the explicit budget")
    le = _F(np.zeros(nl,np.int64)); vm = _F(np.zeros((4,nl),np.int64))
    am = _F(np.zeros((3,nl),np.int64)); off = _F(np.zeros(5,np.int64)); na = off.copy()
    bank = [_F(np.zeros(nl,complex)) for _ in range(4)]; err = C.c_int64(-1)
    lock_beta_library().lock_beta_contact(_I(n),*[_P(a) for a in (p.frequencies_cm,
        p.rotation_cm,p.cubic_cm,p.quartic_cm,p.coriolis,p.m1,p.m2,p.b1_cm,p.b2_cm)],
        _R(p.kinetic_constant),_R(1e-9),_I(nl),_P(le),_P(vm),_P(am),_P(off),_P(na),
        *[_P(a) for a in bank],C.byref(err))
    if err.value:
        raise ValueError(f"principal canonical construction failed (code {err.value})")
    diagonal, base, pairs = {}, {}, {}
    for k in range(nl):
        a, value = tuple(am[:,k]), bank[0][k]
        if le[k] == 0:
            base[a] = value
        elif le[k] == 2 and vm[0,k] <= n and vm[1,k] > n:
            i,j = int(vm[0,k]-1),int(vm[1,k]-n-1)
            pairs[i,j,a] = value
            if i == j:
                diagonal[i,a] = value
    return diagonal,base,pairs


def _reference_beta(p, targets, reduction, budget):
    diag,base,_ = _normal_form(p,budget)
    wm = _F(np.zeros((5,6)));err = C.c_int64(-1)
    lock_beta_library().lock_beta_watson_weights(_P(p.rotation_cm),_I(reduction),_P(wm),C.byref(err))
    if err.value:
        raise ValueError("asymmetric-top reduction is singular; retain a coupled block")
    angles = [(0,4,0),(0,0,4),(4,0,0),(0,2,2),(2,2,0),(2,0,2)]
    directions = np.vstack((np.eye(3),[1,1,0],[1,-1,0],[1,0,1],[1,0,-1],[0,1,1],[0,1,-1]))
    def even(values):
        x,y,z = values[:3]
        return np.array([y,z,x,(values[7]+values[8])/2-y-z,
                         (values[3]+values[4])/2-x-y,(values[5]+values[6])/2-x-z])
    b0 = np.array([base.get(a,0).real for a in angles]);B=p.rotation_cm;out=[]
    for i in targets:
        q=np.array([diag.get((i,a),0).real for a in angles]);alpha=np.zeros((3,3))
        for a in range(3):
            for b in range(a,3):
                powers=[0,0,0];powers[a]+=1;powers[b]+=1
                alpha[a,b]=alpha[b,a]=diag.get((i,tuple(powers)),0).real/(1 if a==b else 2)
        rotation=np.zeros((3,3))
        for a in range(3):
            for b in range(3):
                if a!=b:rotation[a,b]=-alpha[a,b]/(B[a]-B[b])
        frame=[]
        for J in directions:
            v=0.
            for powers,co in base.items():
                if sum(powers)!=4:continue
                for a,power in enumerate(powers):
                    if power:
                        power2=list(powers);power2[a]-=1
                        v+=co.real*power*np.prod(J**power2)*(rotation@J)[a]
            frame.append(v)
        result=wm@(q+even(frame))
        A,b,c=B;num=(A-c)*alpha[1,1]+(b-A)*alpha[2,2]-(b-c)*alpha[0,0]
        if reduction==1:
            result[4]-=2*num/(b-c)**2*(b0[0]+b0[1]-b0[3])/4
        else:
            factor=-2*num/(b+c-2*A)**2*(b0[1]-b0[0]-b0[5]+b0[4])
            result+=np.array([1/8,-3/4,5/8,0,1/16])*factor
        out.append(result)
    return np.array(out)


def quartic_vibrational_betas(primitives, *, reduction="A", targets=None,
                             method="algebraic", maximum_workspace_bytes=128*1024**2,
                             representation="Ir"):
    """Five isolated nonlinear beta constants at principal Watson energy order 4.

    Native literal primitive sums are the default. method='reference' invokes
    the independent canonical contact at exactly the same order, not a
    difference between finite vibrational states or a higher-order model.
    Near/exact degeneracy is not regularized or removed from the supplied
    field; use principal_coupled_quartic_blocks for a degenerate manifold.
    """
    if not isinstance(primitives,QuarticBetaPrimitives):
        raise TypeError("QuarticBetaPrimitives required")
    from .native_rotor import normalize_representation

    rep = normalize_representation(representation)
    axes = {"Ir": (0, 1, 2), "IIr": (1, 2, 0), "IIIr": (2, 0, 1)}.get(rep)
    if axes is None:
        raise ValueError("choose the right-handed Ir, IIr or IIIr representation")
    p = primitives
    if rep != "Ir":
        def permute_axes(matrices):
            return None if matrices is None else matrices[..., axes, :][..., :, axes]

        p = replace(primitives, rotation_cm=primitives.rotation_cm[list(axes)],
                    coriolis=primitives.coriolis[list(axes)],
                    b1_cm=permute_axes(primitives.b1_cm), b2_cm=permute_axes(primitives.b2_cm),
                    b3_iik_cm=permute_axes(primitives.b3_iik_cm),
                    m1=permute_axes(primitives.m1), m2=permute_axes(primitives.m2))
    n = len(p.frequencies_cm)
    red = str(reduction).upper()
    if red not in _NAMES or method not in ("algebraic","reference"):
        raise ValueError("choose A/S reduction and algebraic/reference method")
    targets=tuple(range(n)) if targets is None else tuple(targets)
    if (not targets or any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer))
                          or not 0<=i<n for i in targets) or len(set(targets))!=len(targets)):
        raise ValueError("distinct zero-based target mode indices required")
    if any(abs(p.rotation_cm[a]-p.rotation_cm[b])<=1e-12 for a,b in [(0,1),(0,2),(1,2)]):
        raise ValueError("symmetric rotor: use principal_coupled_quartic_blocks")
    if any(abs(p.frequencies_cm[i]-p.frequencies_cm[j])<=1e-9
           for i in targets for j in range(n) if i!=j):
        raise ValueError("degenerate vibration: use principal_coupled_quartic_blocks")
    parts={};ir=1 if red=="A" else 2
    if method=="reference":
        beta=_reference_beta(p,targets,ir,maximum_workspace_bytes)
    else:
        if p.b3_iik_cm is None:
            raise ValueError("b3_iik_cm required for direct isolated beta sums")
        ids=_F(np.array(targets,np.int64)+1);out=_F(np.zeros((5,len(ids))))
        terms=_F(np.zeros((5,len(ids),3)));err=C.c_int64(-1)
        lock_beta_library().lock_beta_asymmetric(_I(n),_I(len(ids)),_P(ids),_I(ir),
            *[_P(a) for a in (p.frequencies_cm,p.rotation_cm,p.cubic_cm,p.quartic_cm,
                              p.coriolis,p.b1_cm,p.b2_cm,p.b3_iik_cm)],
            _P(out),_P(terms),C.byref(err))
        if err.value:
            raise ValueError(f"algebraic beta denominator/reduction error (code {err.value})")
        beta=out.T.copy()
        parts={name:terms[:,:,k].T.copy() for k,name in enumerate(("adiabatic","mixed","rotational"))}
    return QuarticBetaResult(beta,targets,_NAMES[red],red,method,parts,rep)


def linear_quartic_vibrational_betas(frequencies_cm, B_cm, inertia_response,
                                    cubic_cm, quartic_cm, weighted_coriolis):
    """Direct linear principal beta_D, including degenerate bending centroids.

    inertia_response is C_i=-B1_i,perp,perp/omega_i. weighted_coriolis has
    shape (mode,mode,2), Z_ija=zeta_ija*sqrt(omega_j/omega_i), matching
    the rectilinear linear molecular input. Equivalent bend components share
    the centroid coefficient; count a physical bending occupation once.
    """
    w=np.asarray(frequencies_cm,float);n=len(w) if w.ndim==1 else 0
    if not 1<=n<=384 or not np.all(np.isfinite(w)) or np.any(w<=0) or not np.isfinite(B_cm) or B_cm<=0:
        raise ValueError("positive finite linear frequencies and B required")
    w=_F(w);c=_array(inertia_response,(n,),"linear inertia response")
    z=_array(weighted_coriolis,(n,n,2),"weighted Coriolis")
    f3=_force(cubic_cm,n,3);f4=_force(quartic_cm,n,4);out=_F(np.zeros(n));err=C.c_int64(-1)
    lock_beta_library().lock_beta_linear(_I(n),_R(B_cm),_P(w),_P(c),_P(f3),_P(f4),_P(z),_P(out),C.byref(err))
    if err.value:
        raise ValueError(f"linear algebraic beta error (code {err.value})")
    return QuarticBetaResult(out[:,None],tuple(range(n)),("D",),"linear","algebraic",{})


def principal_coupled_quartic_blocks(primitives, *, maximum_workspace_bytes=128*1024**2):
    """Principal algebraic operator blocks for symmetric tops/degenerate modes.

    Return (base, blocks); each block contains mode indices, harmonic origin,
    angular powers and Hermitian coefficient matrices in cm^-1. All H21,
    H22, H23, H24 interactions within each exactly degenerate fundamental are
    retained. This is the coupled counterpart, not five spurious asymmetric
    constants or discarded l/Coriolis interactions. Angular products are Weyl
    symmetrized when forming the LOCK rotational operator.
    """
    if not isinstance(primitives,QuarticBetaPrimitives):
        raise TypeError("QuarticBetaPrimitives required")
    p=primitives;_,raw,pairs=_normal_form(p,maximum_workspace_bytes)
    angles=tuple((a,b,g-a-b) for g in range(5) for a in range(g+1) for b in range(g-a+1))
    base=np.array([raw.get(a,0) for a in angles],complex)
    for k,a in enumerate(angles):
        if sum(a):base[k]+=.5*sum(pairs.get((i,i,a),0) for i in range(len(p.frequencies_cm)))
    blocks=[];used=set()
    for i,w in enumerate(p.frequencies_cm):
        if i in used:continue
        ids=tuple(j for j,v in enumerate(p.frequencies_cm) if abs(v-w)<=1e-9);used.update(ids)
        values=np.array([[[pairs.get((j,k,a),0) for k in ids] for j in ids] for a in angles],complex)
        for j in range(len(ids)):values[0,j,j]-=w
        if not np.allclose(values,values.conj().swapaxes(1,2),atol=1e-10):
            raise ValueError("non-Hermitian coupled beta block")
        blocks.append(dict(modes=ids,harmonic_origin_cm=float(w),angular_powers=angles,coefficients_cm=values))
    return dict(angular_powers=angles,coefficients_cm=base),tuple(blocks)


# Preserve the existing arbitrary-state matrix contraction as an explicit control.
def centrifugal_response_reference_from_normal_operators(*args,**kwargs):
    from .centrifugal_response import centrifugal_response_from_normal_operators
    return centrifugal_response_from_normal_operators(*args,**kwargs)
