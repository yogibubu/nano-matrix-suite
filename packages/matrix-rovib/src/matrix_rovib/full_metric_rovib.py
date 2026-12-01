"""Coupled resolved E1 lines from any common contracted vibrational field.

The input may be a nonpolynomial TRINITY weak-form result or the existing
FundamentalRovibField. No additional effective H31/contact term is accepted.
Angular conventions are shared with the HW response owner.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from .native_rotor import angular_momentum_operators
from .herman_wallis import body_fixed_direction_cosines


@dataclass(frozen=True)
class CoupledContractedRovibLines:
    lower_energies_cm: np.ndarray
    upper_energies_cm: np.ndarray
    amplitudes_debye: np.ndarray
    reference_amplitudes_debye: np.ndarray
    lower_reference_overlaps: np.ndarray
    upper_reference_overlaps: np.ndarray
    lines: tuple
    diagnostics: dict


def coupled_contracted_rovibrational_lines(field, lower_J, upper_J, *,
        lower_vibrations=(0,), upper_vibrations=None, minimum_strength=1e-14,
        maximum_workspace_bytes=1024**3):
    """Diagonalize the supplied bare common-basis rovibrational Hamiltonian.

    Labels follow maximum overlap with uncoupled vibrational/rotor states,
    not energy ordering across a resonance. Small overlaps are reported rather
    than replaced by pure-state labels. Strengths are reduced E1 |M|^2 (D^2),
    in LOCK's angular normalization; no thermal populations are included.
    Exactly degenerate rotor eigenvectors admit unitary mixing: only summed
    strengths in that subspace are basis invariant. Dressed columns are phased
    against their assigned uncoupled parent before signed moments are returned.
    """
    phi = body_fixed_direction_cosines(lower_J, upper_J)
    e = np.asarray(field.energies_cm, float)
    if e.ndim != 1 or not len(e) or not np.all(np.isfinite(e)) or np.any(np.diff(e) < 0):
        raise ValueError('ordered finite vibrational energies required')
    nv=len(e)
    if isinstance(maximum_workspace_bytes,bool) or not isinstance(maximum_workspace_bytes,(int,np.integer)) or maximum_workspace_bytes<1:
        raise ValueError('positive integer memory budget required')
    c = np.asarray(field.coriolis_cm); r = np.asarray(field.rotational_cm)
    if field.dipole_debye is None: raise ValueError('line intensities require a supplied dipole surface')
    dip = np.asarray(field.dipole_debye)
    for a, shape in ((c, (3,nv,nv)),(r, (3,3,nv,nv)),(dip, (3,nv,nv))):
        if a.shape != shape or not np.all(np.isfinite(a)) or not np.allclose(a, a.conj().swapaxes(-1,-2), atol=1e-10, rtol=1e-10):
            raise ValueError('common finite Hermitian contracted operators required')
    if not np.allclose(r, r.swapaxes(0,1), atol=1e-10, rtol=1e-10):
        raise ValueError('rotational Cartesian tensor must be symmetric')
    if not np.isfinite(minimum_strength) or minimum_strength < 0:
        raise ValueError('nonnegative finite strength threshold required')
    nl, nu = phi.shape[1:]
    if 16*(10*(nv*nl)**2+10*(nv*nu)**2+4*nv**2*nl*nu) > maximum_workspace_bytes:
        raise MemoryError('coupled rovibrational blocks exceed the declared memory budget')
    def indices(values):
        a = tuple(values)
        if not a or len(set(a)) != len(a) or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or not 0 <= v < nv for v in a):
            raise ValueError('distinct bounded vibrational labels required')
        return a
    lower_vibrations = indices(lower_vibrations)
    upper_vibrations = indices(range(1,nv) if upper_vibrations is None else upper_vibrations)
    def solve(J):
        angular = np.array(angular_momentum_operators(J)); nr = 2*J+1
        h = np.kron(np.diag(e), np.eye(nr)).astype(complex)
        h += np.einsum('aij,akl->ikjl', c, angular).reshape(nv*nr,nv*nr)
        h += np.einsum('abij,akm,bml->ikjl', r, angular, angular).reshape(nv*nr,nv*nr)
        if not np.allclose(h,h.conj().T,atol=1e-9,rtol=1e-11): raise ValueError('rovibrational block is not Hermitian')
        values, vectors = eigh(h); model = np.zeros_like(h); rotors = []
        for v in range(nv):
            _, u = eigh(np.einsum('ab,akm,bml->kl',r[:,:,v,v],angular,angular))
            model[v*nr:(v+1)*nr,v*nr:(v+1)*nr] = u; rotors.append(u)
        overlaps = model.conj().T@vectors
        ii, jj = linear_sum_assignment(-abs(overlaps)**2); order = jj[np.argsort(ii)]
        values = values[order]; vectors = vectors[:,order]
        phase=np.diag(model.conj().T@vectors)
        vectors=vectors*np.exp(-1j*np.angle(phase))[None,:]
        return values, vectors, rotors, abs(np.diag(model.conj().T@vectors))**2
    el, ul, rl, ol = solve(lower_J); eu, uu, ru, ou = solve(upper_J)
    d = np.einsum('aij,akl->ikjl', dip, phi).reshape(nv*nl,nv*nu)
    moments = ul.conj().T@d@uu; refs = np.zeros_like(moments); lines = []
    for vl in lower_vibrations:
        for vu in upper_vibrations:
            ref = rl[vl].conj().T@np.einsum('a,aij->ij',dip[:,vl,vu],phi)@ru[vu]
            refs[vl*nl:(vl+1)*nl,vu*nu:(vu+1)*nu] = ref
            for il in range(nl):
                for iu in range(nu):
                    left, right = vl*nl+il, vu*nu+iu
                    m, m0 = moments[left,right], ref[il,iu]
                    strength, reference = float(abs(m)**2), float(abs(m0)**2)
                    if max(strength,reference) < minimum_strength: continue
                    lines.append(dict(lower_vibration=vl,upper_vibration=vu,
                        lower_J=int(lower_J),upper_J=int(upper_J),lower_level=il,upper_level=iu,
                        frequency_cm=float(eu[right]-el[left]),strength_D2=strength,
                        reference_strength_D2=reference,
                        correction_factor=strength/reference if reference > minimum_strength else None,
                        lower_reference_overlap=float(ol[left]),upper_reference_overlap=float(ou[right])))
    return CoupledContractedRovibLines(el,eu,moments,refs,ol,ou,tuple(lines),
        dict(vibrational_states=nv,coordinate_id=field.coordinate_id,
            effective_h31_added=False,isolated_band_fit_used=False,
            strength_definition='reduced E1 squared amplitude in LOCK angular normalization'))
