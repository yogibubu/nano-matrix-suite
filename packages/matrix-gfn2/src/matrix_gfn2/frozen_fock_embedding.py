"""Frozen-Fock DFT-in-MOUSE embedding with explicit occupied orthogonality.

The high-level region receives a projected low-level Fock difference at a
fixed parent density. The caller chooses either the projected active basis
or the complete complement of the resolved frozen environment occupied
space. Both enforce occupied orthogonality in the common AO metric. There is no
spectral subtraction, level-shift parameter, or clipping of response roots.
This is frozen embedding: it does not perform static freeze-and-thaw cycles.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh,solve,svd


@dataclass(frozen=True)
class FrozenOccupiedPartition:
    active_coefficients: np.ndarray
    environment_coefficients: np.ndarray
    localization_weights: np.ndarray
    boundary_gap: float


def partition_occupied_orbitals(coefficients, overlap, fragment_ao_indices,
                                active_occupied, *, degeneracy_tolerance=1e-6):
    """Split occupied MOs by their fragment Lowdin population support.

    Complete occupied subspaces, not individual canonical orbital phases,
    define the partition. Splitting a degenerate localization multiplet is
    rejected rather than silently breaking the fragment symmetry.
    """
    c=np.asarray(coefficients,dtype=float);s=np.asarray(overlap,dtype=float)
    indices=np.asarray(fragment_ao_indices)
    if c.ndim!=2 or s.shape!=(c.shape[0],)*2 or not np.all(np.isfinite(c)):
        raise ValueError('occupied coefficients and AO metric are incompatible')
    if indices.ndim!=1 or indices.dtype.kind not in 'iu' or len(np.unique(indices))!=len(indices) or np.any(indices<0) or np.any(indices>=len(s)):
        raise ValueError('fragment AO indices are invalid')
    if not 0<active_occupied<c.shape[1]:raise ValueError('active occupied count must partition the occupied space')
    if not np.allclose(c.T@s@c,np.eye(c.shape[1]),atol=2e-7,rtol=0):raise ValueError('occupied orbitals are not metric orthonormal')
    e,v=eigh(s)
    if e[0]<=0:raise ValueError('AO metric must be positive')
    orth=((v*np.sqrt(e))@v.T)@c
    support=orth[indices].T@orth[indices]
    weights,rotation=eigh((support+support.T)*.5)
    weights=weights[::-1];rotation=rotation[:,::-1]
    gap=float(weights[active_occupied-1]-weights[active_occupied])
    if gap<=degeneracy_tolerance:raise ValueError(f'occupied partition splits an unresolved localization multiplet: gap {gap:.6g}')
    return FrozenOccupiedPartition(c@rotation[:,:active_occupied],c@rotation[:,active_occupied:],weights,gap)


def project_occupied_to_local(active_coefficients, cross_overlap_local_parent, local_overlap):
    """Project occupied parent orbitals and preserve their integer population."""
    s=np.asarray(local_overlap,dtype=float)
    c=solve(s,np.asarray(cross_overlap_local_parent)@np.asarray(active_coefficients),assume_a='pos')
    gram=c.T@s@c;values,vectors=eigh((gram+gram.T)*.5)
    if values[0]<=1e-10:raise ValueError('occupied projection loses a local direction')
    result=c@((vectors/np.sqrt(values))@vectors.T)
    return result,values


def project_fock_difference(fock_difference_local, local_overlap, cross_overlap_high_local):
    """Transfer an AO-covariant operator with the dual low-level basis."""
    delta=np.asarray(fock_difference_local,dtype=float)
    s=np.asarray(local_overlap,dtype=float);cross=np.asarray(cross_overlap_high_local,dtype=float)
    if delta.shape!=s.shape or not np.allclose(delta,delta.T,atol=2e-10,rtol=0):raise ValueError('Fock difference must be symmetric in the local AO basis')
    dual=solve(s,cross.T,assume_a='pos')
    result=dual.T@delta@dual
    return (result+result.T)*.5


def frozen_occupied_complement(high_overlap, overlap_high_environment_occupied,
                               *, relative_rank_tolerance=1e-9):
    """S-orthonormal high basis satisfying exact frozen occupied constraints.

    Numerically unresolved constraints are identified by their relative
    singular values, not by a fitted Pauli level shift. The retained basis
    is tested in the original high AO metric and against frozen orbitals.
    """
    s=np.asarray(high_overlap,dtype=float);cross=np.asarray(overlap_high_environment_occupied,dtype=float)
    e,v=eigh(s)
    if e[0]<=0:raise ValueError('high-level AO metric must be positive')
    inverse=(v/np.sqrt(e))@v.T
    _,singular,right=svd(cross.T@inverse,full_matrices=True,lapack_driver='gesdd')
    rank=int(np.count_nonzero(singular>singular[0]*relative_rank_tolerance)) if len(singular) and singular[0]>0 else 0
    basis=inverse@right[rank:].T
    if not np.allclose(basis.T@s@basis,np.eye(basis.shape[1]),atol=2e-9,rtol=0):raise ValueError('frozen embedding basis fails its AO metric check')
    return basis,singular,rank


def orthogonalized_active_basis(full_overlap, active_coefficients, frozen_coefficients):
    """Project active functions into a common-basis frozen complement.

    Unlike taking a null space inside a fragment-only AO basis, the projection
    retains the environment tails and the complete active rank. The caller
    supplies the common Gaussian basis and metric, so mixed integrals and
    dipoles can be evaluated on the same resulting orbitals.
    """
    s=np.asarray(full_overlap,dtype=float);a=np.asarray(active_coefficients,dtype=float);b=np.asarray(frozen_coefficients,dtype=float)
    if s.shape!=(a.shape[0],)*2 or b.shape[0]!=len(s):raise ValueError('active/frozen coefficients require the same AO basis')
    if not np.allclose(b.T@s@b,np.eye(b.shape[1]),atol=2e-8,rtol=0):raise ValueError('frozen occupied orbitals must be metric orthonormal')
    projected=a-b@(b.T@s@a)
    metric=projected.T@s@projected;values,vectors=eigh((metric+metric.T)*.5)
    if values[0]<=1e-10:raise ValueError('active functions lose rank after frozen occupied projection')
    result=projected@((vectors/np.sqrt(values))@vectors.T)
    if not np.allclose(result.T@s@result,np.eye(result.shape[1]),atol=2e-8,rtol=0):raise ValueError('projected active basis is not metric orthonormal')
    if np.max(abs(b.T@s@result),initial=0)>2e-8:raise ValueError('active projection fails the frozen occupied constraint')
    return result,values


def frozen_environment_potential(parent_fock, parent_kinetic, active_fock,
                                  active_kinetic, active_overlap,
                                  overlap_parent_active):
    """Transfer an effective environment potential, not a second kinetic term.

    A fragment Fock matrix is extended outside its AO span as T_parent plus
    the projected fragment effective potential F_active-T_active. Therefore
    V_emb=(F_parent-T_parent)-P(F_active-T_active)P.T. Projecting F_active
    itself would count T_parent-P T_active P.T twice in the enlarged basis.
    The extension is an explicit frozen nonlocal-potential approximation.
    """
    f=np.asarray(parent_fock,dtype=float);t=np.asarray(parent_kinetic,dtype=float)
    fa=np.asarray(active_fock,dtype=float);ta=np.asarray(active_kinetic,dtype=float)
    if f.ndim!=2 or f.shape[0]!=f.shape[1] or t.shape!=f.shape:
        raise ValueError('parent Fock and kinetic matrices require one square AO basis')
    if fa.ndim!=2 or fa.shape[0]!=fa.shape[1] or ta.shape!=fa.shape:
        raise ValueError('active Fock and kinetic matrices require one square AO basis')
    if not all(np.all(np.isfinite(x)) for x in (f,t,fa,ta)):
        raise ValueError('Fock and kinetic matrices must be finite')
    if not all(np.allclose(x,x.T,atol=2e-10,rtol=0) for x in (f,t,fa,ta)):
        raise ValueError('Fock and kinetic matrices must be symmetric')
    cross=np.asarray(overlap_parent_active,dtype=float)
    if cross.shape!=(len(f),len(fa)):raise ValueError('parent-active overlap has incompatible dimensions')
    potential=f-t-project_fock_difference(fa-ta,active_overlap,cross)
    return (potential+potential.T)*.5


def project_density_response_kernel(kernel, low_overlap, overlap_low_high):
    """Transfer a real Fock-density Jacobian with adjoint density/potential maps.

    This is also a low-cost orbital-Hessian preconditioner for an embedded
    DFT SCF. The DFT energy, gradient, and final optical kernel are separate.
    """
    s=np.asarray(low_overlap,dtype=float);cross=np.asarray(overlap_low_high,dtype=float)
    if s.ndim!=2 or s.shape[0]!=s.shape[1] or cross.ndim!=2 or cross.shape[0]!=len(s):
        raise ValueError('kernel transfer requires compatible AO metrics')
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(cross)):
        raise ValueError('kernel transfer matrices must be finite')
    mapping=solve(s,cross,assume_a='pos')
    def apply(density):
        raw=np.asarray(density)
        if np.iscomplexobj(raw) or raw.shape!=(mapping.shape[1],)*2 or not np.all(np.isfinite(raw)):
            raise ValueError('a finite real high-basis density perturbation is required')
        if not np.allclose(raw,raw.T,atol=2e-12,rtol=0):raise ValueError('density perturbation must be symmetric')
        projected=mapping@raw@mapping.T;projected=(projected+projected.T)*.5
        response=np.asarray(kernel(projected),dtype=float)
        if response.shape!=s.shape or not np.all(np.isfinite(response)):
            raise ValueError('low-basis kernel returned an incompatible response')
        result=mapping.T@response@mapping
        return (result+result.T)*.5
    return apply
