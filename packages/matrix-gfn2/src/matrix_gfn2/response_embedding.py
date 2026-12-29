"""Projected, frozen-reference embedding of a restricted TDA response.

The parent model retains its selected environment and charge-transfer space.
A local change of method replaces an operator, not a broadened spectrum::

    A_emb = A_parent + U (A_high - A_low) U.conj().T
    d_emb = d_parent + U (d_high - d_low)

U is an explicitly qualified isometry into the parent configuration space.
The local low and high operators must use the same local configuration basis.
For different orbital bases, ``transition_isometry`` supplies the polar factor
of their occupied--virtual overlap. No instability, negative line strength,
or rank-deficient projection is repaired by changing eigenvalues.

This module assembles a response on supplied orbital references. The separate
``frozen_fock_embedding`` module supplies fixed-environment ground-state
projection primitives; it does not make this coupling model exact subsystem
TDDFT.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import numpy as np
from scipy.linalg import eigh, svd


class ResponseInstabilityError(ValueError):
    """The assembled TDA operator has a nonpositive excitation energy."""


def _real_array(value, ndim, name):
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.ndim != ndim or not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must be a finite real array of rank {ndim}")
    result = np.array(raw, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _numeric_array(value, ndim, name):
    raw = np.asarray(value)
    if raw.ndim != ndim or raw.dtype.kind not in 'biufc' or not np.all(np.isfinite(raw)):
        raise ValueError(f'{name} must be a finite numeric array of rank {ndim}')
    result = np.array(raw, dtype=complex if np.iscomplexobj(raw) else float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class TDAResponseModel:
    """Hermitian singlet TDA matrix (hartree) and physical dipole vertices (e bohr).

    Dipole vertices are <configuration|mu|0>, including the closed-shell sqrt(2)
    factor. Each row
    refers to the same orthonormal configuration as its matrix row/column.
    """
    matrix_hartree: np.ndarray
    dipole_vertices_au: np.ndarray

    def __post_init__(self):
        matrix = _numeric_array(self.matrix_hartree, 2, 'TDA matrix')
        vertices = _numeric_array(self.dipole_vertices_au, 2, 'dipole vertices')
        if not len(matrix) or matrix.shape != (len(matrix), len(matrix)):
            raise ValueError('TDA matrix must be nonempty and square')
        if vertices.shape != (len(matrix), 3):
            raise ValueError('each TDA configuration requires three dipole components')
        if not np.allclose(matrix, matrix.conj().T, atol=1e-11, rtol=0):
            raise ValueError('TDA matrix must be Hermitian')
        object.__setattr__(self, 'matrix_hartree', matrix)
        object.__setattr__(self, 'dipole_vertices_au', vertices)

    @cached_property
    def _positive_eigensystem(self):
        energies, vectors = eigh(self.matrix_hartree, check_finite=False, driver='evd')
        if energies[0] <= 0:
            raise ResponseInstabilityError(
                f'embedded TDA minimum {energies[0]:.12g} hartree is not positive')
        energies.setflags(write=False)
        vectors.setflags(write=False)
        return energies, vectors

    @cached_property
    def positive_square_root(self):
        energies, vectors = self._positive_eigensystem
        root = (vectors*np.sqrt(energies)) @ vectors.conj().T
        root.setflags(write=False)
        return root

    def solve(self):
        energies, vectors = self._positive_eigensystem
        return TDAPoleResponse(energies, vectors.conj().T @ self.dipole_vertices_au)


@dataclass(frozen=True)
class TDAPoleResponse:
    """Positive-energy response from a single TDA operator, without clipping."""
    energies_hartree: np.ndarray
    transition_dipoles_au: np.ndarray

    def __post_init__(self):
        energy = _real_array(self.energies_hartree, 1, 'pole energies')
        dipole = _numeric_array(self.transition_dipoles_au, 2, 'transition dipoles')
        if not len(energy) or np.any(energy <= 0) or dipole.shape != (len(energy), 3):
            raise ValueError('positive poles and their three dipole components are required')
        object.__setattr__(self, 'energies_hartree', energy)
        object.__setattr__(self, 'transition_dipoles_au', dipole)

    @property
    def oscillator_strengths(self):
        return (2./3.) * self.energies_hartree * np.sum(abs(self.transition_dipoles_au)**2, axis=1)

    def polarizability(self, photon_energy_hartree, damping_hartree):
        """Complex tensor, including resonant and antiresonant terms (bohr^3)."""
        omega = np.asarray(photon_energy_hartree, dtype=float)
        if not np.all(np.isfinite(omega)) or np.any(omega < 0):
            raise ValueError('photon energies must be finite and nonnegative')
        if not np.isfinite(damping_hartree) or damping_hartree <= 0:
            raise ValueError('positive finite damping is required')
        z = omega[..., None] + 1j*damping_hartree
        dipole = self.transition_dipoles_au
        if not np.iscomplexobj(dipole):
            weights = 2*self.energies_hartree/(self.energies_hartree**2-z*z)
            return np.einsum('...n,ni,nj->...ij', weights,dipole,dipole,optimize=True)
        resonant = np.einsum('...n,ni,nj->...ij',1/(self.energies_hartree-z),
                             dipole.conj(),dipole,optimize=True)
        antiresonant = np.einsum('...n,ni,nj->...ij',1/(self.energies_hartree+z),
                                 dipole,dipole.conj(),optimize=True)
        return resonant+antiresonant

    def dissipative_tensor(self, photon_energy_hartree, damping_hartree):
        """Hermitian loss tensor (alpha-alpha^H)/(2i), without clipping."""
        alpha = self.polarizability(photon_energy_hartree,damping_hartree)
        return (alpha-alpha.conj().swapaxes(-2,-1))/(2j)

    def gaussian_tensor(self, photon_energy_hartree, sigma_hartree):
        """Normalized oscillator-strength tensor density per hartree."""
        omega = np.asarray(photon_energy_hartree, dtype=float)
        if not np.all(np.isfinite(omega)) or not np.isfinite(sigma_hartree) or sigma_hartree <= 0:
            raise ValueError('finite energies and a positive Gaussian width are required')
        weights = np.exp(-.5*((omega[..., None]-self.energies_hartree)/sigma_hartree)**2)
        weights *= (2./3.)*self.energies_hartree/(np.sqrt(2*np.pi)*sigma_hartree)
        return np.einsum('...n,ni,nj->...ij', weights,
                         self.transition_dipoles_au.conj(), self.transition_dipoles_au, optimize=True)


@dataclass(frozen=True)
class TransitionIsometry:
    """Polar factor and singular values of a common-space overlap map."""
    matrix: np.ndarray
    overlap_singular_values: np.ndarray

    def __post_init__(self):
        matrix = _numeric_array(self.matrix, 2, 'transition isometry')
        singular = _real_array(self.overlap_singular_values, 1, 'overlap singular values')
        if len(matrix) < matrix.shape[1] or singular.shape != (matrix.shape[1],):
            raise ValueError('the parent space must contain the complete local space')
        if np.any(singular <= 0):
            raise ValueError('overlap map must have full local rank')
        if not np.allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[1]), atol=2e-8, rtol=0):
            raise ValueError('transition embedding must be an isometry')
        object.__setattr__(self, 'matrix', matrix)
        object.__setattr__(self, 'overlap_singular_values', singular)


def transition_isometry(occupied_overlap, virtual_overlap,
                        parent_occupied, parent_virtual, local_occupied, local_virtual,
                        *, relative_rank_tolerance=1e-10):
    """Build the polar factor of <i_parent|i_local><a_parent|a_local>.

    Pair indices refer to rows/columns of the supplied orbital overlaps.
    A lost local direction raises an error; no singular value is floored.
    The singular values expose how well the chosen spaces actually overlap.
    """
    so = _numeric_array(occupied_overlap, 2, 'occupied overlap')
    sv = _numeric_array(virtual_overlap, 2, 'virtual overlap')
    indices = []
    for value, maximum, name in ((parent_occupied, so.shape[0], 'parent occupied'),
                                (parent_virtual, sv.shape[0], 'parent virtual'),
                                (local_occupied, so.shape[1], 'local occupied'),
                                (local_virtual, sv.shape[1], 'local virtual')):
        raw = np.asarray(value)
        if raw.ndim != 1 or raw.dtype.kind not in 'iu' or not len(raw):
            raise ValueError(f'{name} indices must be a nonempty integer vector')
        if np.any(raw < 0) or np.any(raw >= maximum):
            raise ValueError(f'{name} index lies outside the orbital overlap')
        indices.append(raw)
    po, pv, lo, lv = indices
    if po.shape != pv.shape or lo.shape != lv.shape or len(po) < len(lo):
        raise ValueError('configuration spaces have incompatible dimensions')
    if len(set(zip(po, pv))) != len(po) or len(set(zip(lo, lv))) != len(lo):
        raise ValueError('occupied-virtual configurations must be unique')
    if not 0 < relative_rank_tolerance < 1:
        raise ValueError('relative rank tolerance must lie between zero and one')
    overlap = so[po[:, None], lo].conj() * sv[pv[:, None], lv]
    left, singular, right = svd(overlap, full_matrices=False,
                                check_finite=False, lapack_driver='gesdd')
    if singular[0] <= 0 or singular[-1] <= singular[0]*relative_rank_tolerance:
        raise ValueError(f'common transition space loses rank: smallest overlap {singular[-1]:.4g}')
    return TransitionIsometry(left @ right, singular[::-1])



def factorized_transition_projection(occupied_overlap, virtual_overlap,
                                    parent_occupied, parent_virtual,
                                    local_occupied, local_virtual, *, tolerance=2e-6):
    """Isometric same-orbital-frame embedding without a dense pair-space SVD.

    Unlike transition_isometry this requires complete, equal orbital spaces.
    Polar factors remove only AO-metric roundoff; selected local transitions
    must lie wholly inside the retained parent symmetry sector.
    """
    from scipy.linalg import polar
    from scipy.sparse.linalg import LinearOperator
    so = _real_array(occupied_overlap, 2, 'occupied overlap')
    sv = _real_array(virtual_overlap, 2, 'virtual overlap')
    for overlap in (so, sv):
        if (overlap.shape[0] != overlap.shape[1] or
                np.max(abs(overlap.T@overlap-np.eye(len(overlap)))) > tolerance):
            raise ValueError('Factorized projection requires identical complete orbital spaces')
    so, sv = polar(so)[0], polar(sv)[0]
    indices = []
    for raw, maximum in ((parent_occupied,len(so)), (parent_virtual,len(sv)),
                         (local_occupied,len(so)), (local_virtual,len(sv))):
        raw = np.asarray(raw)
        if (raw.ndim != 1 or raw.dtype.kind not in 'iu' or not len(raw)
                or np.any(raw < 0) or np.any(raw >= maximum)):
            raise ValueError('Invalid transition indices')
        indices.append(raw)
    po, pv, lo, lv = indices
    if len(po)!=len(pv) or len(lo)!=len(lv):
        raise ValueError('Incompatible transition indices')
    if any(len(set(zip(i,j))) != len(i) for i,j in ((po,pv),(lo,lv))):
        raise ValueError('Transition indices must be unique')
    mask = np.zeros((len(so),len(sv)))
    mask[po,pv] = 1.
    contained = so.T**2 @ mask @ sv**2
    if np.max(abs(contained[lo,lv]-1)) > tolerance:
        raise ValueError('Local transitions leave the complete parent sector')
    def lift(value):
        local = np.zeros_like(mask, dtype=complex)
        local[lo,lv] = np.asarray(value).reshape(-1)
        return (so@local@sv.T)[po,pv]
    def project(value):
        parent = np.zeros_like(mask, dtype=complex)
        parent[po,pv] = np.asarray(value).reshape(-1)
        return (so.T@parent@sv)[lo,lv]
    return LinearOperator((len(po),len(lo)),matvec=lift,rmatvec=project,dtype=complex)


def project_tda_response(model, transition_map):
    """Project a high-level operator and its dipole onto the common local space."""
    u = transition_map.matrix
    if model.matrix_hartree.shape[0] != u.shape[0]:
        raise ValueError('operator and projection parent dimensions differ')
    matrix = u.conj().T @ model.matrix_hartree @ u
    return TDAResponseModel((matrix+matrix.conj().T)*.5, u.conj().T @ model.dipole_vertices_au)


def embed_tda_response(parent, local_low, local_high, local_to_parent):
    """Insert a local change of response method into the complete parent model.

    Couplings between the local space and its orthogonal complement remain
    those of the parent. All-low recovery follows from the same assembly,
    with no method-specific branch. Positivity is tested by ``model.solve``.
    """
    u = local_to_parent.matrix
    if u.shape != (len(parent.matrix_hartree), len(local_low.matrix_hartree)):
        raise ValueError('parent/local dimensions do not match the embedding map')
    if local_high.matrix_hartree.shape != local_low.matrix_hartree.shape:
        raise ValueError('low and high local operators require one common configuration space')
    delta = local_high.matrix_hartree-local_low.matrix_hartree
    matrix = parent.matrix_hartree + (u @ delta) @ u.conj().T
    vertices = parent.dipole_vertices_au + u @ (local_high.dipole_vertices_au-local_low.dipole_vertices_au)
    return TDAResponseModel((matrix+matrix.conj().T)*.5, vertices)


@dataclass(frozen=True)
class ExpandedTDAEmbedding:
    """High local space plus the orthogonal parent environment space."""
    model: TDAResponseModel
    parent_partition_basis: np.ndarray


def expand_tda_response(parent, local_low, local_high, local_to_parent, local_to_high):
    """Replace a local response while retaining the complete high-level space.

    In the parent basis [U,Q], write A_parent=[[P,C],[C.conj().T,B]]. If W embeds
    the common local space into the high-level space, the response operator is

        [[A_high + W(P-A_low)W.conj().T, W C], [C.conj().T W.conj().T, B]].

    Its vertices are [d_high + W(U.conj().T d_parent-d_low), Q.conj().T d_parent].
    Additional high-level radial/core/virtual configurations are retained,
    rather than discarded by projecting A_high down to a minimal basis.
    Taking A_high=A_low and W=I recovers the complete parent by a unitary
    basis change. An empty environment gives the complete high-level model
    when the local low model equals the parent. The ground reference stays
    frozen; no self-consistent high-level embedding potential is implied.
    """
    from scipy.linalg import qr
    u, w = local_to_parent.matrix, local_to_high.matrix
    n = len(local_low.matrix_hartree)
    if u.shape != (len(parent.matrix_hartree), n) or w.shape != (len(local_high.matrix_hartree), n):
        raise ValueError('local-to-parent and local-to-high spaces do not match the models')
    complete, _ = qr(u, mode='full', check_finite=False)
    q = complete[:, n:]
    partition = np.column_stack((u, q))
    app = u.conj().T @ parent.matrix_hartree @ u
    coupling = u.conj().T @ parent.matrix_hartree @ q
    bath = q.conj().T @ parent.matrix_hartree @ q
    nh, nb = len(local_high.matrix_hartree), q.shape[1]
    matrix = np.empty((nh+nb, nh+nb), dtype=np.result_type(parent.matrix_hartree, local_high.matrix_hartree, w))
    matrix[:nh, :nh] = local_high.matrix_hartree + (w @ (app-local_low.matrix_hartree)) @ w.conj().T
    matrix[:nh, nh:] = w @ coupling
    matrix[nh:, :nh] = matrix[:nh, nh:].conj().T
    matrix[nh:, nh:] = bath
    vertices = np.vstack((local_high.dipole_vertices_au + w @
                          (u.conj().T @ parent.dipole_vertices_au-local_low.dipole_vertices_au),
                          q.conj().T @ parent.dipole_vertices_au))
    model = TDAResponseModel((matrix+matrix.conj().T)*.5, vertices)
    partition.setflags(write=False)
    return ExpandedTDAEmbedding(model, partition)


def normalized_tda_response_embedding(parent, local_low, local_high,
                                      local_to_parent, local_to_high):
    """Frozen-reference response embedding in energy-normalized coordinates.

    This is an explicit approximate coupling model, not self-consistent PbE.
    Let [U,Q] partition the parent into [[P,C],[C.conj().T,B]], and let W map
    the common local space into the full high-level local space. Define

        R = sqrt(A_high) W invsqrt(A_low).
        A_emb = [[A_high + R(P-A_low)R.conj().T, R C], [C.conj().T R.conj().T, B]].
        d_emb = [d_high + R(U.conj().T d_parent-d_low), Q.conj().T d_parent].

    Environment couplings are retained in energy-normalized coordinates,
    rather than as an additive difference of differently scaled operators.
    All-low and all-high limits are exact. If all three input operators are
    positive and W is contractive (W W.conj().T <= I), the resulting operator is
    positive: its Schur complement is

        sqrt(A_high) [(I-W W.conj().T) + W invsqrt(A_low)
          (P-C inv(B) C.conj().T) invsqrt(A_low) W.conj().T] sqrt(A_high).

    No eigenvalue is floored, shifted, clipped, or fitted. Positivity refers
    to excitation energies and positive-frequency line weights. The damped
    complex Kubo tensor is returned without projecting its dissipative part.
    Quantitative spectral agreement requires a separate check.
    """
    from scipy.linalg import cholesky, qr
    u, w = local_to_parent.matrix, local_to_high.matrix
    n = len(local_low.matrix_hartree)
    if u.shape != (len(parent.matrix_hartree), n) or w.shape != (len(local_high.matrix_hartree), n):
        raise ValueError('local-to-parent and local-to-high spaces do not match the models')
    try:
        cholesky(parent.matrix_hartree, lower=True, check_finite=False)
    except np.linalg.LinAlgError as error:
        raise ResponseInstabilityError('parent response is not positive definite') from error
    low_energy, low_vectors = eigh(local_low.matrix_hartree, check_finite=False)
    if low_energy[0] <= 0:
        raise ResponseInstabilityError('local responses must both be positive definite')
    inverse_low = (low_vectors/np.sqrt(low_energy)) @ low_vectors.conj().T
    high_root = local_high.positive_square_root
    transfer = high_root @ w @ inverse_low
    complete, _ = qr(u, mode='full', check_finite=False)
    q = complete[:, n:]
    partition = np.column_stack((u, q))
    app = u.conj().T @ parent.matrix_hartree @ u
    coupling = u.conj().T @ parent.matrix_hartree @ q
    bath = q.conj().T @ parent.matrix_hartree @ q
    nh, nb = len(local_high.matrix_hartree), q.shape[1]
    matrix = np.empty((nh+nb, nh+nb), dtype=np.result_type(parent.matrix_hartree, local_high.matrix_hartree, w))
    matrix[:nh, :nh] = local_high.matrix_hartree + (transfer @
                             (app-local_low.matrix_hartree)) @ transfer.conj().T
    matrix[:nh, nh:] = transfer @ coupling
    matrix[nh:, :nh] = matrix[:nh, nh:].conj().T
    matrix[nh:, nh:] = bath
    vertices = np.vstack((local_high.dipole_vertices_au + transfer @
                          (u.conj().T @ parent.dipole_vertices_au-local_low.dipole_vertices_au),
                          q.conj().T @ parent.dipole_vertices_au))
    model = TDAResponseModel((matrix+matrix.conj().T)*.5, vertices)
    partition.setflags(write=False)
    return ExpandedTDAEmbedding(model, partition)


def coupled_tda_response_embedding(parent, local_high, local_to_parent, local_to_high):
    """Replace the embedded local block of the parent, not an isolated low model.

    The low local operator and its vertices are projected from the complete
    parent response. Therefore no isolated-fragment boundary correction enters
    the replacement. Coupling to the orthogonal environment is transferred in
    energy-normalized coordinates. The complete high-level space is retained.
    This remains a frozen-orbital response model, not an embedded ground SCF.
    """
    embedded_low = project_tda_response(parent, local_to_parent)
    return normalized_tda_response_embedding(parent, embedded_low, local_high,
                                              local_to_parent, local_to_high)


def polar_response_isometry(overlap, *, relative_rank_tolerance=1e-10):
    """Strict full-local-rank polar factor of an explicit transition overlap."""
    matrix=_numeric_array(overlap,2,'transition overlap')
    if not matrix.shape[1] or matrix.shape[0]<matrix.shape[1]:
        raise ValueError('parent response space is smaller than the local space')
    left,singular,right=svd(matrix,full_matrices=False,check_finite=False,lapack_driver='gesdd')
    if singular[0]<=0 or singular[-1]<=singular[0]*relative_rank_tolerance:
        raise ValueError('common response overlap loses rank')
    return TransitionIsometry(left@right,singular[::-1])


def common_response_subspace(overlap, *, relative_rank_tolerance=1e-8):
    """Find the common directions represented by a selected parent response.

    Return its parent isometry and the corresponding rotation of the local
    configuration basis. Unrepresented local directions are excluded only
    from the coupling map; all high-level states remain in the coupled model.
    No discarded direction is assigned an inverse or an artificial norm.
    """
    matrix=_numeric_array(overlap,2,'transition overlap')
    if not min(matrix.shape) or not 0<relative_rank_tolerance<1:
        raise ValueError('nonempty overlap and a relative rank tolerance are required')
    left,singular,right=svd(matrix,full_matrices=False,check_finite=False,lapack_driver='gesdd')
    rank=int(np.count_nonzero(singular>singular[0]*relative_rank_tolerance)) if singular[0]>0 else 0
    if not rank:raise ValueError('parent and local response have no common directions')
    rotation=right[:rank].conj().T.copy();rotation.setflags(write=False)
    return TransitionIsometry(left[:,:rank],singular[:rank][::-1]),rotation


def paired_response_subspaces(parent_overlap, high_overlap, *, relative_rank_tolerance=1e-8):
    """Qualify shared transfer directions in both selected response spaces.

    Resolve the parent overlap first, then the high overlap inside that local
    span. Rebuild both polar maps in the same resulting local coordinates.
    Only unsupported coupling directions are removed; the parent environment
    and the complete high operator retain all their states and intensities.
    """
    parent=_numeric_array(parent_overlap,2,'parent overlap')
    high=_numeric_array(high_overlap,2,'high overlap')
    if parent.shape[1]!=high.shape[1]:raise ValueError('both overlaps require the same local configuration basis')
    _,rotation=common_response_subspace(parent,relative_rank_tolerance=relative_rank_tolerance)
    _,values,high_rotation=svd(high@rotation,full_matrices=False,check_finite=False,lapack_driver='gesdd')
    # The singular values, not the number of rows, set the shared rank.
    rank=int(np.count_nonzero(values>values[0]*relative_rank_tolerance)) if len(values) and values[0]>0 else 0
    if not rank:raise ValueError('no common response directions survive both overlaps')
    local_rotation=rotation@high_rotation[:rank].conj().T
    return (polar_response_isometry(parent@local_rotation,relative_rank_tolerance=relative_rank_tolerance),
            polar_response_isometry(high@local_rotation,relative_rank_tolerance=relative_rank_tolerance),local_rotation)


@dataclass(frozen=True)
class ResponseTransferMap:
    """Physical, contractive transition overlaps without polar normalization.

    Weak or zero overlaps retain their actual weights. They are never promoted
    to unit-strength couplings. A valid overlap between orthonormal spaces is
    contractive; a larger singular value signals inconsistent basis metrics.
    """
    matrix: np.ndarray

    def __post_init__(self):
        matrix=_numeric_array(self.matrix,2,'response transfer overlap')
        if not min(matrix.shape):raise ValueError('response overlap must be nonempty')
        values=svd(matrix,compute_uv=False,check_finite=False)
        if values[0]>1+2e-7:raise ValueError(f'response overlap is not contractive: {values[0]:.10g}')
        object.__setattr__(self,'matrix',matrix)
        object.__setattr__(self,'overlap_singular_values',values[::-1])
