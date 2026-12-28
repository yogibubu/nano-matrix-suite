"""Explicit metric contract for regional ESALC-I/C Cartesian completion.

Global symmetry-adapted ESALC-C remains owned by ``cartesian_blocks``.  This
kernel supplies the complementary regional construction used by the MRCC
hybrid layer. It does not evaluate or linearize retained nonlinear internals;
their original provider continues to own values, B and curvature.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from matrix_numerics import select_rank_revealing_rows

EUCLIDEAN = "EUCLIDEAN"
MASS_WEIGHTED = "MASS_WEIGHTED"


def _frozen(array: np.ndarray) -> np.ndarray:
    result = np.array(array, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class HybridCartesianCompletion:
    """Frozen regional complement; covectors are rows, Cartesian axes columns.

    ``cartesian_b_rows`` maps physical Cartesian displacements to Cartesian
    block values. Its metric normalization is Bc M^-1 Bc.T = I for the mass
    metric and Bc Bc.T = I for the Euclidean metric. A unit of length therefore
    becomes length*sqrt(mass) in the former, length in the latter. Retained
    internal covectors are neither normalized nor mixed into one another.
    """

    reference_coordinates: np.ndarray
    cartesian_b_rows: np.ndarray
    retained_b_rows: np.ndarray
    region_atoms_one_based: tuple[int, ...]
    metric: str
    external_mode_count: int
    target_rank: int
    inverse_metric_diagonal: np.ndarray

    def cartesian_values(self, coordinates: np.ndarray) -> np.ndarray:
        current = np.asarray(coordinates, dtype=float)
        if current.shape != self.reference_coordinates.shape or not np.all(np.isfinite(current)):
            raise ValueError("hybrid Cartesian geometry must match the finite reference")
        return self.cartesian_b_rows @ (current-self.reference_coordinates).ravel()


def _append_direction(candidate: np.ndarray, basis: list[np.ndarray], tolerance: float) -> bool:
    vector = np.array(candidate, dtype=float, copy=True)
    initial = float(np.linalg.norm(vector))
    for _pass in range(2):
        for previous in basis:
            vector -= np.dot(vector, previous)*previous
    length = float(np.linalg.norm(vector))
    if length <= tolerance*max(initial, 1.):
        return False
    basis.append(vector/length)
    return True


def build_hybrid_cartesian_completion(
    reference_coordinates: np.ndarray,
    retained_b_rows: np.ndarray,
    *,
    region_atoms_one_based: Sequence[int],
    metric: str = MASS_WEIGHTED,
    masses: Sequence[float] | None = None,
    tolerance: float = 1.e-9,
) -> HybridCartesianCompletion:
    """Complete independent retained internals using a declared atom region.

    Coordinates may use bohr or angstrom, consistently with the host's B.
    Masses are positive physical atom masses in the host's declared units.
    No chemical-topology inference is performed here. The selected region
    must complete rank 3N-T; otherwise construction fails explicitly.
    Existing global SYCART and topology-transition defaults are unchanged.
    """
    xyz = np.asarray(reference_coordinates, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 or not np.all(np.isfinite(xyz)):
        raise ValueError("hybrid reference must be finite natoms-by-3, with at least two atoms")
    ncart = xyz.size
    retained = np.asarray(retained_b_rows, dtype=float)
    if retained.ndim != 2 or retained.shape[1] != ncart or not np.all(np.isfinite(retained)):
        raise ValueError("retained internal covectors must be finite rows-by-3N")
    threshold = float(tolerance)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("hybrid tolerance must be positive and finite")
    region = tuple(int(atom) for atom in region_atoms_one_based)
    if not region or len(set(region)) != len(region) or any(atom < 1 or atom > len(xyz) for atom in region):
        raise ValueError("hybrid region must contain distinct valid one-based atoms")
    policy = str(metric).strip().upper()
    if policy not in {EUCLIDEAN, MASS_WEIGHTED}:
        raise ValueError("hybrid metric must be EUCLIDEAN or MASS_WEIGHTED")
    if policy == MASS_WEIGHTED:
        if masses is None:
            raise ValueError("MASS_WEIGHTED completion requires explicit atom masses")
        atom_mass = np.asarray(masses, dtype=float)
        if atom_mass.shape != (len(xyz),) or np.any(atom_mass <= 0) or not np.all(np.isfinite(atom_mass)):
            raise ValueError("hybrid atom masses must be finite and positive")
    else:
        if masses is not None:
            raise ValueError("EUCLIDEAN completion does not consume masses; choose the metric explicitly")
        atom_mass = np.ones(len(xyz))
    root_mass = np.repeat(np.sqrt(atom_mass), 3)
    center = (atom_mass[:, None]*xyz).sum(axis=0)/atom_mass.sum()
    centered = xyz-center
    directions = []
    for axis in np.eye(3):
        directions.append(np.tile(axis, len(xyz))*root_mass)
    for axis in np.eye(3):
        directions.append(np.cross(axis, centered).ravel()*root_mass)
    normalized = np.asarray([
        vector/np.linalg.norm(vector) if np.linalg.norm(vector) > 1.e-10 else np.zeros(ncart)
        for vector in directions
    ])
    rigid = select_rank_revealing_rows(normalized, target_rank=6, tolerance=1.e-10)
    if rigid.rank not in {5, 6}:
        raise ValueError("hybrid rigid-motion rank must be five or six")
    target = ncart-rigid.rank
    projector = np.eye(ncart)-rigid.orthonormal_basis.T@rigid.orthonormal_basis
    basis: list[np.ndarray] = []
    for row in retained:
        whitened = row/root_mass
        projected = projector@whitened
        if np.linalg.norm(projected-whitened) > 1.e-7*max(np.linalg.norm(whitened), 1.e-12):
            raise ValueError("retained internal contains external rigid motion in the selected metric")
        if len(basis) == target or not _append_direction(projected, basis, threshold):
            raise ValueError("retained internals must be independent in the vibrational tangent")
    count_internal = len(basis)
    for atom in region:
        for axis in range(3):
            if len(basis) == target:
                break
            _append_direction(projector[:, 3*(atom-1)+axis], basis, threshold)
        if len(basis) == target:
            break
    if len(basis) != target:
        raise ValueError("hybrid atom region cannot complete rank 3N-T")
    complement = np.asarray(basis[count_internal:]).reshape(-1, ncart)
    cartesian = complement*root_mass
    residual = float(np.max(np.abs(complement@complement.T-np.eye(len(complement))), initial=0.))
    if residual > 1.e-8:
        raise ValueError("hybrid Cartesian complement lost metric orthonormality")
    return HybridCartesianCompletion(
        reference_coordinates=_frozen(xyz),
        cartesian_b_rows=_frozen(cartesian),
        retained_b_rows=_frozen(retained),
        region_atoms_one_based=region,
        metric=policy,
        external_mode_count=rigid.rank,
        target_rank=target,
        inverse_metric_diagonal=_frozen(1./root_mass**2),
    )
