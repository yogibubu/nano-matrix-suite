"""Constant-cost dipoles for rigid-fragment pose sampling."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from matrix_chem.geometry_alignment import rotation_matrix_from_vector


@dataclass(frozen=True)
class RigidFragmentDipoleCache:
    """Precomputed fragment charges/dipoles for Onsager evaluations.

    The atomic sum is performed once.  During GA moves only one 3x3 rotation
    and one charge-times-translation update per rigid fragment are needed;
    atomic coordinates are never revisited.
    """

    charges: tuple[float, ...]
    intrinsic_dipole_e_angstrom: np.ndarray
    net_charge_e: float

    @classmethod
    def from_fragment(cls, coordinates_angstrom: np.ndarray, charges_e: np.ndarray) -> "RigidFragmentDipoleCache":
        xyz = np.asarray(coordinates_angstrom, dtype=float)
        q = np.asarray(charges_e, dtype=float)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or q.shape != (len(xyz),):
            raise ValueError("coordinates and charges have incompatible shapes")
        origin = np.average(xyz, axis=0, weights=np.maximum(np.abs(q), 1.0))
        return cls(tuple(float(x) for x in q), (xyz - origin).T @ q, float(np.sum(q)))

    def moved_dipole(self, rotation_vector: np.ndarray, translation_angstrom: np.ndarray) -> np.ndarray:
        rotation = rotation_matrix_from_vector(np.asarray(rotation_vector, dtype=float))
        translation = np.asarray(translation_angstrom, dtype=float)
        if translation.shape != (3,):
            raise ValueError("translation must have shape (3,)")
        return rotation @ self.intrinsic_dipole_e_angstrom + self.net_charge_e * translation


def rigid_pose_dipole(
    fragments: tuple[RigidFragmentDipoleCache, ...],
    translations_angstrom: np.ndarray,
    rotation_vectors: np.ndarray,
) -> np.ndarray:
    """Return the total dipole for one pose in fragment units."""
    translations = np.asarray(translations_angstrom, dtype=float)
    rotations = np.asarray(rotation_vectors, dtype=float)
    if translations.shape != (len(fragments), 3) or rotations.shape != (len(fragments), 3):
        raise ValueError("pose arrays do not match fragment count")
    total = np.zeros(3, dtype=float)
    for fragment, translation, rotation in zip(fragments, translations, rotations, strict=True):
        total += fragment.moved_dipole(rotation, translation)
    return total
