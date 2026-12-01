"""Symmetry-invariant quadrupolar shapes for the VRC candidate family."""

from dataclasses import replace

import numpy as np


def angular_shape_directions(fragments, fragment_atoms, symmetry_operations):
    """Orthonormal traceless tensors in the invariant two-fragment space."""
    by_atoms = {frozenset(atoms): i for i, atoms in enumerate(fragment_atoms)}
    masses = {atom: mass for atoms, fragment in zip(fragment_atoms, fragments, strict=True)
              for atom, mass in zip(atoms, fragment.masses_amu, strict=True)}
    operations = []
    for operation in symmetry_operations:
        perm = operation.permutation
        if any(abs(mass - masses[perm[atom-1]]) > 1.e-8 for atom, mass in masses.items()):
            continue
        mapped = tuple(by_atoms.get(frozenset(perm[a-1] for a in atoms)) for atoms in fragment_atoms)
        if None not in mapped:
            operations.append((mapped, np.asarray(operation.rotation)))

    components = [np.diag([1., -1., 0.])/np.sqrt(2),
                  np.diag([1., 1., -2.])/np.sqrt(6)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        matrix = np.zeros((3, 3))
        matrix[i, j] = matrix[j, i] = 1/np.sqrt(2)
        components.append(matrix)

    projected = []
    for owner, fragment in enumerate(fragments):
        _, values, axes = np.linalg.svd(fragment.coordinates_angstrom, full_matrices=True)
        rank = np.count_nonzero(values > 1.e-8)
        if rank == 0:
            continue
        matrices = (np.sqrt(1.5)*(np.outer(axes[0], axes[0])-np.eye(3)/3),) if rank == 1 else components
        for matrix in matrices:
            pair = np.zeros((2, 3, 3))
            if operations:
                for mapped, rotation in operations:
                    pair[mapped[owner]] += rotation.T @ matrix @ rotation / len(operations)
            else:
                pair[owner] = matrix
            projected.append(pair.ravel())
    if not projected:
        return np.empty((0, 2, 3, 3))
    # Gram-Schmidt in a fixed order retains the physical direction ordering.
    directions = []
    for vector in projected:
        for earlier in directions:
            vector = vector - (vector @ earlier) * earlier
        norm = np.linalg.norm(vector)
        if norm > 1.e-8:
            directions.append(vector/norm)
    return np.asarray(directions).reshape(-1, 2, 3, 3)


def angular_shape_candidates(surfaces, metadata, directions, amplitudes, *, support=None):
    """Extend complete surfaces with a finite quadrupolar trial family.

    The same distortion is shared by all facets, so symmetry-related facets
    remain equivalent. Each trial inherits the original domain and parent
    contact mapping. The resolved owner selects minima at each (E,J).
    """
    amplitudes = tuple(float(value) for value in amplitudes)
    if not amplitudes or any(not np.isfinite(value) or value <= 0 for value in amplitudes):
        raise ValueError('positive finite angular shape amplitudes required')
    parents = (None,) * len(surfaces) if metadata is None else metadata
    candidates, owners, descriptions = list(surfaces), list(parents), [None] * len(surfaces)
    for index, (facets, owner) in enumerate(zip(surfaces, parents, strict=True)):
        for direction, pair in enumerate(directions):
            for amplitude in amplitudes:
                for coefficient in (-amplitude, amplitude):
                    a, b = [tuple(map(tuple, coefficient*matrix)) if np.any(matrix) else ()
                            for matrix in pair]
                    trial = tuple(replace(f, shape_a=a, shape_b=b) for f in facets)
                    if support is not None and not support(trial):
                        continue
                    candidates.append(trial)
                    owners.append(owner)
                    descriptions.append(dict(parent=index, direction=direction, coefficient=coefficient))
    return tuple(candidates), tuple(owners), descriptions
