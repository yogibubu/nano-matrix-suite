"""Reference-partition SCC for the common-state MC occupation law.

The molecular mixing coefficient remains one scalar, shared by every state.
A fixed Hermitian counterterm restores the specified disconnected-fragment
limit. Fragment reference coefficients are common to each induced marginal
ensemble, never adjusted to individual energies. This is not a partition-free
universal functional or a qualified electronic multistate implementation.
"""
from dataclasses import dataclass

import numpy as np

SCALE = .67
POWER = 6


def mixing(descriptor):
    value = float(descriptor)
    if not np.isfinite(value) or value < 0:
        raise ValueError('The occupation index must be finite and nonnegative.')
    return .20+.10*min(1., (value/SCALE)**POWER)


def minimal_cas_scale(nalpha, nbeta, orbitals):
    """Kinematic bound in a specified minimal CAS, not an active-space selector."""
    if any(int(v) != v for v in [nalpha, nbeta, orbitals]):
        raise ValueError('A fixed-particle-number CAS requires integer counts.')
    if orbitals < 1 or not 0 <= nalpha <= orbitals or not 0 <= nbeta <= orbitals:
        raise ValueError('Invalid electron/orbital counts.')
    return .5*(nalpha+nbeta-(nalpha*nalpha+nbeta*nbeta)/orbitals)


def hermitian(matrix, dimension=None):
    array = np.asarray(matrix, dtype=complex)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError('A square operator is required.')
    if dimension is not None and array.shape != (dimension, dimension):
        raise ValueError('State-space dimensions differ.')
    if not np.all(np.isfinite(array)):
        raise ValueError('Nonfinite operator.')
    if not np.allclose(array, array.conj().T, rtol=0, atol=1e-10):
        raise ValueError('Operator is not Hermitian.')
    return array


@dataclass
class FragmentReference:
    name: str
    state_indices: np.ndarray
    base_operator: np.ndarray
    response_operator: np.ndarray

    def __post_init__(self):
        self.state_indices = np.asarray(self.state_indices, dtype=float)
        if self.state_indices.ndim != 1 or not len(self.state_indices):
            raise ValueError('An index for every retained fragment state is required.')
        if not np.all(np.isfinite(self.state_indices)) or np.any(self.state_indices < 0):
            raise ValueError('Invalid state indices.')
        self.base_operator = hermitian(self.base_operator, len(self.state_indices))
        self.response_operator = hermitian(self.response_operator, len(self.state_indices))


def embed(operator, position, dimensions):
    result = np.ones((1, 1), dtype=complex)
    for i, size in enumerate(dimensions):
        result = np.kron(result, operator if i == position else np.eye(size))
    return result


@dataclass
class SCCReference:
    dimensions: tuple
    joint_weights: np.ndarray
    fragment_descriptors: tuple
    fragment_coefficients: tuple
    reference_descriptor: float
    reference_coefficient: float
    base_operator: np.ndarray
    response_operator: np.ndarray
    counterterm: np.ndarray
    target_operator: np.ndarray

    def apply(self, base_operator, response_operator, ensemble_descriptor):
        """Apply one molecular coefficient plus the frozen reference counterterm.

        Operators must be transported into the same basis as the counterterm.
        The descriptor belongs to the declared physical ensemble. Rotating a
        representation must not silently redefine that ensemble's pure states.
        """
        n = self.counterterm.shape[0]
        base = hermitian(base_operator, n)
        response = hermitian(response_operator, n)
        b = mixing(ensemble_descriptor)
        return base+b*response+self.counterterm, b

    def in_basis(self, unitary):
        """Covariant representation change for an already fixed ensemble."""
        q = np.asarray(unitary, dtype=complex)
        n = self.counterterm.shape[0]
        if q.shape != (n, n) or not np.allclose(q.conj().T@q, np.eye(n), rtol=0, atol=1e-10):
            raise ValueError('A unitary state-basis transformation is required.')
        from dataclasses import replace
        return replace(self, base_operator=q.conj().T@self.base_operator@q,
                       response_operator=q.conj().T@self.response_operator@q,
                       counterterm=q.conj().T@self.counterterm@q,
                       target_operator=q.conj().T@self.target_operator@q)


def compile_reference(fragments, joint_weights=None):
    """Build SCC in a declared product space and fixed fragment charge sectors.

    Missing weights mean equal product-state weights. Supplied joint weights
    induce marginal ensembles automatically, including correlated selections.
    No division by a correlation-energy response is used.
    """
    fragments = tuple(fragments)
    if not fragments:
        raise ValueError('At least one fragment reference is required.')
    dims = tuple(len(f.state_indices) for f in fragments)
    w = np.ones(dims) if joint_weights is None else np.asarray(joint_weights, dtype=float)
    if w.shape != dims or not np.all(np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError('Invalid product-space ensemble weights.')
    w = w/w.sum()
    descriptors = []
    for i, fragment in enumerate(fragments):
        axes = tuple(j for j in range(len(dims)) if j != i)
        marginal = w.sum(axis=axes) if axes else w
        descriptors.append(float(marginal@fragment.state_indices))
    coefficients = tuple(mixing(d) for d in descriptors)
    total_d = sum(descriptors)
    total_b = mixing(total_d)
    size = int(np.prod(dims))
    base = np.zeros((size, size), dtype=complex)
    response = np.zeros_like(base); correction = np.zeros_like(base); target = np.zeros_like(base)
    for i, (f, b) in enumerate(zip(fragments, coefficients)):
        e0 = embed(f.base_operator, i, dims)
        r = embed(f.response_operator, i, dims)
        base += e0; response += r
        correction += (b-total_b)*r
        target += e0+b*r
    return SCCReference(dims, w, tuple(descriptors), coefficients, total_d, total_b,
                        base, response, hermitian(correction), hermitian(target))
