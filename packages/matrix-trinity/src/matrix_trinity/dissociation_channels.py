"""Use existing contracted internal states as fixed dissociation channels.

All energies are hartree. The full internal Hamiltonian and dipole source
must already use the same physical measure, coordinate frame and effective
operator convention. This module performs no internal-state calculation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from .vibronic_contracted_basis import ContractedModeProduct


@dataclass(frozen=True)
class ContractedDissociationChannels:
    contraction: ContractedModeProduct
    hamiltonian_provider: object
    source_provider: object
    asymptotic_hamiltonian: object
    thresholds: np.ndarray
    asymptotic_rotation: np.ndarray
    coordinate_id: str

    def potential_matrix(self, radii):
        """Project complete operators, then apply one constant asymptotic rotation."""
        r = _radii(radii)
        u = self.asymptotic_rotation
        base = np.diag(self.thresholds)
        return _real(np.array([base + u.T @ self.contraction.project_matrix(
            self.hamiltonian_provider(float(x))-self.asymptotic_hamiltonian) @ u
            for x in r]), 'contracted Hamiltonian')

    def source(self, radii):
        r = _radii(radii)
        values = []
        for x in r:
            raw = _real(self.source_provider(float(x)), 'full-product source')
            if (raw.ndim != 2 or raw.shape[0] != self.contraction.full_size
                    or raw.shape[1] < 1 or not np.all(np.isfinite(raw))):
                raise ValueError('Finite real full-product source columns required')
            values.append(self.asymptotic_rotation.T @ self.contraction.project(raw))
        if len({a.shape for a in values}) != 1:
            raise ValueError('The number of transition operators must be constant along R')
        return _real(np.array(values), 'contracted source')


def _real(value, name):
    a = np.asarray(value)
    if not np.all(np.isfinite(a)):
        raise ValueError(name + ' must be finite')
    if np.iscomplexobj(a):
        if np.max(abs(a.imag),initial=0) > 1e-12*max(1.,np.max(abs(a),initial=0)):
            raise ValueError(name + ' requires a real representation for this radial solver')
        a = a.real
    return a


def _radii(radii):
    r = np.asarray(radii, dtype=float)
    if r.ndim != 1 or not len(r) or not np.all(np.isfinite(r)):
        raise ValueError('A finite nonempty radial vector is required')
    return r


def contracted_dissociation_channels(contraction, hamiltonian_provider,
                                      source_provider, *, asymptotic_hamiltonian,
                                      coordinate_id):
    """Prepare channels from the resident internal-state contraction.

    Providers act on the ORIGINAL full product rows expected by the existing
    projector. Off-diagonal internal couplings are kept. The transformation
    diagonalizes only the asymptotic operator, once; it does not introduce
    radius-dependent channel functions or omit their derivative connections.
    Perturbatively dressed mechanics and optical operators must be supplied
    consistently by their established owner before this projection.
    """
    if (not isinstance(contraction, ContractedModeProduct)
            or not callable(hamiltonian_provider) or not callable(source_provider)
            or not isinstance(coordinate_id, str) or not coordinate_id.strip()):
        raise ValueError('Existing contraction, two operator providers and coordinate identity required')
    projected = contraction.project_matrix(asymptotic_hamiltonian)
    if np.iscomplexobj(projected) and np.max(abs(projected.imag)) > 1e-12:
        raise ValueError('The radial continuum currently requires real asymptotic channels')
    thresholds, rotation = eigh(projected.real)
    # The real radial backend requires a real internal representation as well.
    if np.iscomplexobj(contraction.core_vectors) and np.max(abs(contraction.core_vectors.imag)) > 1e-12:
        raise ValueError('Real internal states are required by this radial backend')
    thresholds.setflags(write=False); rotation.setflags(write=False)
    return ContractedDissociationChannels(contraction, hamiltonian_provider,
        source_provider, asymptotic_hamiltonian.copy(), thresholds, rotation, coordinate_id)
