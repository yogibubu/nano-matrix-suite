"""MOUSE singlet optical response with optional excitation/de-excitation coupling.

The A operator, orbital selection and physical dipole vertices come from the
existing occupation-weighted sTDA owner. The B operator uses the crossed form
of the same screened attractive interaction. This defines an explicit full
response extension of the empirical sTDA model; it is not TDDFT.
"""
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, eigh

from . import stda
from .ensemble_stda import ensemble_stda_matrix
from .response_embedding import (
    ResponseInstabilityError, TDAPoleResponse, TDAResponseModel, _real_array,
)
from .sf_tda import grimme_stda_atomic_hardnesses


@dataclass(frozen=True)
class FullOpticalResponseModel:
    """Real singlet A/B blocks in hartree and physical singlet dipole vertices.

    Vertices include sqrt(2). A-B and the transformed squared-frequency
    operator must be positive definite. Instabilities are reported unchanged.
    """
    a_hartree: np.ndarray
    b_hartree: np.ndarray
    dipole_vertices_au: np.ndarray

    def __post_init__(self):
        a = _real_array(self.a_hartree, 2, 'A operator')
        b = _real_array(self.b_hartree, 2, 'B operator')
        d = _real_array(self.dipole_vertices_au, 2, 'singlet dipole vertices')
        if not len(a) or a.shape != (len(a), len(a)) or b.shape != a.shape:
            raise ValueError('A and B must be nonempty square operators of equal size')
        if d.shape != (len(a), 3):
            raise ValueError('each configuration requires three dipole components')
        if any(not np.allclose(m, m.T, atol=1e-11, rtol=0) for m in (a, b)):
            raise ValueError('real singlet A and B operators must be symmetric')
        object.__setattr__(self, 'a_hartree', a)
        object.__setattr__(self, 'b_hartree', b)
        object.__setattr__(self, 'dipole_vertices_au', d)

    @cached_property
    def _positive_eigensystem(self):
        # Promote the already qualified fixed-reference benchmark reduction:
        # A-B=L L.T; L.T (A+B) L u = omega**2 u.
        try:
            lower = cholesky(self.a_hartree-self.b_hartree, lower=True)
        except np.linalg.LinAlgError as error:
            raise ResponseInstabilityError('full response A-B is not positive definite') from error
        squared = lower.T @ (self.a_hartree+self.b_hartree) @ lower
        squared = (squared+squared.T)*.5
        values, vectors = eigh(squared, check_finite=False, driver='evd')
        if values[0] <= 0:
            raise ResponseInstabilityError(
                f'full response minimum squared frequency {values[0]:.12g} hartree^2 is not positive')
        return lower, np.sqrt(values), vectors

    @cached_property
    def poles(self):
        lower, energy, vectors = self._positive_eigensystem
        # (X+Y)=L u/sqrt(omega), normalized by X.T X-Y.T Y=I.
        moments = (vectors.T @ (lower.T @ self.dipole_vertices_au))/np.sqrt(energy)[:, None]
        return TDAPoleResponse(energy, moments)

    def solve(self):
        return self.poles

    def shifted_inverse(self, shift):
        """Apply (H+shift I)^-1 for H=[[A,B],[-B,-A]].

        Reuse the qualified positive reduction, including restored checkpoints;
        no new diagonalization is required after restoration. This inverse may
        precondition a larger response without truncating its final equation.
        """
        from scipy.linalg import solve_triangular
        from scipy.sparse.linalg import LinearOperator
        if not np.isfinite(shift):
            raise ValueError('A finite complex response shift is required')
        lower, energy, vectors = self._positive_eigensystem
        n = len(energy)
        z = -complex(shift)
        denominator = energy**2-z*z
        if np.any(denominator == 0):
            raise ValueError('The shifted response inverse is singular')

        def multiply(matrix, value):
            # Keep checkpoint factors real: casting a large real matrix to
            # complex for each Krylov vector needlessly copies its full bytes.
            return matrix@value.real+1j*(matrix@value.imag)

        def triangular(matrix, value, *, lower):
            parts = solve_triangular(matrix, np.column_stack((value.real,value.imag)),
                                     lower=lower, check_finite=False)
            return parts[:,0]+1j*parts[:,1]

        def apply(value):
            value = np.asarray(value, complex).reshape(-1)
            if value.shape != (2*n,) or not np.isfinite(value).all():
                raise ValueError('Incompatible finite full-response vector')
            p, q = value[:n]+value[n:], value[:n]-value[n:]
            a = triangular(lower, p, lower=True)
            v = multiply(vectors, multiply(vectors.T,multiply(lower.T,q)+z*a)/denominator)
            s = multiply(lower,v)
            t = triangular(lower.T, a+z*v, lower=False)
            return np.r_[(s+t)*.5, (s-t)*.5]
        return LinearOperator((2*n, 2*n), matvec=apply, dtype=complex)

    def configuration_response(self, photon_energy_hartree, damping_hartree, *, dipole_scaling=None):
        """Induced singlet configuration amplitudes for three incident fields.

        Contract the result with physical operator vertices in this same
        configuration space. Pole weights act identically in every channel.
        """
        omega = _frequencies(photon_energy_hartree, damping_hartree)
        lower, energy, vectors = self._positive_eigensystem
        moments = self.poles.transition_dipoles_au
        weight = 1. if dipole_scaling is None else dipole_scaling.weights(energy)
        result = []
        for value in omega.ravel():
            z = value+1j*damping_hartree
            factors = 2*np.sqrt(energy)*weight/(energy**2-z*z)
            result.append(lower @ (vectors @ (factors[:, None]*moments)))
        return np.asarray(result).reshape(omega.shape+(len(energy), 3))

    def _operator_fingerprint(self):
        digest = hashlib.sha256()
        for array in (self.a_hartree, self.b_hartree, self.dipole_vertices_au):
            digest.update(str(array.shape).encode())
            digest.update(memoryview(array).cast('B'))
        return digest.hexdigest()

    def save_checkpoint(self, directory):
        """Save the positive response reduction with operator/content bindings."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        names = ('lower', 'energy', 'vectors')
        files = {}
        for name, array in zip(names, self._positive_eigensystem):
            path = directory/(name+'.npy')
            np.save(path, array, allow_pickle=False)
            files[name] = _file_fingerprint(path)
        record = dict(schema='matrix.gfn2.full_response_checkpoint.v1',
                      operator_sha256=self._operator_fingerprint(), files=files)
        (directory/'checkpoint.json').write_text(json.dumps(record, indent=2)+'\n')

    def restore_checkpoint(self, directory):
        """Restore only a content-identical response; perform no eigensolve."""
        directory = Path(directory)
        record = json.loads((directory/'checkpoint.json').read_text())
        if (record.get('schema') != 'matrix.gfn2.full_response_checkpoint.v1'
                or record.get('operator_sha256') != self._operator_fingerprint()):
            raise ValueError('Response checkpoint belongs to a different operator')
        arrays = []
        for name in ('lower', 'energy', 'vectors'):
            path = directory/(name+'.npy')
            if _file_fingerprint(path) != record['files'][name]:
                raise ValueError('Response checkpoint array has changed')
            arrays.append(np.load(path, mmap_mode='r', allow_pickle=False))
        lower, energy, vectors = arrays
        n = len(self.a_hartree)
        if (lower.shape != (n, n) or vectors.shape != (n, n)
                or energy.shape != (n,) or np.any(energy <= 0)):
            raise ValueError('Response checkpoint has incompatible positive roots')
        self.__dict__['_positive_eigensystem'] = tuple(arrays)


def _file_fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _frequencies(energy, damping):
    omega = np.asarray(energy, dtype=float)
    if (not omega.size or not np.isfinite(omega).all() or np.any(omega < 0)
            or not np.isfinite(damping) or damping <= 0):
        raise ValueError('Require nonnegative photon energies and positive finite damping')
    return omega


def _deexcitation_operator(state, selected, attraction_multiplier, repulsion_multiplier):
    """Cross the existing attractive kernel on the identical selected space."""
    io, va = selected.occupied_orbitals, selected.virtual_orbitals
    occ, virt = np.unique(io), np.unique(va)
    oi, vi = np.searchsorted(occ, io), np.searchsorted(virt, va)
    lowdin = stda._lowdin_coefficients(state)
    natom = len(state.atomic_numbers)
    q = np.empty((len(occ), len(virt), natom))
    for atom in range(natom):
        block = lowdin[state.ao_atom == atom]
        q[:, :, atom] = block[:, occ].T @ block[:, virt]
    hardness = grimme_stda_atomic_hardnesses()[state.atomic_numbers-1]
    average = .5*(hardness[:, None]+hardness[None, :])
    distance = np.linalg.norm(state.coordinates_bohr[:, None]-state.coordinates_bohr[None, :], axis=2)
    gj = (distance**4+(.5*average)**-4)**(-.25)*attraction_multiplier
    gk = (distance**2+average**-2)**(-.5)
    weights = selected.occupation_weights
    qia = q[oi, vi]*weights[:, None]
    b = 2*repulsion_multiplier*((qia @ gk) @ qia.T)
    # Row chunks bound the crossed-population workspace; all contractions use BLAS.
    for start in range(0, len(io), 64):
        stop = min(start+64, len(io))
        qib = q[oi[start:stop, None], vi[None, :]]
        qja = q[oi[None, :], vi[start:stop, None]]
        crossed = np.sum((qib @ gj)*qja, axis=-1)
        b[start:stop] -= crossed*weights[start:stop, None]*weights[None, :]
    return b


@dataclass(frozen=True)
class MolecularOpticalResponse:
    """One fixed orbital reference, selected operator and shared optical poles."""
    approximation: str
    model: TDAResponseModel | FullOpticalResponseModel
    selection: object
    dipole_scaling: object = None

    @cached_property
    def poles(self):
        raw = self.model.solve()
        return raw if self.dipole_scaling is None else self.dipole_scaling.apply(raw)

    def polarizability(self, photon_energy_hartree, damping_hartree):
        return self.poles.polarizability(photon_energy_hartree, damping_hartree)

    def configuration_response(self, photon_energy_hartree, damping_hartree):
        """Density-response amplitudes with the same calibrated optical poles."""
        if isinstance(self.model, FullOpticalResponseModel):
            return self.model.configuration_response(photon_energy_hartree,
                damping_hartree, dipole_scaling=self.dipole_scaling)
        omega = _frequencies(photon_energy_hartree, damping_hartree)
        energy, vectors = self.model._positive_eigensystem
        moments = vectors.T @ self.model.dipole_vertices_au
        weight = 1. if self.dipole_scaling is None else self.dipole_scaling.weights(energy)
        result = []
        for value in omega.ravel():
            z = value+1j*damping_hartree
            factors = 2*energy*weight/(energy**2-z*z)
            result.append(vectors @ (factors[:, None]*moments))
        return np.asarray(result).reshape(omega.shape+(len(energy), 3))

    def gaussian_tensor(self, photon_energy_hartree, sigma_hartree):
        return self.poles.gaussian_tensor(photon_energy_hartree, sigma_hartree)


def molecular_optical_response(state, *, approximation='tda',
                               attraction_multiplier=1., repulsion_multiplier=1.,
                               spectral_range_ev=18., perturbative_threshold_hartree=1e-4,
                               occupation_tolerance=1e-8, maximum_gap_ev=None,
                               dipole_scaling=None):
    """Build MOUSE TDA/full response from retained orbitals, without an SCF.

    Both modes use the same sTDA A block and selected configurations. Optical
    residue scaling is optional, explicit and shared by absorption and alpha.
    No ground-state parameters, poles, damping or line strengths are adjusted.
    """
    if approximation not in ('tda', 'full'):
        raise ValueError("approximation must be 'tda' or 'full'")
    if state.reference_kind != 'restricted-closed-shell':
        raise ValueError('optical response requires a restricted closed-shell reference')
    selected = ensemble_stda_matrix(
        state, attraction_multiplier=attraction_multiplier,
        repulsion_multiplier=repulsion_multiplier, spectral_range_ev=spectral_range_ev,
        perturbative_threshold_hartree=perturbative_threshold_hartree,
        occupation_tolerance=occupation_tolerance, maximum_gap_ev=maximum_gap_ev)
    if approximation == 'tda':
        model = TDAResponseModel(selected.matrix_hartree, selected.dipole_vertices_au)
    else:
        b = _deexcitation_operator(state, selected, attraction_multiplier, repulsion_multiplier)
        model = FullOpticalResponseModel(selected.matrix_hartree, b, selected.dipole_vertices_au)
    return MolecularOpticalResponse(approximation, model, selected, dipole_scaling)
