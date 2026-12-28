"""APOC electronic perturbed-matrix method in a fixed retained state space.

Backend-independent owner of the projected charge-field PMM previously exposed
by MATRIX-GFN2. It operates on excitation-energy matrices: the TDA hole term
already subtracts the frozen-orbital ground-state response. This is the atomic
Mulliken potential projection, not exact distributed AO Coulomb integration and
not a relaxed TD-DFT response. Native backends provide full, normalized states.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


def _readonly(value, *, dtype=float):
    if np.iscomplexobj(value):
        raise ValueError("real spin-free PMM arrays required")
    a = np.asarray(value, dtype=dtype)
    if not np.all(np.isfinite(a)):
        raise ValueError("finite PMM arrays required")
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class ProjectedChargeTDAReference:
    """Frozen TDA root space for repeated external-charge configurations.

    The stored operators are the derivative of the retained-root Hamiltonian
    with respect to the electrostatic potential at every QM atom.  Thus a new
    solvent frame never rebuilds the AO integrals, SCF, or TDA kernel.  The
    approximation is explicit: the QM geometry, orbitals, configuration space,
    and retained TDA roots belong to one immutable electronic reference.
    In the common-reference protocol this is the isolated/PCM solute,
    independently of structural clusters and their accurate energy anchors.
    """

    coordinates_bohr: np.ndarray
    point_charges_electron: np.ndarray
    reference_point_coordinates_bohr: np.ndarray
    reference_atomic_potential_hartree_per_electron: np.ndarray
    excitation_energies_hartree: np.ndarray
    atomic_root_operators: np.ndarray

    def __post_init__(self) -> None:
        coordinates = _readonly(self.coordinates_bohr)
        charges = _readonly(self.point_charges_electron)
        points = _readonly(self.reference_point_coordinates_bohr)
        potential = _readonly(self.reference_atomic_potential_hartree_per_electron)
        energies = _readonly(self.excitation_energies_hartree)
        operators = _readonly(self.atomic_root_operators)
        natoms = len(coordinates)
        roots = len(energies)
        if coordinates.ndim != 2 or coordinates.shape[1:] != (3,):
            raise ValueError("projected-charge QM coordinates must have shape natom x 3")
        if charges.ndim != 1 or points.shape != (len(charges), 3):
            raise ValueError("projected-charge values and coordinates differ")
        if potential.shape != (natoms,):
            raise ValueError("reference atomic potential has the wrong dimension")
        if energies.ndim != 1 or not roots:
            raise ValueError("projected-charge TDA space cannot be empty")
        if operators.shape != (natoms, roots, roots):
            raise ValueError("atomic root operators have incompatible dimensions")
        if not np.allclose(
            operators, operators.swapaxes(-1, -2), atol=2.0e-12, rtol=0.0
        ):
            raise ValueError("atomic root operators must be symmetric")
        object.__setattr__(self, "coordinates_bohr", coordinates)
        object.__setattr__(self, "point_charges_electron", charges)
        object.__setattr__(self, "reference_point_coordinates_bohr", points)
        object.__setattr__(
            self, "reference_atomic_potential_hartree_per_electron", potential
        )
        object.__setattr__(self, "excitation_energies_hartree", energies)
        object.__setattr__(self, "atomic_root_operators", operators)


@dataclass(frozen=True)
class ProjectedChargeTDAResult:
    excitation_energies_hartree: np.ndarray
    eigenvectors: np.ndarray
    point_charge_gradients_hartree_per_bohr: np.ndarray
    atomic_potential_change_hartree_per_electron: np.ndarray

    def __post_init__(self) -> None:
        for name in (
            "excitation_energies_hartree",
            "eigenvectors",
            "point_charge_gradients_hartree_per_bohr",
            "atomic_potential_change_hartree_per_electron",
        ):
            object.__setattr__(self, name, _readonly(getattr(self, name)))


def _atomic_point_charge_potential(
    coordinates_bohr: np.ndarray,
    point_coordinates_bohr: np.ndarray,
    point_charges_electron: np.ndarray,
    *,
    derivatives: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    displacement = coordinates_bohr[:, None, :] - point_coordinates_bohr[None, :, :]
    distance = np.linalg.norm(displacement, axis=2)
    if not np.all(np.isfinite(displacement)) or not np.all(np.isfinite(point_charges_electron)):
        raise ValueError("finite external charges and coordinates required")
    if np.any(distance < 1.0e-8):
        raise ValueError("point charge coincides with a QM atom")
    inverse = 1.0 / distance
    potential = inverse @ point_charges_electron
    if not derivatives:
        return potential, None
    point_derivative = (
        point_charges_electron[None, :, None]
        * displacement
        / distance[:, :, None] ** 3
    ).transpose(1, 0, 2)
    return potential, point_derivative


def evaluate_projected_charge_tda(
    reference: ProjectedChargeTDAReference,
    point_charge_coordinates_bohr: np.ndarray,
    *,
    point_charges_electron: np.ndarray | None = None,
    allow_variable_external_count: bool = False,
) -> ProjectedChargeTDAResult:
    """Rediagonalize the retained TDA space for one solvent-charge frame.

    Returned gradients are derivatives with respect to the point-charge
    coordinates.  The QM nuclei are fixed by this post-MD protocol; their
    relaxed nuclear derivatives belong to the selected electronic backend.
    """

    points = np.asarray(point_charge_coordinates_bohr, dtype=float)
    charges = np.asarray(
        reference.point_charges_electron
        if point_charges_electron is None
        else point_charges_electron,
        dtype=float,
    )
    if (charges.ndim != 1 or points.shape != (len(charges), 3)
            or (not allow_variable_external_count
                and charges.shape != reference.point_charges_electron.shape)):
        raise ValueError("frame point-charge set differs from its reference")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(charges)):
        raise ValueError("finite external charges and coordinates required")
    if allow_variable_external_count and not np.isclose(
            charges.sum(), reference.point_charges_electron.sum(), atol=1e-10, rtol=0):
        raise ValueError("external total charge differs from its reference")
    potential, point_derivative = _atomic_point_charge_potential(
        reference.coordinates_bohr, points, charges, derivatives=True
    )
    delta_potential = potential - reference.reference_atomic_potential_hartree_per_electron
    hamiltonian = np.diag(reference.excitation_energies_hartree) + np.einsum(
        "a,aij->ij", delta_potential, reference.atomic_root_operators, optimize=True
    )
    energies, vectors = np.linalg.eigh(hamiltonian)
    derivative = np.einsum(
        "pax,aij->pxij", point_derivative, reference.atomic_root_operators, optimize=True
    )
    gradients = np.einsum(
        "ir,pxij,jr->rpx", vectors, derivative, vectors, optimize=True
    )
    return ProjectedChargeTDAResult(energies, vectors, gradients, delta_potential)


# Stable backend-independent public names; legacy GFN2 names remain aliases.
ElectronicPMMReference = ProjectedChargeTDAReference
ElectronicPMMResult = ProjectedChargeTDAResult
evaluate_electronic_pmm = evaluate_projected_charge_tda


def tda_atomic_potential_operators(coefficients, overlap, amplitudes,
                                   occupied, virtual, ao_atom):
    """Project atomic Mulliken potential operators without a configuration square.

    ``amplitudes`` are normalized *spatial singlet* coefficients (root, config).
    Full signed amplitudes are mandatory. The particle-minus-hole contraction
    gives the excitation response relative to the frozen SCF ground state.
    """
    c, s, x = (np.asarray(a, float) for a in (coefficients, overlap, amplitudes))
    oi, va, atom = (np.asarray(a, int) for a in (occupied, virtual, ao_atom))
    if (c.ndim != 2 or s.shape != (len(c), len(c)) or x.ndim != 2
            or oi.shape != va.shape or oi.shape != (x.shape[1],)
            or atom.shape != (len(c),) or np.any(atom < 0)
            or not all(np.isfinite(a).all() for a in (c, s, x))
            or np.any(oi < 0) or np.any(va < 0)
            or np.any(oi >= c.shape[1]) or np.any(va >= c.shape[1])):
        raise ValueError("incompatible TDA orbitals, configurations or AO atom map")
    if np.intersect1d(oi, va).size or len(set(zip(oi, va))) != len(oi):
        raise ValueError("disjoint occupied/virtual orbitals and unique configurations required")
    used_o, io = np.unique(oi, return_inverse=True)
    used_v, iv = np.unique(va, return_inverse=True)
    if not np.allclose(x @ x.T, np.eye(len(x)), atol=1e-8, rtol=0):
        raise ValueError("complete normalized orthogonal TDA roots required")
    t = np.zeros((len(x), len(used_o), len(used_v)))
    t[:, io, iv] = x
    particle = np.einsum('ma,ria->rmi', c[:, used_v], t, optimize=True)
    hole = np.einsum('mi,ria->rma', c[:, used_o], t, optimize=True)
    sp = np.einsum('mn,rni->rmi', s, particle, optimize=True)
    sh = np.einsum('mn,rna->rma', s, hole, optimize=True)
    operators = np.empty((int(atom.max())+1, len(x), len(x)))
    for a in range(len(operators)):
        mask = atom == a
        value = (np.einsum('rmi,smi->rs', hole[:, mask], sh[:, mask])
                 - np.einsum('rmi,smi->rs', particle[:, mask], sp[:, mask]))
        operators[a] = (value+value.T)/2
    if not np.allclose(operators.sum(axis=0), 0, atol=1e-7, rtol=0):
        raise ValueError("atomic excitation operators violate constant-potential invariance")
    return operators


def save_pmm_reference(path, reference, **extra):
    """Portable numeric artifact; never serialize a backend object or pickle."""
    names = ('coordinates_bohr', 'point_charges_electron',
             'reference_point_coordinates_bohr',
             'reference_atomic_potential_hartree_per_electron',
             'excitation_energies_hartree', 'atomic_root_operators')
    if set(extra).intersection(names):
        raise ValueError("extra fields cannot replace the PMM reference")
    np.savez_compressed(path, schema=np.array('matrix.apoc.electronic_pmm.v1'),
                        **{name: getattr(reference, name) for name in names}, **extra)


def load_pmm_reference(path):
    with np.load(Path(path), allow_pickle=False) as data:
        if str(data['schema']) != 'matrix.apoc.electronic_pmm.v1':
            raise ValueError("unsupported electronic PMM reference")
        return ElectronicPMMReference(**{name: data[name] for name in (
            'coordinates_bohr', 'point_charges_electron',
            'reference_point_coordinates_bohr',
            'reference_atomic_potential_hartree_per_electron',
            'excitation_energies_hartree', 'atomic_root_operators')})


def evaluate_pmm_ensemble(reference, frames_bohr, charges_electron):
    """Return sorted roots and signed eigenvectors; preserve every MD member.

    Different numbers of *external* sites are explicit, with unchanged total
    charge. The QM geometry, orbital/root basis and charge model remain fixed.
    No solvent coordinates or probabilities are averaged before evaluation.
    """
    charges = np.asarray(charges_electron, float)
    frames = np.asarray(frames_bohr, float)
    if (frames.ndim != 3 or frames.shape[1:] != (len(charges), 3)
            or not np.isfinite(frames).all() or not np.isfinite(charges).all()
            or not np.isclose(charges.sum(), reference.point_charges_electron.sum(),
                              atol=1e-10, rtol=0)):
        raise ValueError("finite MD charge frames with the reference total charge required")
    potentials = np.array([_atomic_point_charge_potential(
        reference.coordinates_bohr, frame, charges, derivatives=False)[0]
        for frame in frames])
    delta = potentials-reference.reference_atomic_potential_hartree_per_electron
    h = np.diag(reference.excitation_energies_hartree)[None]+np.einsum(
        'fa,aij->fij', delta, reference.atomic_root_operators, optimize=True)
    energies, vectors = np.linalg.eigh(h)
    return dict(excitation_energies_hartree=energies, eigenvectors=vectors,
                delta_atomic_potential_hartree_per_electron=delta)


def assign_pmm_roots(overlap):
    """One-to-one maximum-overlap state assignment, preserving APOC tie rules.

    Distinct row maxima already attain the global maximum. Ambiguous rows use
    APOC's established exact small-manifold assignment rather than a greedy fix.
    """
    from .state import _maximum_overlap_assignment
    score = np.abs(np.asarray(overlap))
    if score.ndim != 2 or score.shape[0] != score.shape[1] or not score.size or not np.isfinite(score).all():
        raise ValueError('finite square electronic-state overlap required')
    order = np.argmax(score, axis=1)
    if len(np.unique(order)) == len(order):
        return order
    if len(score) > 8:
        # A many-state PMM manifold needs a globally optimal polynomial-time
        # assignment. The legacy general matcher becomes greedy beyond 18.
        from scipy.optimize import linear_sum_assignment
        rows, columns = linear_sum_assignment(score, maximize=True)
        return columns[np.argsort(rows)]
    return np.array([j for _, j in sorted(_maximum_overlap_assignment(score))])


def tda_transition_overlaps(left, right, occupied_cross_overlap, virtual_cross_overlap):
    """Normalized real TDA transition-density fingerprints, without MO-index matching.

    This is the occupied/virtual-block contraction of APOC's existing full-MO
    fingerprint overlap, not a many-electron determinant overlap.
    """
    arrays = (left, right, occupied_cross_overlap, virtual_cross_overlap)
    if any(np.iscomplexobj(a) for a in arrays):
        raise ValueError('real spin-free TDA fingerprints required')
    l, r, so, sv = (np.asarray(a, float) for a in arrays)
    if (l.ndim != 3 or r.ndim != 3 or so.shape != (l.shape[1], r.shape[1])
            or sv.shape != (l.shape[2], r.shape[2])
            or not all(np.isfinite(a).all() for a in (l, r, so, sv))):
        raise ValueError('compatible occupied/virtual TDA fingerprint blocks required')
    norms = np.linalg.norm(l, axis=(1, 2))[:, None]*np.linalg.norm(r, axis=(1, 2))[None, :]
    if np.any(norms == 0):
        raise ValueError('nonzero TDA transition fingerprints required')
    transported = np.einsum('ij,ria,ab->rjb', so, l, sv, optimize=True)
    return np.einsum('rjb,sjb->rs', transported, r, optimize=True)/norms
