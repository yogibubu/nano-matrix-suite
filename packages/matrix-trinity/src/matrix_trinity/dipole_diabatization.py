"""Signed two-state transition-dipole quasidiabatization and local LVC fits.

Implements the dipole-overlap prescription used for indole (JCP 164, 174308,
2026), retaining transformations of both Hamiltonian and optical operators.
Couplings are energies, not Cartesian derivative-coupling vectors. No MD,
electronic point acquisition or experimental gap adjustment is performed here.
"""
from pathlib import Path
import hashlib
import itertools
import numpy as np


def _real(value, name):
    raw = np.asarray(value)
    if np.iscomplexobj(raw) and np.any(raw.imag != 0):
        raise ValueError(f"{name} requires real spin-free electronic states")
    result = np.asarray(raw.real, float)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def read_gaussian_transition_frame(path):
    """Read all ETran states from an SP FCHK; do not require a Hessian.

    ETran column zero is an absolute state energy. The SCF Energy, rather
    than Total Energy (which can refer to an excited target), is subtracted.
    Method/embedding qualification belongs to the acquisition manifest.
    """
    from matrix_gaussian.fchk import _read_fchk_blocks, BOHR_TO_ANGSTROM
    from matrix_gf.harmonic import CM_PER_HARTREE
    path = Path(path)
    blocks = _read_fchk_blocks(path)
    numbers = np.asarray(blocks["Atomic numbers"], int)
    n = len(numbers)
    masses = _real(blocks["Real atomic weights"], "isotope masses")
    if masses.shape == (3*n,) and np.all(masses[n:] == 0):
        masses = masses[:n]
    if masses.shape != (n,) or np.any(masses <= 0):
        raise ValueError("one positive isotope mass per atom is required")
    xyz = _real(blocks["Current cartesian coordinates"], "coordinates").reshape(n, 3)
    scalars = np.asarray(blocks["ETran scalars"], int)
    count = int(scalars[0])
    raw = _real(blocks["ETran state values"], "ETran states")
    if count < 2 or raw.size < 16*count or "SCF Energy" not in blocks:
        raise ValueError("a complete multistate ETran table and SCF reference energy are required")
    table = raw[:16*count].reshape(count, 16)
    gaps = (table[:, 0]-float(blocks["SCF Energy"]))*CM_PER_HARTREE
    if np.any(gaps <= 0):
        raise ValueError("ETran excitation energies must be positive")
    return dict(atomic_numbers=numbers, masses_amu=masses,
                coordinates_angstrom=xyz*BOHR_TO_ANGSTROM,
                excitation_energies_cm=gaps, transition_dipoles_au=table[:, 1:4].copy(),
                source_path=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                method_status="qualify against input/log and embedding manifest")


def align_transition_frame(frame, reference):
    """Reuse value-only mass Eckart alignment; rotate every state's dipole."""
    from matrix_smith.curvilinear_tunneling import mass_eckart_align
    if (not np.array_equal(frame["atomic_numbers"], reference["atomic_numbers"])
            or not np.array_equal(frame["masses_amu"], reference["masses_amu"])):
        raise ValueError("common atom order and isotope masses are required")
    xyz, rotation = mass_eckart_align(frame["coordinates_angstrom"],
        reference["coordinates_angstrom"], frame["masses_amu"], return_rotation=True)
    dipoles = _real(frame["transition_dipoles_au"], "transition dipoles")
    if dipoles.ndim != 2 or dipoles.shape[1] != 3:
        raise ValueError("all-state Cartesian transition dipoles are required")
    return dict(frame, coordinates_angstrom=xyz,
                transition_dipoles_au=dipoles @ rotation, rotation=rotation)


def dipole_quasidiabatic_pair(energies, dipoles, *, anchor_dipoles,
        minimum_norm=1e-10, minimum_relative_gram_gap=1e-8,
        minimum_direction_cosine=0.1, assignment_margin=1e-8):
    """Return H_d=U.T diag(E) U and mu_d=U.T mu with a shared signed gauge.

    The anchor fixes physical state labels and signs in a common molecular
    frame. It can be a previous frame for a time-ordered segment, or a common
    representative for independently sampled structures. Ambiguous dipole
    frames fail instead of imposing a positive coupling or smooth energy gap.
    """
    e = _real(energies, "excitation energies")
    mu = _real(dipoles, "transition dipoles")
    anchor = _real(anchor_dipoles, "anchor dipoles")
    if e.shape != (2,) or mu.shape != (2, 3) or anchor.shape != (2, 3):
        raise ValueError("exactly two energies and two Cartesian dipoles are required")
    if (not np.all(np.isfinite([minimum_norm, minimum_relative_gram_gap,
                              minimum_direction_cosine, assignment_margin]))
            or minimum_norm <= 0 or minimum_relative_gram_gap <= 0
            or not 0 < minimum_direction_cosine <= 1 or assignment_margin <= 0):
        raise ValueError("positive explicit gauge qualification thresholds required")
    anchor_norm = np.linalg.norm(anchor, axis=1)
    if np.min(anchor_norm) <= minimum_norm:
        raise ValueError("dark/zero anchor dipoles cannot fix the electronic gauge")
    values, u = np.linalg.eigh(mu @ mu.T)
    if (values[0] <= minimum_norm**2
            or values[1]-values[0] <= minimum_relative_gram_gap*values[1]):
        raise ValueError("dark or degenerate dipole Gram frame; enlarge or reconsider the state space")
    transformed = u.T @ mu
    norms = np.linalg.norm(transformed, axis=1)
    overlap = (anchor/anchor_norm[:, None]) @ (transformed/norms[:, None]).T
    permutations = list(itertools.permutations(range(2)))
    scores = [sum(abs(overlap[i, p[i]]) for i in range(2)) for p in permutations]
    if abs(scores[0]-scores[1]) <= assignment_margin:
        raise ValueError("ambiguous state assignment relative to the dipole anchor")
    permutation = permutations[int(np.argmax(scores))]
    directions = np.array([overlap[i, permutation[i]] for i in range(2)])
    if np.min(abs(directions)) < minimum_direction_cosine:
        raise ValueError("lost electronic character or inconsistent molecular frame")
    u = u[:, permutation]*np.sign(directions)[None, :]
    hd = u.T @ np.diag(e) @ u
    md = u.T @ mu
    return dict(hamiltonian=hd, transition_dipoles=md,
                adiabatic_to_diabatic=u, signed_coupling=float(hd[0, 1]),
                gram_eigenvalues=values, direction_cosines=abs(directions),
                reconstruction_error=float(np.max(abs(u @ hd @ u.T-np.diag(e)))),
                dipole_reconstruction_error=float(np.max(abs(u @ md-mu))))


def quasidiabatize_series(energies, dipoles, *, anchor_dipoles,
                         continuity="fixed", **qualification):
    """Keep signs and all cross-correlations; never correlate |coupling|."""
    e = _real(energies, "energy series")
    mu = _real(dipoles, "dipole series")
    if e.ndim != 2 or e.shape[1] != 2 or mu.shape != (len(e), 2, 3) or not len(e):
        raise ValueError("matched nonempty two-state energy/dipole frames required")
    if continuity not in {"fixed", "sequential"}:
        raise ValueError("declare fixed-reference or time-ordered sequential gauge")
    anchor = np.array(anchor_dipoles, float, copy=True)
    frames = []
    for i, (ei, mi) in enumerate(zip(e, mu, strict=True)):
        try:
            frame = dipole_quasidiabatic_pair(ei, mi, anchor_dipoles=anchor, **qualification)
        except ValueError as exc:
            raise ValueError(f"frame {i}: {exc}") from exc
        frames.append(frame)
        if continuity == "sequential":
            anchor = frame["transition_dipoles"]
    return {name: np.array([frame[name] for frame in frames]) for name in frames[0]}


def fit_local_lvc(coordinates, hamiltonians_cm, transition_dipoles,
        *, reference_coordinates, training_indices, validation_indices,
        maximum_matrix_error_cm, maximum_dipole_error_au,
        coordinate_basis_id, coordinate_units):
    """Fit a local signed gap matrix and dipoles with genuinely held-out points.

    Coordinates and units must match the eventual projected nuclear operators.
    This local fit does not acquire points, replace GVPT2/DVR diagonal fields,
    change a kinetic metric or establish a globally diabatic representation.
    """
    q = _real(coordinates, "nuclear coordinates")
    h = _real(hamiltonians_cm, "gap Hamiltonians")
    mu = _real(transition_dipoles, "transition dipoles")
    q0 = _real(reference_coordinates, "reference coordinates")
    if (q.ndim != 2 or q0.shape != (q.shape[1],) or h.shape != (len(q), 2, 2)
            or mu.shape != (len(q), 2, 3)
            or not np.allclose(h, h.swapaxes(1, 2), atol=1e-10, rtol=0)):
        raise ValueError("matching coordinates, Hermitian gap matrices and dipoles required")
    if (not coordinate_basis_id or isinstance(coordinate_units, str)
            or len(coordinate_units) != q.shape[1]
            or not all(isinstance(s, str) and s for s in coordinate_units)):
        raise ValueError("explicit shared coordinate basis identity and units required")
    if (not np.all(np.isfinite([maximum_matrix_error_cm, maximum_dipole_error_au]))
            or maximum_matrix_error_cm <= 0 or maximum_dipole_error_au <= 0):
        raise ValueError("explicit positive held-out accuracy limits required")
    train = np.asarray(training_indices)
    valid = np.asarray(validation_indices)
    for ids in [train, valid]:
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
                or len(set(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= len(q))):
            raise ValueError("distinct valid integer acquisition indices required")
    if set(train) & set(valid):
        raise ValueError("validation points must be held out of the fit")
    design = np.column_stack([np.ones(len(q)), q-q0])
    if np.linalg.matrix_rank(design[train]) != design.shape[1]:
        raise ValueError("the declared acquisition does not span the local coordinate field")
    hc = np.linalg.lstsq(design[train], h[train].reshape(len(train), -1), rcond=None)[0]
    mc = np.linalg.lstsq(design[train], mu[train].reshape(len(train), -1), rcond=None)[0]
    predicted_h = (design[valid] @ hc).reshape(-1, 2, 2)
    predicted_mu = (design[valid] @ mc).reshape(-1, 2, 3)
    herr = float(np.max(abs(predicted_h-h[valid])))
    merr = float(np.max(abs(predicted_mu-mu[valid])))
    return dict(electronic_origin_cm=hc[0].reshape(2, 2),
                linear_couplings_cm=hc[1:].reshape(-1, 2, 2),
                transition_origin_au=mc[0].reshape(2, 3),
                transition_gradients_au=mc[1:].reshape(-1, 2, 3),
                coordinate_basis_id=coordinate_basis_id, coordinate_units=list(coordinate_units),
                reference_coordinates=q0, training_indices=train, validation_indices=valid,
                maximum_validation_matrix_error_cm=herr,
                maximum_validation_dipole_error_au=merr,
                qualified=bool(herr <= maximum_matrix_error_cm and merr <= maximum_dipole_error_au))


def coupled_reference_from_local_lvc(fit, initial_reference,
        nuclear_hamiltonian_cm, coordinate_operators, overlap_operator,
        coordinate_transition_operators, *, coordinate_basis_id,
        coordinate_units, electronic_labels, nuclear_basis_id,
        field_environment_id, field_geometry_id, final_surface_metadata):
    """Bridge a qualified gap field to existing thermal/PMM/Raman owners.

    Coordinate matrix elements between final/initial spaces must be supplied
    independently: multiplying two already truncated matrices is not assumed
    to reproduce a projected product. Hn is the shared S0 nuclear reference;
    adding the diagonal gap field to independently complete excited-state
    Hamiltonians would double-count the electronic-surface response.
    """
    from .solution_pmm import complex_array, validate_reference
    from .coupled_vibronic import coupled_vibronic_reference
    if fit.get("qualified") is not True:
        raise ValueError("a held-out-qualified local LVC field is required")
    if (coordinate_basis_id != fit["coordinate_basis_id"]
            or list(coordinate_units) != fit["coordinate_units"]):
        raise ValueError("field and projected nuclear operators require matching coordinate identity/units")
    if (field_environment_id != initial_reference["environment_id"]
            or field_geometry_id != initial_reference["geometry_id"]):
        raise ValueError("field and populated reference require matching environment and geometry")
    hi, _, _ = validate_reference(initial_reference)
    hn = complex_array(nuclear_hamiltonian_cm)
    overlap = complex_array(overlap_operator)
    cross = complex_array(coordinate_transition_operators)
    gradients = _real(fit["transition_gradients_au"], "optical gradients")
    if (overlap.shape != (len(hn), len(hi))
            or cross.shape != (len(gradients), len(hn), len(hi))):
        raise ValueError("explicit final/initial overlap and coordinate transition matrices required")
    dipoles = np.einsum("ex,fi->efix", fit["transition_origin_au"], overlap)
    dipoles += np.einsum("kex,kfi->efix", gradients, cross)
    metadata = dict(final_surface_metadata,
                    coordinate_basis_id=coordinate_basis_id,
                    coupling_reference="local excitation-gap LVC plus shared S0 nuclear Hamiltonian")
    return coupled_vibronic_reference(initial_reference, hn, coordinate_operators,
        fit["electronic_origin_cm"], fit["linear_couplings_cm"],
        {"electric_dipole": dipoles}, electronic_labels=electronic_labels,
        nuclear_basis_id=nuclear_basis_id, final_surface_metadata=metadata)
