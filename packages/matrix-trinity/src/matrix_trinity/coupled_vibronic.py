"""Stationary coupled-state vibronic spectra in a supplied finite nuclear basis.

The signed LVC operators may come from a molecular field or a discretized
correlated bath. No diabatization, spectral-density inversion, electronic point,
quantum propagation or fit to an experimental state gap is performed here.
"""
from copy import deepcopy
import numpy as np

from .solution_pmm import complex_array, encode_complex, validate_reference, _surface


def _hermitian(value, label):
    matrix = complex_array(value)
    if (matrix.ndim != 2 or not len(matrix) or matrix.shape[0] != matrix.shape[1]
            or not np.allclose(matrix, matrix.conj().T, atol=1e-10, rtol=0)):
        raise ValueError(f"{label} must be finite Hermitian square data")
    return matrix


def linear_vibronic_hamiltonian(nuclear_hamiltonian_cm, coordinate_operators,
        electronic_origin_cm, linear_couplings_cm, *, maximum_states=256):
    """H = I_e x H_n + E x I_n + sum_k G_k x Q_k, electronic-major order.

    Q_k and G_k are signed Hermitian operators in mutually consistent nuclear
    and diabatic frames. Shared Q_k retain correlations between diagonal and
    interstate response. H_n may already contain the owner's anharmonic/metric
    terms. Supplied origins include the declared reference offset convention.
    """
    hn = _hermitian(nuclear_hamiltonian_cm, "nuclear Hamiltonian")
    electronic = _hermitian(electronic_origin_cm, "electronic origin")
    q, g = complex_array(coordinate_operators), complex_array(linear_couplings_cm)
    n, m = len(hn), len(electronic)
    if (q.ndim != 3 or q.shape[1:] != (n, n) or g.shape != (len(q), m, m)
            or not np.allclose(q, q.conj().swapaxes(1, 2), atol=1e-10, rtol=0)
            or not np.allclose(g, g.conj().swapaxes(1, 2), atol=1e-10, rtol=0)):
        raise ValueError("matching Hermitian signed coordinate and electronic coupling operators required")
    if (isinstance(maximum_states, bool) or not isinstance(maximum_states, int)
            or not 1 <= maximum_states <= 256 or n*m > maximum_states):
        raise ValueError("coupled retained space exceeds the explicit 1..256 state budget")
    result = np.kron(np.eye(m), hn) + np.kron(electronic, np.eye(n))
    for coordinate, coupling in zip(q, g, strict=True):
        result += np.kron(coupling, coordinate)
    return result


def coupled_vibronic_reference(initial_reference, nuclear_hamiltonian_cm,
        coordinate_operators, electronic_origin_cm, linear_couplings_cm,
        transition_operators, *, electronic_labels, nuclear_basis_id,
        final_surface_metadata, maximum_states=256):
    """Connect signed coupled-state LVC to the existing thermal/PMM assembler.

    Each transition operator has (electronic, final nuclear, initial, ...)
    order. It is already projected by its owner, including FC/HT/dressing.
    The common final nuclear basis/metric must be supplied, not inferred from
    separately ordered adiabatic eigenstates. No independent surface rotation
    or kinetic-coordinate replacement is made by this adapter.
    """
    hi, _, _ = validate_reference(initial_reference, maximum_states=maximum_states)
    if "final_surface" in initial_reference:
        raise ValueError("initial reference must contain one prepared populated surface")
    h = linear_vibronic_hamiltonian(nuclear_hamiltonian_cm, coordinate_operators,
        electronic_origin_cm, linear_couplings_cm, maximum_states=maximum_states)
    labels = list(electronic_labels)
    ns = len(complex_array(electronic_origin_cm)); nn = len(complex_array(nuclear_hamiltonian_cm))
    if (len(labels) != ns or len(set(labels)) != ns
            or not all(isinstance(s, str) and s for s in labels) or not nuclear_basis_id):
        raise ValueError("unique electronic labels and an explicit common nuclear basis identity required")
    surface = deepcopy(final_surface_metadata)
    if (surface.get("environment_id") != initial_reference["environment_id"]
            or surface.get("geometry_id") != initial_reference["geometry_id"]):
        raise ValueError("coupled operators and populated surface require the same reference environment/geometry")
    surface.update(hamiltonian_cm=encode_complex(h), electronic_labels=labels,
        nuclear_basis_id=nuclear_basis_id, coupling_scope="signed finite-basis linear vibronic coupling")
    _surface(surface, maximum_states)
    operators = {}
    for name, value in transition_operators.items():
        operator = complex_array(value)
        if operator.ndim < 3 or operator.shape[:3] != (ns, nn, len(hi)):
            raise ValueError("transition operator must retain electronic/final-nuclear/initial axes")
        operators[name] = encode_complex(operator.reshape((ns*nn, len(hi)) + operator.shape[3:]))
    result = deepcopy(initial_reference)
    result.update(final_surface=surface, operators=operators)
    validate_reference(result, maximum_states=maximum_states)
    return result


def coupled_raman_reference(coupled_reference, laser_wavenumber_cm, gamma_cm, *,
                            include_antiresonant=True, maximum_states=256):
    """Finite-state KHD with the coupled manifold as coherent intermediates.

    The two denominator/Cartesian-order conventions match the established
    SATI TI owner. One positive scalar amplitude HWHM is basis invariant;
    it is not the final Raman linewidth. The output is consumed by the
    existing Raman observable channel and thermal/PMM assembly.
    """
    hi, operators, he = validate_reference(coupled_reference, maximum_states=maximum_states)
    if "final_surface" not in coupled_reference or "electric_dipole" not in operators:
        raise ValueError("a coupled electronic reference with both electric-dipole vertices is required")
    if (not np.isfinite(laser_wavenumber_cm) or laser_wavenumber_cm <= 0
            or not np.isfinite(gamma_cm) or gamma_cm <= 0
            or not isinstance(include_antiresonant, bool)):
        raise ValueError("positive laser frequency, scalar intermediate HWHM and explicit ordering required")
    dipole = operators["electric_dipole"]
    if dipole.shape != (len(he), len(hi), 3):
        raise ValueError("three electric-dipole components required in the common coupled basis")
    ei, ui = np.linalg.eigh(hi); ee, ue = np.linalg.eigh(he)
    mu = np.einsum("an,abx,bi->nix", ue.conj(), dipole, ui)
    tensor = np.empty((len(hi), len(hi), 3, 3), complex)
    from matrix_gf.harmonic import CM_PER_HARTREE
    for f in range(len(hi)):
        for i in range(len(hi)):
            product = np.einsum("na,nb->nab", mu[:, f].conj(), mu[:, i])
            resonant = 1/(ee-ei[i]-laser_wavenumber_cm-1j*gamma_cm)
            value = np.einsum("n,nab->ab", resonant, product)
            if include_antiresonant:
                anti = 1/(ee+laser_wavenumber_cm-ei[f]+1j*gamma_cm)
                value += np.einsum("n,nba->ab", anti, product)
            tensor[f, i] = CM_PER_HARTREE*value
    result = deepcopy(coupled_reference)
    result.pop("final_surface")
    # Return to the original lower-state basis: the downstream owner applies
    # the same lower-state eigenvectors and thermal populations exactly once.
    result["operators"] = dict(polarizability=encode_complex(
        np.einsum("af,fiuv,bi->abuv", ui, tensor, ui.conj())))
    result["producer"] += (f"; stationary coupled KHD from {coupled_reference['final_surface']['basis_id']}; "
                            f"laser={laser_wavenumber_cm:g} cm^-1; intermediate HWHM={gamma_cm:g} cm^-1; "
                            f"antiresonant={include_antiresonant}; finite retained model only")
    validate_reference(result, maximum_states=maximum_states)
    return result
