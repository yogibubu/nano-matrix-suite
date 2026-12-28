"""Extract electric-dipole response blocks from an existing PySCF reference.

No SCF, geometry change, excitation truncation or root adjustment is performed.
The damped response is evaluated by TRINITY's existing response implementation.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RestrictedResponseData:
    a: np.ndarray
    b: np.ndarray
    dipole_ov: np.ndarray
    metadata: dict


def restricted_response_blocks(a_hartree, dipole_ov_au, *, b_hartree=None,
                               metadata, components=("x", "y", "z"),
                               approximation="tda", max_excitations=2000):
    """Import an explicitly identified, previously assembled PySCF space.

    A/B are square matrices in the saved excitation order, and dipoles have
    shape (component, excitation). A single Cartesian symmetry sector is
    allowed but is marked partial; it cannot be exported as a full Raman
    tensor. No projection, root selection or change of model is performed.
    """
    if approximation not in ("tda", "full"):
        raise ValueError("approximation must be tda or full")
    if (isinstance(max_excitations, bool) or not isinstance(max_excitations, int)
            or max_excitations < 1):
        raise ValueError("max_excitations must be a positive integer")
    a = np.asarray(a_hartree)
    dipoles = np.asarray(dipole_ov_au)
    components = tuple(components)
    if (a.ndim != 2 or not a.shape[0] or a.shape[0] != a.shape[1]
            or a.shape[0] > max_excitations):
        raise ValueError("Saved A must be square and within max_excitations")
    if components not in (("x",), ("y",), ("z",), ("x", "y", "z")):
        raise ValueError("Identify one Cartesian sector or all x,y,z components")
    if (dipoles.shape != (len(components), len(a)) or np.iscomplexobj(a)
            or np.iscomplexobj(dipoles) or not np.isfinite(a).all()
            or not np.isfinite(dipoles).all()
            or not np.allclose(a, a.T, rtol=1e-10, atol=1e-10)):
        raise ValueError("Saved response needs finite real symmetric A and matching dipoles")
    if b_hartree is None:
        if approximation == "full":
            raise ValueError("Full response requires the saved B matrix")
        b = np.zeros_like(a)
    else:
        b = np.asarray(b_hartree)
        if (b.shape != a.shape or np.iscomplexobj(b) or not np.isfinite(b).all()
                or not np.allclose(b, b.T, rtol=1e-10, atol=1e-10)):
            raise ValueError("Saved B must be finite real symmetric and match A")
        if approximation == "tda":
            b = np.zeros_like(a)
    if (metadata.get("backend") != "pyscf"
            or not isinstance(metadata.get("reference_space"), str)
            or not metadata["reference_space"].strip()):
        raise ValueError("Saved response must identify its PySCF reference_space")
    info = dict(metadata)
    if "approximation" in info and info["approximation"] != approximation:
        raise ValueError("Saved approximation conflicts with requested response")
    info.update(approximation=approximation, components=list(components),
                n_excitations=len(a), tensor_coverage="full" if len(components) == 3 else "partial")
    n = len(a)
    return RestrictedResponseData(a.reshape(1, n, 1, n), b.reshape(1, n, 1, n),
                                 dipoles.reshape(len(components), 1, n), info)


def restricted_response_data(mf, *, approximation="tda", origin_bohr=(0., 0., 0.),
                             max_excitations=2000):
    """Extract singlet A/B and length-gauge dipoles in PySCF occupied/virtual order.

    Only converged, real, closed-shell RHF/RKS references with integer 2/0
    occupations are supported. ``tda`` explicitly sets B=0; ``full`` retains B.
    The explicit size limit bounds dense allocation before calling get_ab().
    PySCF remains an optional, lazily imported dependency.
    """
    if approximation not in ("tda", "full"):
        raise ValueError("approximation must be tda or full")
    if (isinstance(max_excitations, bool) or not isinstance(max_excitations, int)
            or max_excitations < 1):
        raise ValueError("max_excitations must be a positive integer")
    origin = np.asarray(origin_bohr, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin_bohr must contain three finite Cartesian coordinates")
    if not getattr(mf, "converged", False):
        raise ValueError("PySCF reference must already be SCF converged")
    coefficients = np.asarray(mf.mo_coeff)
    occupations = np.asarray(mf.mo_occ)
    energies = np.asarray(mf.mo_energy)
    if (coefficients.ndim != 2 or np.iscomplexobj(coefficients)
            or occupations.shape != (coefficients.shape[1],)
            or energies.shape != occupations.shape
            or not all(np.isfinite(v).all() for v in (coefficients, occupations, energies))
            or np.iscomplexobj(occupations) or np.iscomplexobj(energies)
            or np.any((occupations != 0) & (occupations != 2))
            or mf.mol.spin != 0):
        raise ValueError("Expected real closed-shell restricted orbitals with 2/0 occupations")
    nocc, nvir = np.count_nonzero(occupations == 2), np.count_nonzero(occupations == 0)
    size = int(nocc * nvir)
    if not size or size > max_excitations:
        raise ValueError(f"Dense response has {size} excitations; limit is {max_excitations}")
    import pyscf
    from pyscf import tdscf
    from pyscf.scf.hf import RHF

    if not isinstance(mf, RHF):
        raise ValueError("Only PySCF RHF/RKS mean-field objects are supported")
    response = tdscf.TDA(mf)
    response.singlet = True
    a, b = map(np.asarray, response.get_ab())
    expected = (nocc, nvir, nocc, nvir)
    if any(v.shape != expected or np.iscomplexobj(v) or not np.isfinite(v).all()
           for v in (a, b)):
        raise ValueError("PySCF returned incompatible real restricted response blocks")
    with mf.mol.with_common_orig(origin):
        position = mf.mol.intor_symmetric("int1e_r", comp=3)
    occupied = coefficients[:, occupations == 2]
    virtual = coefficients[:, occupations == 0]
    dipole = -np.einsum("pi,apq,qj->aij", occupied, position, virtual, optimize=True)
    if dipole.shape != (3, nocc, nvir) or not np.isfinite(dipole).all():
        raise ValueError("PySCF returned invalid electric dipole integrals")
    return RestrictedResponseData(a.copy(), np.zeros_like(b) if approximation == "tda" else b.copy(),
                                 dipole, {
                                     "backend": "pyscf", "version": pyscf.__version__,
                                     "approximation": approximation, "gauge": "length",
                                     "origin_bohr": origin.tolist(), "n_excitations": size,
                                     "basis": str(mf.mol.basis), "xc": getattr(mf, "xc", "HF"),
                                     "ecp": str(mf.mol.ecp), "cartesian_basis": bool(mf.mol.cart),
                                     "charge": int(mf.mol.charge),
                                     "coordinates_bohr": mf.mol.atom_coords(unit="Bohr").tolist(),
                                     "atoms": [mf.mol.atom_symbol(i) for i in range(mf.mol.natm)],
                                 })
