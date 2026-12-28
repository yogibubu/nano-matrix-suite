"""PySCF complex electric polarizability and TRINITY Raman interchange.

All electronic references are supplied by the caller: this interface never
starts SCF or displaced electronic calculations implicitly.
"""

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM

from .omega_fqfmu import HARTREE_NM
from .optical_potential import restricted_optical_response


class PySCFComplexPolarizability:
    """Reuse a complete restricted response space for multiple laser frequencies.

    alpha is in bohr^3; gamma is the positive half-width in hartree, with
    exp(-i omega t) convention. No excited-state sum is truncated. Dense
    A/B storage is bounded by the adapter's explicit excitation limit.
    """

    def __init__(self, mean_field, **options):
        from matrix_pyscf.optical_response import restricted_response_data

        self.data = restricted_response_data(mean_field, **options)

    @classmethod
    def from_response_blocks(cls, a_hartree, dipole_ov_au, **options):
        """Reuse saved PySCF matrices, preserving their declared excitation space.

        Square A/B blocks and component-by-excitation dipoles are in atomic
        units. A one-component input returns a 1x1 response, not an isotropic
        or complete Cartesian tensor. ``metadata`` must identify the source
        PySCF space. See matrix_pyscf.optical_response.restricted_response_blocks.
        """
        from matrix_pyscf.optical_response import restricted_response_blocks

        provider = cls.__new__(cls)
        provider.data = restricted_response_blocks(a_hartree, dipole_ov_au, **options)
        return provider

    def tensor(self, *, laser_nm, damping_hartree):
        laser, damping = float(laser_nm), float(damping_hartree)
        if not np.isfinite([laser, damping]).all() or laser <= 0 or damping <= 0:
            raise ValueError("laser_nm and damping_hartree must be positive and finite")
        return restricted_optical_response(self.data.a, self.data.b, self.data.dipole_ov,
                                           HARTREE_NM / laser, damping)

    def record(self, *, laser_nm, damping_hartree):
        """Return a JSON-serializable full tensor, with real/imaginary last axis."""
        alpha = self.tensor(laser_nm=laser_nm, damping_hartree=damping_hartree)
        if alpha.shape != (3, 3) or self.data.metadata.get("tensor_coverage") == "partial":
            raise ValueError("A partial Cartesian sector cannot be exported as a full Raman tensor")
        return {
            "schema": "matrix.pyscf.complex_polarizability.v1",
            "laser_nm": float(laser_nm), "damping_hartree": float(damping_hartree),
            "tensor_au": np.stack((alpha.real, alpha.imag), axis=-1).tolist(),
            "metadata": dict(self.data.metadata),
        }


def _check_record(record, laser_nm, damping_hartree):
    if (record.get("schema") != "matrix.pyscf.complex_polarizability.v1"
            or record.get("laser_nm") != laser_nm
            or record.get("damping_hartree") != damping_hartree):
        raise ValueError("Raman samples must share schema, laser frequency and damping")
    value = np.asarray(record["tensor_au"], dtype=float)
    if value.shape != (3, 3, 2) or not np.isfinite(value).all():
        raise ValueError("Expected finite real/imaginary tensor with shape (3,3,2)")
    return value


def link_raman_displacements(modes, *, laser_nm, damping_hartree):
    """Export existing +/- responses for LINK and TRINITY SERS.

    Each input row has mode, shift_cm, step_angstrom_sqrt_amu and minus/plus
    records. The supplied displacements must use the same fixed Cartesian
    frame and signed mass-weighted normal coordinate. This function does not
    compute or renormalize normal modes. Full tensors convert bohr^3 to A^3.
    """
    if not np.isfinite([laser_nm, damping_hartree]).all() or min(laser_nm, damping_hartree) <= 0:
        raise ValueError("Laser and damping must be positive and finite")
    rows, seen = [], set()
    signature = None
    for mode in modes:
        identifier = mode["mode"]
        step, shift = float(mode["step_angstrom_sqrt_amu"]), float(mode["shift_cm"])
        if (isinstance(identifier, bool) or not isinstance(identifier, int)
                or identifier < 1 or identifier in seen
                or not np.isfinite([step, shift]).all() or min(step, shift) <= 0):
            raise ValueError("Raman modes need distinct positive IDs, steps and frequencies")
        seen.add(identifier)
        row = dict(mode=identifier, shift_cm=shift, step_angstrom_sqrt_amu=step)
        for side in ("minus", "plus"):
            record = mode[side]
            value = _check_record(record, laser_nm, damping_hartree)
            metadata = record["metadata"]
            current = {key: metadata[key] for key in (
                "backend", "version", "approximation", "gauge", "origin_bohr", "atoms",
                "basis", "xc", "ecp", "cartesian_basis", "charge", "n_excitations")}
            if signature is None:
                signature = current
            if current != signature:
                raise ValueError("All displacements must share electronic model, atoms and frame origin")
            row[side] = (value * BOHR_TO_ANGSTROM**3).tolist()
        rows.append(row)
    if not rows:
        raise ValueError("At least one signed Raman displacement pair is required")
    return {"schema": "matrix.link.complex_raman_displacements.v1", "laser_nm": float(laser_nm),
            "damping_hartree": float(damping_hartree), "modes": rows,
            "electronic_model": signature}


def anharmonic_raman_samples(samples, *, step_dimensionless, laser_nm, damping_hartree):
    """Build the polarizability block for the existing TRINITY Raman surface.

    Inputs are (integer mode-offset vector, complex-polarizability record).
    The caller supplies the force field and normal-coordinate definition in
    the enclosing matrix.trinity.complex_raman_surface.v1 document.
    """
    if not np.isfinite(step_dimensionless) or step_dimensionless <= 0:
        raise ValueError("Dimensionless displacement step must be positive and finite")
    if not np.isfinite([laser_nm, damping_hartree]).all() or min(laser_nm, damping_hartree) <= 0:
        raise ValueError("Laser and damping must be positive and finite")
    rows, seen, size = [], set(), None
    signature = None
    for offset, record in samples:
        offset = np.asarray(offset, dtype=float)
        if (offset.ndim != 1 or not offset.size or not np.isfinite(offset).all()
                or np.any(offset != np.rint(offset))):
            raise ValueError("Sample offsets must be nonempty integer mode vectors")
        key = tuple(int(value) for value in offset)
        size = len(key) if size is None else size
        if key in seen or len(key) != size:
            raise ValueError("Sample offsets must be distinct and have the same dimension")
        seen.add(key)
        metadata = record["metadata"]
        current = {name: metadata[name] for name in (
            "backend", "version", "approximation", "gauge", "origin_bohr", "atoms",
            "basis", "xc", "ecp", "cartesian_basis", "charge", "n_excitations")}
        if signature is None:
            signature = current
        if current != signature:
            raise ValueError("All samples must share electronic model, atoms and frame origin")
        rows.append({"offset": list(key), "tensor_au":
                     _check_record(record, laser_nm, damping_hartree).tolist()})
    if not rows:
        raise ValueError("At least one complex polarizability sample is required")
    return {"step_dimensionless": float(step_dimensionless), "samples": rows,
            "electronic_model": signature}


def atomic_displacement_raman_tensors(cartesian_derivatives, coordinate_tangents):
    """Resolve a complete complex Raman derivative by displaced molecular atom.

    Derivatives have shape (atom, Cartesian displacement, outgoing, incoming).
    Tangents have shape (mode, atom, Cartesian displacement). They must use
    the same Cartesian axes and length units as the derivatives; no implicit
    frequency, mass or unit conversion is made. Summing sites recovers the
    ordinary normal-coordinate derivative. This displacement partition is a
    spatial sampling approximation, not the full nonuniform optical potential.
    """
    derivative = np.asarray(cartesian_derivatives, dtype=complex)
    tangent = np.asarray(coordinate_tangents, dtype=float)
    if (derivative.ndim != 4 or derivative.shape[1:] != (3, 3, 3)
            or tangent.ndim != 3 or tangent.shape[1:] != derivative.shape[:2]
            or not len(derivative) or not len(tangent)
            or not np.isfinite(derivative).all() or not np.isfinite(tangent).all()):
        raise ValueError("Expected finite Cartesian Raman derivatives and matching tangents")
    return np.einsum("axij,max->maij", derivative, tangent)
