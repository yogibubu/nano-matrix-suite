"""Backend-independent complex polarizability surfaces for TRINITY GVPT2."""

import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from .curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2
from .raman_derivatives import RamanThirdDifferenceMonitor
from .gvpt2_spectroscopy import (
    SonicPropertyDerivatives,
    _curvilinear_basis_moments_by_order,
    mix_sonic_polyad_property_moments,
)


SURFACE_SCHEMA = "matrix.trinity.complex_raman_surface.v1"


def _pack_components(matrix):
    """Preserve both Cartesian axes and the real and imaginary channels."""
    return matrix.reshape((18, *matrix.shape[3:]))


def _property_surface(data, permutation):
    n = len(permutation)
    if "samples" in data:
        if any(name in data for name in ("first", "second", "third")):
            raise ValueError("Supply either Raman derivatives or displaced property values")
        from .keymaker_esalci_gvpt2 import dipole_derivatives_from_values

        samples = {}
        for record in data["samples"]:
            offset = np.asarray(record["offset"], dtype=float)
            value = np.asarray(record["tensor_au"], dtype=float)
            if (offset.shape != (n,) or not np.isfinite(offset).all()
                    or np.any(offset != np.rint(offset)) or value.shape != (3, 3, 2)
                    or not np.isfinite(value).all()):
                raise ValueError("Each Raman sample needs signed integer mode offsets and a complex tensor")
            key = tuple(offset[permutation].astype(int))
            if key in samples:
                raise ValueError("Duplicate Raman sample displacement")
            samples[key] = value.reshape(18)
        step = float(data["step_dimensionless"])
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Raman displacement step must be positive and finite")

        def property_at(displacement):
            key = tuple(np.rint(displacement / step).astype(int))
            try:
                return samples[key]
            except KeyError as error:
                raise ValueError(f"Missing complex Raman property sample at offsets {key}") from error

        monitor = RamanThirdDifferenceMonitor()

        def observe(indices, numerator, terms):
            modes = tuple(int(permutation[index]) + 1 for index in indices)
            monitor.observe(modes, numerator, terms)

        derivatives = dipole_derivatives_from_values(
            property_at, np.eye(n), step_dimensionless=step, component_count=18,
            linear_stencil_order=4, on_third_difference=observe,
        )
        monitor.warn()
        return derivatives

    properties = []
    for order, name in enumerate(("first", "second", "third"), start=1):
        matrix = np.asarray(data[name], dtype=float)
        if matrix.shape != (3, 3, 2, *([n] * order)) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid complex Raman {name} derivative")
        for axis in range(3, matrix.ndim):
            matrix = np.take(matrix, permutation, axis=axis)
        properties.append(_pack_components(matrix))
    return SonicPropertyDerivatives(*properties)


def trinity_raman_transitions(path, expected_laser_nm):
    """Compute signed transition tensors without using Gaussian vibration output.

    The force and property surfaces share fixed dimensionless normal
    coordinates q=(a+a†)/sqrt(2). Force derivatives use inverse centimetres
    and polarizability derivatives or values use atomic units.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SURFACE_SCHEMA:
        raise ValueError(f"Expected {SURFACE_SCHEMA}")
    laser = float(data["laser_nm"])
    damping = float(data["damping_hartree"])
    if (not np.isfinite(laser) or abs(laser - expected_laser_nm) > 1e-7
            or not np.isfinite(damping) or damping < 0):
        raise ValueError("External Raman surface uses incompatible optical parameters")

    frequencies = np.asarray(data["frequencies_cm"], dtype=float)
    if frequencies.ndim != 1 or not frequencies.size or not np.all(np.isfinite(frequencies) & (frequencies > 0)):
        raise ValueError("Raman surface needs positive finite harmonic frequencies")
    permutation = np.argsort(frequencies, kind="stable")
    frequencies = frequencies[permutation]
    n = len(frequencies)
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    forces = []
    for order, name in ((3, "cubic_cm"), (4, "quartic_cm")):
        values = np.asarray(data[name], dtype=float)
        if values.shape != (n,) * order or not np.isfinite(values).all():
            raise ValueError(f"Invalid dimensionless-mode force tensor {name}")
        for axis in range(order):
            shape = tuple(n if i == axis else 1 for i in range(order))
            values = np.take(values, permutation, axis=axis) * gamma.reshape(shape)
        forces.append(values / CM_PER_HARTREE)
    harmonic = np.diag((frequencies / HESSIAN_EIGENVALUE_TO_CM)**2)
    field = SonicVPT2Input(
        harmonic, *forces, np.eye(n), np.zeros((n,) * 3), np.zeros((n,) * 4), 0.,
        quartic_coverage=data.get("quartic_coverage", "complete"),
    )
    result = solve_sonic_gvpt2(field, max_quanta=int(data.get("max_quanta", 2)),
                              resonance_policy=data.get("resonance_policy", "auto"))
    derivatives = _property_surface(data["polarizability"], permutation)
    if data.get("mechanical_only", False):
        derivatives = SonicPropertyDerivatives(
            derivatives.first, np.zeros_like(derivatives.second), np.zeros_like(derivatives.third),
        )
    orders = _curvilinear_basis_moments_by_order(result, derivatives, 18, field)
    amplitudes = mix_sonic_polyad_property_moments(result, np.sum(orders, axis=0))
    pairs = amplitudes.reshape(-1, 3, 3, 2)
    tensors = (pairs[..., 0] + 1j * pairs[..., 1]) * BOHR_TO_ANGSTROM**3
    energies = np.asarray(result.energies_cm)
    keep = np.flatnonzero(energies > 0)
    if not keep.size:
        raise ValueError("TRINITY GVPT2 yielded no positive ground-state Raman transitions")
    return (keep.tolist(), energies[keep], tensors[keep], damping,
            [result.states[i] for i in keep], permutation.tolist())
