"""Optimized energy differences on frozen revDSD curvilinear normal modes."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json

import numpy as np

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm.normal_modes import HESSIAN_EIGENVALUE_TO_CM

PROTOCOL_ID = "trinity-curvilinear-cc-curvatures.v1"
ENERGY_NOISE_HARTREE = 1e-7
RICHARDSON_TARGET = 0.05
MINIMUM_CHARACTERISTIC_LENGTH_BOHR = 0.2


def characteristic_length_bohr(frequency_cm: float) -> float:
    """Crisci–Barone Table 1, using the signed reference frequency."""
    magnitude = abs(frequency_cm)
    if frequency_cm < 0 and magnitude < 800:
        return 0.3
    for lower, length in ((3500, 0.8), (2800, 3.0), (1500, 1.5), (800, 2.0)):
        if magnitude >= lower:
            return length
    return 0.9


def _project_energy_curvatures(rows, masses, tangents, geometry_at_q, *, include_fast=False):
    """Keep the internal derivatives and also report their Cartesian projection."""
    origin = np.zeros(len(tangents))
    center = np.asarray(geometry_at_q(origin), dtype=float)
    if center.shape != (len(masses), 3) or not np.all(np.isfinite(center)):
        raise ValueError("Invalid origin for Cartesian curvature projection")
    root_mass = np.repeat(np.sqrt(masses), 3)
    weighted = tangents.reshape(len(tangents), -1) * root_mass
    accelerations = []
    for mode, tangent in enumerate(tangents):
        length = np.linalg.norm(tangent)
        if length == 0:
            raise ValueError(f"Missing Cartesian tangent for mode {mode}")
        delta = origin.copy()
        delta[mode] = 1.0e-3 / length
        plus = np.asarray(geometry_at_q(delta), dtype=float)
        minus = np.asarray(geometry_at_q(-delta), dtype=float)
        if plus.shape != center.shape or minus.shape != center.shape:
            raise ValueError("Cartesian path and its tangent have different shapes")
        observed = (plus - minus) / (2 * delta[mode])
        if not np.all(np.isfinite(observed)) or np.linalg.norm(observed - tangent) > 1e-4 * length:
            raise ValueError("Cartesian modal tangents must match the realized path and frame")
        accelerations.append(((plus - center) + (minus - center)).ravel() / delta[mode]**2)
    ordered = sorted(rows, key=lambda row: row["mode_index_zero_based"])
    fields = ("", "fast_") if include_fast else ("",)
    for prefix in fields:
        slopes = [row[f"{prefix}slope_hartree_per_q"] for row in ordered]
        gradient, _, rank, _ = np.linalg.lstsq(weighted, slopes, rcond=1e-10)
        if rank != len(tangents):
            raise ValueError("Cartesian curvature projection requires independent modal tangents")
        for row, acceleration in zip(ordered, accelerations, strict=True):
            term = float((root_mass * gradient) @ acceleration)
            row[f"{prefix}cartesian_path_term_hartree_per_q2"] = term
            row[f"{prefix}cartesian_projected_curvature_hartree_per_q2"] = (
                row[f"{prefix}curvature_hartree_per_q2"] - term
            )


def acquire_curvilinear_cc_curvatures(
    *,
    frequencies_cm: np.ndarray,
    masses_amu: np.ndarray,
    cartesian_tangents_bohr: np.ndarray,
    geometry_at_q: Callable[[np.ndarray], np.ndarray],
    revdsd_energy_hartree: Callable[[np.ndarray], float],
    coupled_cluster_energy_hartree: Callable[[np.ndarray], float],
    mode_indices: tuple[int, ...] | None = None,
    project_cartesian: bool | None = None,
) -> dict:
    """Acquire selected diagonal F2 and F1 in the original q normalization.

    Tangents have shape (nmode, natom, 3) and are dx/dq at q=0.
    The back-transform returns Cartesian bohr for every displacement,
    and both electronic evaluators take those identical Cartesian geometries.
    Evaluators can replay completed points or delegate to any backend.
    A complete modal stencil also reports projected Cartesian diagonals.
    Set project_cartesian=False for a constrained or intrinsic-only field.
    """
    from matrix_core.protocol_library import load_keymaker_protocol_library

    protocol = load_keymaker_protocol_library().resolve(PROTOCOL_ID)
    frequencies = np.asarray(frequencies_cm, dtype=float)
    masses = np.asarray(masses_amu, dtype=float)
    tangents = np.asarray(cartesian_tangents_bohr, dtype=float)
    if (frequencies.ndim != 1 or masses.ndim != 1
            or tangents.shape != (frequencies.size, masses.size, 3)
            or not np.all(np.isfinite(frequencies)) or np.any(frequencies == 0)
            or not np.all(np.isfinite(tangents))
            or not np.all(np.isfinite(masses)) or np.any(masses <= 0)):
        raise ValueError("Require finite nonzero signed revDSD frequencies, tangents and positive masses")
    indices = tuple(range(frequencies.size)) if mode_indices is None else tuple(mode_indices)
    if (not indices or len(indices) != len(set(indices))
            or any(not isinstance(i, (int, np.integer)) or not 0 <= i < frequencies.size for i in indices)):
        raise ValueError("Require unique valid mode indices")
    if project_cartesian is None:
        project_cartesian = len(indices) == frequencies.size
    if project_cartesian and len(indices) != frequencies.size:
        raise ValueError("Cartesian curvature projection requires the complete modal gradient")
    zero = np.zeros(frequencies.size)

    def coordinates(q):
        xyz = np.ascontiguousarray(geometry_at_q(q), dtype="<f8")
        if xyz.shape != (masses.size, 3) or not np.all(np.isfinite(xyz)):
            raise ValueError("Curvilinear back-transform must return finite Cartesian bohr")
        return xyz

    geometry_cache = {}
    values = {}

    def point(level, mode=None, displacement=0.0):
        key = (mode, displacement)
        if key not in geometry_cache:
            q = zero.copy()
            if mode is not None:
                q[mode] = displacement
            geometry_cache[key] = coordinates(q)
        if (level, key) not in values:
            xyz = geometry_cache[key]
            evaluator = revdsd_energy_hartree if level == "revDSD" else coupled_cluster_energy_hartree
            value = float(evaluator(xyz.copy()))
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite {level} energy at mode {mode}, q={displacement}")
            values[level, key] = value
        return values[level, key]

    def shell(level, mode, step):
        plus = point(level, mode, step)
        minus = point(level, mode, -step)
        center = point(level)
        return ((plus - center) + (minus - center)) / step**2, (plus - minus) / (2 * step)

    steps = []
    for index in indices:
        mode = int(index)
        tangent = tangents[mode]
        norm = np.linalg.norm(tangent)
        if norm <= 0:
            raise ValueError(f"Missing Cartesian tangent for mode {mode}")
        direction = tangent / norm
        reduced_mass = float(np.sum(masses[:, None] * direction**2))
        frequency = float(frequencies[mode])
        kappa = (frequency / HESSIAN_EIGENVALUE_TO_CM)**2 * reduced_mass
        band = characteristic_length_bohr(frequency)

        def step_for(length):
            h = (12 * ENERGY_NOISE_HARTREE * length**2 / kappa)**0.25
            return h / norm

        step = step_for(band)
        dft_inner, _ = shell("revDSD", mode, step)
        dft_outer, _ = shell("revDSD", mode, 2 * step)
        dft_richardson = (4 * dft_inner - dft_outer) / 3
        ratio = (dft_inner - dft_richardson) / dft_richardson if dft_richardson else None
        length = band
        if ratio is not None and ratio > RICHARDSON_TARGET:
            length = max(MINIMUM_CHARACTERISTIC_LENGTH_BOHR, band * RICHARDSON_TARGET / ratio)
            step = step_for(length)
            dft_inner, _ = shell("revDSD", mode, step)
            dft_outer, _ = shell("revDSD", mode, 2 * step)
            dft_richardson = (4 * dft_inner - dft_outer) / 3
        steps.append((mode, frequency, norm, reduced_mass, band, length, step, ratio,
                      dft_inner, dft_richardson))

    rows = []
    for mode, frequency, norm, reduced_mass, band, length, step, ratio, dft_inner, dft_richardson in steps:
        cc_inner, slope = shell("CC", mode, step)
        outer_level = "revDSD"
        correction = dft_richardson - dft_inner
        if not dft_richardson or np.sign(cc_inner) != np.sign(dft_richardson):
            cc_outer, _ = shell("CC", mode, 2 * step)
            correction = (cc_inner - cc_outer) / 3
            outer_level = "CC"
        rows.append(dict(
            mode_index_zero_based=mode, frequency_cm=frequency, reduced_mass_amu=reduced_mass,
            band_length_bohr=band, selected_length_bohr=length, band_richardson_ratio=ratio,
            inner_step_q=step, outer_step_q=2 * step, tangent_step_bohr=step * norm,
            cc_inner_curvature_hartree_per_q2=cc_inner,
            richardson_correction_hartree_per_q2=correction, correction_level=outer_level,
            curvature_hartree_per_q2=cc_inner + correction, slope_hartree_per_q=slope,
        ))
    points = [
        dict(level=level, mode_index_zero_based=mode, q=step, energy_hartree=energy,
             geometry_sha256=hashlib.sha256(geometry_cache[mode, step].tobytes()).hexdigest())
        for (level, (mode, step)), energy in values.items()
    ]
    result = dict(schema="matrix.trinity.curvilinear_cc_curvatures.v1",
                  protocol_id=PROTOCOL_ID, protocol_sha256=protocol.sha256,
                  mode_level="revDSD", coordinates="frozen_curvilinear_normal_modes",
                  rows=rows, points=points)
    if project_cartesian:
        _project_energy_curvatures(rows, masses, tangents, coordinates)
    result["evidence_sha256"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return result


def assemble_curvilinear_cc_field(request, source_jet, **acquisition):
    """Acquire and install diagonal CC derivatives in a dimensionless frozen field.

    The supplied q coordinate must be the dimensionless coordinate of the
    composite request. Mass-weighted acquisition can use the standalone API.
    """
    from .reference_consistent_composite import assemble_reference_consistent_field

    reference = request["reference"]
    if reference["normalization"] != "dimensionless_q_G0_diagonal_omega_ref_cm":
        raise ValueError("Composite acquisition requires dimensionless normal coordinates")
    masses = np.asarray(acquisition["masses_amu"], dtype=float)
    tangents = np.asarray(acquisition["cartesian_tangents_bohr"], dtype=float)
    frequencies = np.asarray(acquisition["frequencies_cm"], dtype=float)
    metric = np.einsum("mai,a,nai->mn", tangents, masses, tangents)
    expected = np.diag(HESSIAN_EIGENVALUE_TO_CM**2 / (CM_PER_HARTREE * abs(frequencies)))
    if not np.allclose(metric, expected, rtol=1e-5, atol=1e-8):
        raise ValueError("Acquisition tangents do not match the frozen dimensionless q normalization")
    evidence = acquire_curvilinear_cc_curvatures(
        **{"project_cartesian": False, **acquisition}
    )
    directions = [
        dict(
            mode_index_zero_based=row["mode_index_zero_based"],
            geometry_sha256=reference["geometry_sha256"],
            coordinate_sha256=reference["coordinate_sha256"],
            electronic_evidence_sha256=evidence["evidence_sha256"],
            derivative_estimation=PROTOCOL_ID,
            target_gradient_cm=row["slope_hartree_per_q"] * CM_PER_HARTREE,
            target_curvature_cm=row["curvature_hartree_per_q2"] * CM_PER_HARTREE,
        )
        for row in evidence["rows"]
    ]
    field, receipt = assemble_reference_consistent_field(
        {**request, "directions": directions}, source_jet,
    )
    return field, receipt, evidence
