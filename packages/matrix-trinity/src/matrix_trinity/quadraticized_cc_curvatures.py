"""Optimized CC energy differences in separable quadraticized variables.

Return derivatives in the original frozen curvilinear frame. The retained
force supplies the Morse connection correction. Neither the coordinate basis
nor the physical kinetic operator is replaced by an optimization metric.
"""

from __future__ import annotations
import hashlib
import json
import numpy as np
from .curvilinear_cc_curvatures import _project_energy_curvatures, acquire_curvilinear_cc_curvatures
from .spectroscopic_sampling import strict_inverse

PROTOCOL_ID = "trinity-curvilinear-cc-curvatures.v2"


def acquire_quadraticized_cc_curvatures(
    *, coordinate_map, geometry_at_q, verify_cc_outer=True, project_cartesian=None, **acquisition
):
    """Use the optimized step in u and return g_q and H_qq at the same origin.

    The optional outer CC pair independently checks the cheap inner-CC plus
    outer-DFT correction; it is not a sweep over candidate steps or solvers.
    """
    from matrix_core.protocol_library import load_keymaker_protocol_library

    protocol = load_keymaker_protocol_library().resolve(PROTOCOL_ID)
    n = len(acquisition["frequencies_cm"])
    selected = acquisition.get("mode_indices")
    complete = selected is None or len(selected) == n
    if project_cartesian is None:
        project_cartesian = complete
    if project_cartesian and not complete:
        raise ValueError("Cartesian curvature projection requires the complete modal gradient")
    if coordinate_map.size != n:
        raise ValueError("Quadraticization and frozen normal frame have different dimensions")
    origin = np.zeros(n)
    if not np.allclose(coordinate_map.forward(origin), origin, atol=1e-14) or not np.allclose(
        coordinate_map.covector_to_transformed(origin, np.ones(n)), np.ones(n), atol=1e-14
    ):
        raise ValueError("Sampling maps must have zero origin and unit anchor Jacobian")
    geometries = {}

    def realize(u):
        q = strict_inverse(coordinate_map, u)
        xyz = np.asarray(geometry_at_q(q), float)
        geometries[tuple(u)] = xyz
        return xyz

    evidence = acquire_curvilinear_cc_curvatures(
        geometry_at_q=realize, project_cartesian=False, **acquisition
    )
    cc = acquisition["coupled_cluster_energy_hartree"]
    base_energy = next(
        (
            point["energy_hartree"]
            for point in evidence["points"]
            if point["level"] == "CC" and point["mode_index_zero_based"] is None
        ),
        None,
    )
    for row in evidence["rows"]:
        mode = row["mode_index_zero_based"]
        curvature_u = row["curvature_hartree_per_q2"]
        slope_u = row["slope_hartree_per_q"]
        gradient = np.zeros(n)
        gradient[mode] = slope_u
        connection = coordinate_map.hessian_at_origin(gradient, np.zeros((n, n)))[mode, mode]
        row.update(
            curvature_hartree_per_u2=curvature_u,
            fast_curvature_hartree_per_u2=curvature_u,
            fast_slope_hartree_per_u=slope_u,
            slope_hartree_per_u=slope_u,
            connection_hartree_per_q2=float(connection),
            curvature_hartree_per_q2=float(curvature_u - connection),
            fast_curvature_hartree_per_q2=float(curvature_u - connection),
            fast_slope_hartree_per_q=float(slope_u),
            sampling_map=coordinate_map.kinds[mode],
        )
        if verify_cc_outer:
            h = row["inner_step_q"]
            if base_energy is None:
                base_energy = float(cc(realize(origin)))
            plus = origin.copy()
            plus[mode] = 2 * h
            minus = -plus
            ep, em = float(cc(realize(plus))), float(cc(realize(minus)))
            for u, energy in ((plus, ep), (minus, em)):
                xyz = np.ascontiguousarray(realize(u), dtype="<f8")
                evidence["points"].append(
                    dict(
                        level="CC",
                        mode_index_zero_based=mode,
                        q=float(u[mode]),
                        energy_hartree=energy,
                        geometry_sha256=hashlib.sha256(xyz.tobytes()).hexdigest(),
                    )
                )
            outer_h = (ep + em - 2 * base_energy) / (4 * h * h)
            outer_g = (ep - em) / (4 * h)
            inner_h = row["cc_inner_curvature_hartree_per_q2"]
            high_h = (4 * inner_h - outer_h) / 3
            high_g = (4 * slope_u - outer_g) / 3
            gradient[mode] = high_g
            high_connection = coordinate_map.hessian_at_origin(gradient, np.zeros((n, n)))[
                mode, mode
            ]
            row.update(
                cc_outer_curvature_hartree_per_u2=float(outer_h),
                cc_outer_slope_hartree_per_u=float(outer_g),
                cc_richardson_curvature_hartree_per_q2=float(high_h - high_connection),
                cc_richardson_slope_hartree_per_q=float(high_g),
                cc_richardson_curvature_hartree_per_u2=float(high_h),
                cc_richardson_slope_hartree_per_u=float(high_g),
                cc_richardson_physical_curvature_change=float(
                    high_h - high_connection - row["curvature_hartree_per_q2"]
                ),
            )
            row["curvature_hartree_per_u2"] = float(high_h)
            row["slope_hartree_per_u"] = float(high_g)
            row["curvature_hartree_per_q2"] = float(high_h - high_connection)
            row["slope_hartree_per_q"] = float(high_g)
            row["connection_hartree_per_q2"] = float(high_connection)
    if project_cartesian:
        _project_energy_curvatures(
            evidence["rows"], np.asarray(acquisition["masses_amu"], float),
            np.asarray(acquisition["cartesian_tangents_bohr"], float),
            geometry_at_q, include_fast=True,
        )
    for row in evidence["rows"]:
        row["inner_step_u"] = row.pop("inner_step_q")
        row["outer_step_u"] = row.pop("outer_step_q")
        row["cc_inner_curvature_hartree_per_u2"] = row.pop("cc_inner_curvature_hartree_per_q2")
        row["richardson_correction_hartree_per_u2"] = row.pop(
            "richardson_correction_hartree_per_q2"
        )
        row["tangent_step_at_anchor_bohr"] = row.pop("tangent_step_bohr")
        mode = row["mode_index_zero_based"]
        row["physical_inner_steps_q"] = []
        for sign in (-1, 1):
            u = np.zeros(n)
            u[mode] = sign * row["inner_step_u"]
            row["physical_inner_steps_q"].append(float(strict_inverse(coordinate_map, u)[mode]))
    for point in evidence["points"]:
        u = np.zeros(n)
        if point["mode_index_zero_based"] is not None:
            u[point["mode_index_zero_based"]] = point["q"]
        q = strict_inverse(coordinate_map, u)
        point["sampling_u"] = point.pop("q")
        point["physical_q_vector"] = q.tolist()
    evidence.update(
        schema="matrix.trinity.curvilinear_cc_curvatures.v2",
        protocol_id=PROTOCOL_ID,
        protocol_sha256=protocol.sha256,
        coordinates="frozen_curvilinear_q_sampled_in_quadraticized_u",
        returned_derivatives="physical frozen q, including force-dependent connection",
        quadraticization=dict(
            kinds=list(coordinate_map.kinds),
            alphas=coordinate_map.alphas.tolist(),
            periods=coordinate_map.periods.tolist(),
        ),
        cc_outer_check=bool(verify_cc_outer),
        derivative_evidence=(
            "CC inner/outer Richardson" if verify_cc_outer else "inner CC with DFT outer estimate"
        ),
        physical_kinetic_operator_unchanged=True,
    )
    evidence.pop("evidence_sha256", None)
    evidence["evidence_sha256"] = hashlib.sha256(
        json.dumps(evidence, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return evidence
