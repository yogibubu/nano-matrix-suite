"""Targeted spectroscopic sampling on physical curvilinear coordinates.

The harmonic/cubic reference plans geometry acquisition before any fit or
experimental comparison. Sampling maps change point placement, not the
physical nuclear Hamiltonian. All public inversions reject branch scaling.
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
from scipy.special import eval_genlaguerre
from scipy.integrate import cumulative_trapezoid
from matrix_gf.harmonic import CM_PER_HARTREE as CM

PROTOCOL_ID = "trinity-targeted-coordinate-sampling.v1"


def targeted_stretch_domain(
    *,
    equilibrium_bohr,
    mass_electron,
    second_hartree_bohr2,
    third_hartree_bohr3,
    maximum_v,
    tail_probability=1e-8,
    guard_levels=1,
    point_count=6,
):
    if (
        not np.isfinite(
            [equilibrium_bohr, mass_electron, second_hartree_bohr2, third_hartree_bohr3]
        ).all()
        or equilibrium_bohr <= 0
        or mass_electron <= 0
        or isinstance(maximum_v, bool)
        or not isinstance(maximum_v, int)
        or maximum_v < 1
        or isinstance(guard_levels, bool)
        or not isinstance(guard_levels, int)
        or guard_levels < 0
        or isinstance(point_count, bool)
        or not isinstance(point_count, int)
        or point_count < 6
        or not 0 < tail_probability < 1
        or second_hartree_bohr2 <= 0
        or third_hartree_bohr3 >= 0
    ):
        raise ValueError(
            "Physical stretching reference, requested v and explicit point budget required"
        )
    r0 = equilibrium_bohr
    mass = mass_electron
    k2 = second_hartree_bohr2
    k3 = third_hartree_bohr3
    omega = np.sqrt(k2 / mass)
    ell = 1 / np.sqrt(mass * omega)
    alpha = -k3 / (3 * k2)
    De = k2 / (2 * alpha**2)
    lam = np.sqrt(2 * mass * De) / alpha
    vdesign = maximum_v + guard_levels
    if vdesign + 0.5 >= lam:
        raise ValueError("Requested guard level reaches the planning dissociation threshold")
    # Integrate an analytic Morse density and an independent harmonic envelope.
    # The broad integration interval is used only by the analytic planning models.
    q = np.linspace(-max(12 * ell, 6 / alpha), max(30 * ell, 12 / alpha), 120001)
    R = r0 + q
    yy = 2 * lam * np.exp(np.clip(-alpha * q, -700, 700))
    perlevel = []
    for v in range(vdesign + 1):
        beta = 2 * lam - 2 * v - 1
        Lag = eval_genlaguerre(v, beta, yy)
        logp = beta * np.log(yy) - yy + 2 * np.log(np.maximum(abs(Lag), 1e-300))
        logp -= np.max(logp)
        density = np.exp(logp)
        c = cumulative_trapezoid(density, q, initial=0)
        c /= c[-1]
        low = float(np.interp(tail_probability / 2, c, R))
        high = float(np.interp(1 - tail_probability / 2, c, R))
        # Hermite oscillator density, sampled with the same quantitative tail gate.
        from scipy.special import eval_hermite

        z = q / ell
        H = eval_hermite(v, z)
        lh = -z * z + 2 * np.log(np.maximum(abs(H), 1e-300))
        lh -= max(lh)
        ch = cumulative_trapezoid(np.exp(lh), q, initial=0)
        ch /= ch[-1]
        hl = float(np.interp(tail_probability / 2, ch, R))
        hh = float(np.interp(1 - tail_probability / 2, ch, R))
        perlevel.append(dict(v=v, Morse_bounds_bohr=[low, high], harmonic_bounds_bohr=[hl, hh]))
    lo = min(p["Morse_bounds_bohr"][0] for p in perlevel)
    hi = max(max(p["Morse_bounds_bohr"][1], p["harmonic_bounds_bohr"][1]) for p in perlevel)
    if lo <= 0:
        raise ValueError(
            "Planning bound reaches nonphysical R; explicit short-range core design required"
        )
    # Six points include both wavefunction bounds and the known minimum.
    # Two compressed and three elongated radii span each inverse-distance branch;
    # no point is selected from a trial fit. The softer side gets more samples.
    xlo, xhi = 1 - r0 / lo, 1 - r0 / hi
    left_count = (point_count - 1) // 2
    right_count = point_count - 1 - left_count
    nodes = np.r_[np.linspace(xlo, 0, left_count + 1)[:-1], np.linspace(0, xhi, right_count + 1)]
    radii = r0 / (1 - nodes)
    return dict(
        schema="xh.targeted_radial_acquisition.v1",
        maximum_v=maximum_v,
        planning_guard_levels=guard_levels,
        tail_probability=tail_probability,
        equilibrium_bohr=r0,
        harmonic_cm=omega * CM,
        oscillator_length_bohr=ell,
        planning_Morse_alpha_bohr_inverse=alpha,
        planning_Morse_depth_cm=De * CM,
        planning_Morse_lambda=lam,
        domain_bohr=[lo, hi],
        domain_ratios=[lo / r0, hi / r0],
        point_count=len(radii),
        radii_bohr=radii.tolist(),
        radii_ratios=(radii / r0).tolist(),
        x_inverse_distance=nodes.tolist(),
        per_level_planning_bounds=perlevel,
        selection_uses_experiment=False,
        selection_uses_trial_fit=False,
        purpose="Geometry acquisition plan; no fitted potential or variational prediction is certified by this design",
    )


def quadraticized_map(kinds, *, alphas=None, periods=None):
    """Reuse the Morse/Gaussian/periodic maps used by LINK.

    Alpha has inverse native-coordinate units; periods have native units.
    Each coordinate is transformed separately, without mixing primitives.
    """
    from matrix_link.quadraticized_coordinates import QuadraticizedCoordinateMap

    kinds = tuple(kinds)
    n = len(kinds)
    alpha = np.ones(n) if alphas is None else np.asarray(alphas, float)
    period = np.zeros(n) if periods is None else np.asarray(periods, float)
    return QuadraticizedCoordinateMap(kinds, 1 / alpha, period, alpha)


def strict_inverse(mapping, values):
    """Preserve the requested sample exactly; optimizer trust scaling is forbidden."""
    result, factor = mapping.inverse(values)
    if factor != 1.0:
        raise ValueError("Requested sampling point leaves the quadraticized branch")
    if not np.allclose(mapping.forward(result), values, rtol=1e-11, atol=1e-12):
        raise ValueError("Sampling coordinate inverse failed its round trip")
    return result


def interval_nodes(mapping, lower, upper, *, count=6):
    """Place a fixed budget on the two branches around the reference.

    Bounds are physical displacements, selected before the fit. Periodic
    variables use separate monotone branches; the full circle can instead use
    periodic_nodes, which explicitly retains the complete period.
    """
    if mapping.size != 1 or not np.isfinite([lower, upper]).all() or not lower < 0 < upper:
        raise ValueError("Require one coordinate and finite bounds around its reference")
    if isinstance(count, bool) or not isinstance(count, int) or count < 3:
        raise ValueError("An explicit point budget of at least three is required")
    if mapping.kinds[0] == "periodic":
        half = mapping.periods[0] / 2
        if lower <= -half or upper >= half:
            raise ValueError("Use periodic_nodes for the full period; this map is one branch")
    low = float(mapping.forward([lower])[0])
    high = float(mapping.forward([upper])[0])
    if not low < 0 < high:
        raise ValueError("The requested interval does not lie on a monotone map branch")
    left = (count - 1) // 2
    right = count - 1 - left
    transformed = np.r_[np.linspace(low, 0, left + 1)[:-1], np.linspace(0, high, right + 1)]
    physical = np.array([strict_inverse(mapping, [value])[0] for value in transformed])
    physical[[0, -1]] = lower, upper
    return dict(
        physical_nodes=physical.tolist(),
        transformed_nodes=transformed.tolist(),
        count=count,
        kind=mapping.kinds[0],
        lower=lower,
        upper=upper,
        alphas=mapping.alphas.tolist(),
        periods=mapping.periods.tolist(),
        branch_scaling_used=False,
    )


def periodic_nodes(period, *, count):
    """Cover the complete periodic coordinate with unique, uniform phase points."""
    if not np.isfinite(period) or period <= 0 or isinstance(count, bool) or count < 3:
        raise ValueError("Require a positive period and at least three points")
    values = (np.arange(int(count)) / int(count)) * period
    values = (values + period / 2) % period - period / 2
    return dict(
        physical_nodes=sorted(values.tolist()),
        period=float(period),
        count=int(count),
        full_period=True,
        duplicate_endpoint=False,
    )


def inverse_kinetic_metric(mapping, physical_displacement, physical_metric):
    """Transform the physical contravariant kinetic metric G_u = J G_q J^T."""
    g = np.asarray(physical_metric, float)
    if (
        g.shape != (mapping.size, mapping.size)
        or not np.isfinite(g).all()
        or not np.allclose(g, g.T, atol=1e-12)
        or np.linalg.eigvalsh(g)[0] <= 0
    ):
        raise ValueError("Require the physical positive kinetic metric in the same chart")
    jacobian = 1 / mapping.covector_to_transformed(physical_displacement, np.ones(mapping.size))
    return jacobian[:, None] * g * jacobian[None, :]


def plan_stretch_sampling(*, sampling_variable="inverse_distance", **reference):
    """Versioned stretching acquisition; no electronic job or DVR is launched."""
    domain = targeted_stretch_domain(**reference)
    if sampling_variable == "inverse_distance":
        nodes = domain["radii_bohr"]
    elif sampling_variable == "quadraticized":
        mapping = quadraticized_map(
            ("morse",), alphas=[domain["planning_Morse_alpha_bohr_inverse"]]
        )
        re = domain["equilibrium_bohr"]
        selected = interval_nodes(
            mapping,
            domain["domain_bohr"][0] - re,
            domain["domain_bohr"][1] - re,
            count=domain["point_count"],
        )
        nodes = (re + np.array(selected["physical_nodes"])).tolist()
        domain["quadraticized_nodes_bohr"] = selected["transformed_nodes"]
    else:
        raise ValueError("Sampling variable must be inverse_distance or quadraticized")
    nodes[0], nodes[-1] = domain["domain_bohr"]
    domain.update(
        protocol_id=PROTOCOL_ID,
        sampling_variable=sampling_variable,
        radii_bohr=nodes,
        radii_ratios=(np.array(nodes) / domain["equilibrium_bohr"]).tolist(),
    )
    domain["plan_sha256"] = hashlib.sha256(
        json.dumps(domain, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return domain
