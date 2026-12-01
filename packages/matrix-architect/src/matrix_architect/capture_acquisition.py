"""Finite angular acquisition around electronically confirmed bound configurations.

Fragment and attachment-domain information is supplied by ORACLE/SMITH. This
module neither perceives chemistry nor launches electronic calculations.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class BoundAngularPair:
    source_index: int
    domain: int
    angle_radian: float
    axis: np.ndarray
    center_angstrom: np.ndarray
    geometries_angstrom: np.ndarray  # minus, plus
    linear_energy_estimates_hartree: np.ndarray
    angular_residual_hartree: float


def select_bound_angular_pairs(xyz, energies, gradients, model_gradients, *,
                              masses_amu, rotating_atoms, domain_ids,
                              required_domains, domain_owner,
                              validation_indices, binding_cutoff_hartree,
                              maximum_angle_radian=np.pi/18,
                              maximum_linear_change_fraction=.5,
                              minimum_angle_radian=1.e-5):
    """Select one symmetric angular pair per requested attachment domain.

    Centers must be retained training configurations with an already measured
    binding energy below the supplied negative cutoff. The rotation follows
    their largest angular force residual, around the fragment mass center.
    The first-order energy change and the native domain owner restrict the
    step. These restrictions are acquisition safeguards, not predictions or
    guarantees of the new QM energies. Excluded observations never select a
    center, direction, or step. Failure to fill a domain raises an error.
    """
    x = np.asarray(xyz, float)
    e = np.asarray(energies, float)
    g = np.asarray(gradients, float)
    mg = np.asarray(model_gradients, float)
    masses = np.asarray(masses_amu, float)
    atoms = np.asarray(rotating_atoms)
    domains = np.asarray(domain_ids)
    held = np.asarray(validation_indices, int)
    wanted = tuple(required_domains)
    if (x.ndim != 3 or x.shape[-1] != 3 or e.shape != (len(x),)
            or g.shape != x.shape or mg.shape != x.shape
            or masses.shape != (x.shape[1],) or np.any(masses <= 0)
            or atoms.ndim != 1 or len(atoms) < 2 or atoms.dtype.kind not in 'iu'
            or len(set(atoms)) != len(atoms) or np.any(atoms < 0)
            or np.any(atoms >= x.shape[1]) or domains.shape != e.shape
            or held.ndim != 1 or len(set(held)) != len(held)
            or np.any(held < 0) or np.any(held >= len(x))
            or not wanted or len(set(wanted)) != len(wanted)
            or not callable(domain_owner)
            or not np.isfinite(binding_cutoff_hartree) or binding_cutoff_hartree >= 0
            or not 0 < minimum_angle_radian <= maximum_angle_radian < np.pi
            or not 0 < maximum_linear_change_fraction < 1
            or not all(np.all(np.isfinite(v)) for v in (x, e, g, mg, masses))):
        raise ValueError('finite matching observations, fixed domains and angular budget required')
    excluded = set(held.tolist())
    candidates = {domain: [] for domain in wanted}
    for i in range(len(x)):
        domain = domains[i].item()
        if i in excluded or domain not in candidates or e[i] >= binding_cutoff_hartree:
            continue
        center = np.average(x[i, atoms], axis=0, weights=masses[atoms])
        lever_bohr = (x[i, atoms]-center)/.529177210903
        torque = np.cross(lever_bohr, mg[i, atoms]-g[i, atoms]).sum(axis=0)
        score = float(np.linalg.norm(torque))
        if score < 1.e-12:
            continue
        axis = torque/score
        velocity = np.cross(axis, lever_bohr)
        slope = float(np.sum(g[i, atoms]*velocity))
        angle = float(maximum_angle_radian)
        while angle >= minimum_angle_radian:
            if abs(slope*angle) > maximum_linear_change_fraction*abs(e[i]):
                angle /= 2
                continue
            geometries = []
            for sign in (-1, 1):
                displaced = x[i].copy()
                displaced[atoms] = center+Rotation.from_rotvec(sign*angle*axis).apply(
                    x[i, atoms]-center)
                if domain_owner(displaced) != domain:
                    break
                geometries.append(displaced)
            if len(geometries) == 2:
                candidates[domain].append(BoundAngularPair(
                    i, int(domain), angle, axis.copy(), center.copy(),
                    np.array(geometries), e[i]+np.array([-1., 1.])*angle*slope, score))
                break
            angle /= 2
    selected = []
    for domain in wanted:
        if not candidates[domain]:
            raise ValueError(f'no qualified bound angular pair in attachment domain {domain}')
        selected.append(max(candidates[domain], key=lambda v: v.angular_residual_hartree))
    return tuple(selected)


@dataclass(frozen=True)
class FluxAcquisitionBatch:
    """A finite fit batch and independent random controls on the remaining pool."""

    fit_indices: np.ndarray
    validation_indices: np.ndarray
    acquisition_scores: np.ndarray
    validation_inclusion_probabilities: np.ndarray
    domain_ids: np.ndarray
    seed: int


def select_flux_disagreement_batch(
    committee_contributions,
    domain_ids,
    *,
    fit_per_domain,
    validation_per_domain,
    native_distances,
    minimum_distance,
    seed,
    active_bins=None,
):
    """Select a fixed budget using actual weighted flux-integrand disagreement.

    Contributions have shape (models, configurations, flux bins), already
    including the quadrature measure supplied by the kinetic owner. Neither
    exploratory GA/MC/MD densities nor unweighted energy errors replace it.
    A supplied native distance handles symmetry and coordinate conventions.

    Fit points are fixed before random validation points are drawn. Validation
    is uniform without replacement within each remaining attachment domain;
    no QM labels enter either choice. This permits a finite-population residual
    correction after fitting, without using validation values to select models.
    """
    c = np.asarray(committee_contributions, float)
    domains = np.asarray(domain_ids)
    if (
        c.ndim != 3
        or c.shape[0] < 2
        or not c.shape[1]
        or not c.shape[2]
        or domains.shape != (c.shape[1],)
        or domains.dtype.kind not in "iu"
        or np.any(domains < 0)
        or not np.all(np.isfinite(c))
        or np.any(c < 0)
        or not isinstance(fit_per_domain, int)
        or fit_per_domain < 1
        or not isinstance(validation_per_domain, int)
        or validation_per_domain < 2
        or not isinstance(seed, int)
        or seed < 0
        or not callable(native_distances)
        or not np.isfinite(minimum_distance)
        or minimum_distance < 0
    ):
        raise ValueError(
            "finite nonnegative weighted fluxes, native owners and a fixed budget required"
        )
    active = np.ones(c.shape[2], bool) if active_bins is None else np.asarray(active_bins)
    if active.shape != (c.shape[2],) or active.dtype.kind != "b" or not np.any(active):
        raise ValueError("explicit nonempty active flux bins required")
    total = c.mean(0).sum(0)
    if np.any(total[active] <= 0):
        raise ValueError("active flux bins must have nonzero committee flux")
    score = np.max(c[:, :, active].std(0, ddof=1) / total[active][None], axis=1)
    unique = np.unique(domains)
    selected = []
    for owner in unique:
        if np.sum(domains == owner) < fit_per_domain + validation_per_domain:
            raise ValueError("candidate pool cannot fill the declared domain budget")
    # No random draw affects the fit-point selection or the model support.
    for _ in range(fit_per_domain):
        for owner in unique:
            candidates = np.array(
                [i for i in np.flatnonzero(domains == owner) if i not in selected]
            )
            if selected:
                allowed = []
                for i in candidates:
                    distance = np.asarray(
                        native_distances(int(i), np.asarray(selected, int)), float
                    )
                    if (
                        distance.shape != (len(selected),)
                        or not np.all(np.isfinite(distance))
                        or np.any(distance < 0)
                    ):
                        raise ValueError("finite nonnegative native distances required")
                    if np.all(distance >= minimum_distance):
                        allowed.append(i)
                candidates = np.asarray(allowed, int)
            if not len(candidates):
                raise ValueError("native diversity restriction cannot fill the finite fit budget")
            selected.append(int(candidates[np.argmax(score[candidates])]))
    rng = np.random.default_rng(seed)
    validation = []
    probability = []
    for owner in unique:
        remaining = np.array([i for i in np.flatnonzero(domains == owner) if i not in selected])
        chosen = rng.choice(remaining, validation_per_domain, replace=False)
        validation.extend(chosen.tolist())
        probability.extend([validation_per_domain / len(remaining)] * len(chosen))
    return FluxAcquisitionBatch(
        np.asarray(selected, int),
        np.asarray(validation, int),
        score,
        np.asarray(probability),
        domains.copy(),
        seed,
    )


def stratified_flux_residual_correction(
    surrogate_contributions,
    domain_ids,
    *,
    known_indices,
    known_qm_contributions,
    validation_indices,
    validation_qm_contributions,
):
    """Estimate the QM flux of one fixed quadrature pool, conditional on its fit.

    The known set includes the adaptively acquired fit points. The independent
    validation subset is uniform without replacement in each remaining domain
    and is never used in fitting. Summing known residuals exactly and estimating
    remaining residual totals gives an unbiased finite-pool correction for a
    model fixed independently of the validation values and subset selection.
    The returned sampling error excludes outer quadrature discretization error.
    """
    s = np.asarray(surrogate_contributions, float)
    d = np.asarray(domain_ids)
    known = np.asarray(known_indices)
    held = np.asarray(validation_indices)
    qk = np.asarray(known_qm_contributions, float)
    qh = np.asarray(validation_qm_contributions, float)
    if (
        s.ndim != 2
        or not len(s)
        or not s.shape[1]
        or d.shape != (len(s),)
        or d.dtype.kind not in "iu"
        or np.any(d < 0)
        or known.ndim != 1
        or held.ndim != 1
        or known.dtype.kind not in "iu"
        or held.dtype.kind not in "iu"
        or len(set(known)) != len(known)
        or len(set(held)) != len(held)
        or set(known) & set(held)
        or np.any(known < 0)
        or np.any(known >= len(s))
        or np.any(held < 0)
        or np.any(held >= len(s))
        or qk.shape != (len(known), s.shape[1])
        or qh.shape != (len(held), s.shape[1])
        or any(not np.all(np.isfinite(a)) or np.any(a < 0) for a in (s, qk, qh))
    ):
        raise ValueError(
            "matching finite fluxes and disjoint known/random validation sets required"
        )
    correction = (qk - s[known]).sum(0)
    variance = np.zeros(s.shape[1])
    strata = []
    for owner in np.unique(d):
        population = np.setdiff1d(np.flatnonzero(d == owner), known)
        selected = np.flatnonzero(d[held] == owner)
        m = len(selected)
        N = len(population)
        if not N:
            continue
        if m < min(2, N):
            raise ValueError(
                "two random controls per remaining domain or a complete census required"
            )
        delta = qh[selected] - s[held[selected]]
        correction += N * delta.mean(0)
        if m < N:
            variance += N * N * (1 - m / N) * delta.var(0, ddof=1) / m
        strata.append(dict(domain=int(owner), remaining_population=N, random_controls=m))
    baseline = s.sum(0)
    return dict(
        surrogate_flux=baseline,
        estimated_qm_flux=baseline + correction,
        correction=correction,
        conditional_standard_error=np.sqrt(variance),
        strata=strata,
        error_scope="random QM subset conditional on the fixed quadrature pool; outer quadrature error excluded",
        validation_values_used_for_fit=False,
    )
