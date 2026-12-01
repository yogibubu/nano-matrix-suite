"""Finite integer-state Wang--Landau density of states for a quadratic energy."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, comb
from importlib.util import find_spec

import numpy as np

@dataclass(frozen=True)
class QuantumWangLandauDOS:
    requested_max_total_quanta: int
    max_total_quanta: int
    truncated_by_positive_energy: bool
    state_count: int
    walkers: int
    device: str
    precision: str
    energy_bin_edges_cm: np.ndarray
    density_of_states: np.ndarray
    visited_bins: np.ndarray
    visited_walkers_per_bin: np.ndarray
    histogram: np.ndarray
    ground_bin_state_count: float
    ground_bin_isolated: bool
    final_log_modification_factor: float
    refinement_count: int
    one_over_t_active: bool
    acceptance_rate: float
    inverse_temperatures: np.ndarray
    partition_sums: np.ndarray
    first_energy_sums: np.ndarray
    second_energy_sums: np.ndarray


def _energy_cm(state: np.ndarray, fundamentals: np.ndarray, x_matrix: np.ndarray,
               mode_levels: np.ndarray | None = None) -> float:
    if mode_levels is not None:
        off_diagonal = x_matrix - np.diag(np.diag(x_matrix))
        return float(np.sum(mode_levels[np.arange(len(state)), state])
                     + 0.5 * state @ off_diagonal @ state)
    return float(
        fundamentals @ state
        + np.diag(x_matrix) @ (state * (state - 1))
        + 0.5 * state @ (x_matrix - np.diag(np.diag(x_matrix))) @ state
    )




def _normalize_integer_dos(log_density, visits, count, ground_isolated):
    """Normalize with exact counts; use the known isolated ground state as anchor."""
    active = visits > 0
    density = np.zeros_like(log_density, dtype=float)
    if ground_isolated:
        active = active.copy()
        active[0] = False
        density[0] = 1.
        normalization = count-1
    else:
        normalization = count
    if np.any(active):
        weights = np.exp(log_density[active]-np.max(log_density[active]))
        density[active] = normalization*weights/np.sum(weights)
    elif normalization:
        raise ValueError("no excited bin visited; increase sampling steps")
    return density

def _cubic_terms(y):
    """Unique falling-factorial monomials of symmetric third derivative Y."""
    from itertools import combinations_with_replacement
    from math import factorial
    if y is None:
        return ()
    return tuple((key, float(y[key]) / np.prod([factorial(key.count(i)) for i in set(key)]))
                 for key in combinations_with_replacement(range(len(y)), 3) if y[key])


def _cubic_energy(state, terms):
    result = 0.
    for key, coefficient in terms:
        value = coefficient
        seen = {}
        for i in key:
            value *= state[i] - seen.get(i, 0)
            seen[i] = seen.get(i, 0) + 1
        result += value
    return result


def _certified_polynomial_cutoff(fundamentals, x_matrix, y, requested, mode_levels=None):
    """Complete shells with a sufficient strictly positive increment bound.

    Delta_i E_Y = (1/2) sum_jk Y_ijk n_j(n_k-delta_jk).
    All falling-factorial weights are nonnegative. Their sum is N(N-1),
    providing a conservative bound without enumerating the shell.
    """
    if y is None:
        return (_certified_quanta_cutoff(fundamentals, x_matrix, requested)
                if mode_levels is None else _tabulated_domain_cutoff(mode_levels, x_matrix, requested))
    off = x_matrix - np.diag(np.diag(x_matrix))
    def certified(n):
        cross = (n - 1) * np.minimum(0., np.min(off, axis=1))
        if mode_levels is None:
            base = fundamentals + (n - 1) * np.minimum(0., 2 * np.diag(x_matrix))
        else:
            base = np.min(np.diff(mode_levels, axis=1)[:, :n], axis=1)
        lower = base + cross + .5 * (n-1) * max(0, n-2) * np.minimum(0., np.min(y, axis=(1, 2)))
        return np.all(lower > 0)
    low, high = 0, requested
    while low < high:
        middle = (low + high + 1) // 2
        if certified(middle):
            low = middle
        else:
            high = middle - 1
    if not low:
        raise ValueError("no positive first excitation in the polynomial domain")
    n = low
    if mode_levels is None:
        upper = n * float(np.max(fundamentals)) + n*(n-1)*max(0., float(np.max(np.diag(x_matrix))))
    else:
        upper = n * float(np.max(np.diff(mode_levels, axis=1)[:, :n]))
    upper += .5*n*n*max(0., float(np.max(off)))
    upper += n*(n-1)*max(0,n-2)*max(0., float(np.max(y)))/6
    return n, float(np.nextafter(upper, np.inf))

def _tabulated_domain_cutoff(
    mode_levels: np.ndarray, x_matrix: np.ndarray, requested: int,
) -> tuple[int, float]:
    """Certify increasing energies for every state in each complete shell."""
    off_diagonal = x_matrix - np.diag(np.diag(x_matrix))
    increments = np.diff(mode_levels, axis=1)
    for cutoff in range(requested, 0, -1):
        cross = (cutoff - 1) * np.minimum(
            0.0, np.min(off_diagonal, axis=1),
        )
        if np.all(np.min(increments[:, :cutoff], axis=1) + cross > 0):
            upper = (
                cutoff * float(np.max(increments[:, :cutoff]))
                + 0.5 * cutoff**2 * max(0.0, float(np.max(off_diagonal)))
            )
            return cutoff, float(np.nextafter(upper, np.inf))
    raise ValueError("no positive first excitation in the tabulated domain")


def _positive_domain_upper_bound(
    fundamentals: np.ndarray, x_matrix: np.ndarray, max_quanta: int,
) -> float:
    """Check a sufficient positivity condition and bound every state energy."""
    diagonal = np.diag(x_matrix)
    off_diagonal = x_matrix - np.diag(diagonal)
    for mode, fundamental in enumerate(fundamentals):
        minimum_step = (
            fundamental
            + (max_quanta - 1) * min(0.0, 2 * diagonal[mode])
            + (max_quanta - 1) * min(0.0, float(np.min(off_diagonal[mode])))
        )
        if minimum_step <= 0:
            raise ValueError(
                "the finite effective-x domain is not certified positive; "
                "reduce max_total_quanta"
            )
    upper = (
        max_quanta * float(np.max(fundamentals))
        + max_quanta * (max_quanta - 1) * max(0.0, float(np.max(diagonal)))
        + 0.5 * max_quanta**2 * max(0.0, float(np.max(off_diagonal)))
    )
    return float(np.nextafter(upper, np.inf))


def _certified_quanta_cutoff(
    fundamentals: np.ndarray, x_matrix: np.ndarray, requested: int,
) -> tuple[int, float]:
    """Keep complete shells only while every quantum addition raises energy."""
    diagonal = np.diag(x_matrix)
    off_diagonal = x_matrix - np.diag(diagonal)
    slopes = np.minimum(0, 2 * diagonal) + np.minimum(
        0, np.min(off_diagonal, axis=1),
    )
    cutoff = requested
    for fundamental, slope in zip(fundamentals, slopes, strict=True):
        if slope < 0:
            cutoff = min(cutoff, ceil(fundamental / -slope))
    # Correct a possible one-shell floating-point rounding at the boundary.
    while cutoff > 0:
        try:
            return cutoff, _positive_domain_upper_bound(fundamentals, x_matrix, cutoff)
        except ValueError:
            cutoff -= 1
    raise ValueError("no positive first excitation in the HDCPT2 domain")


def _parallel_walkers(
    fundamentals: np.ndarray, x_matrix: np.ndarray, moves: np.ndarray,
    inverse_temperature: np.ndarray, *,
    mode_levels: np.ndarray | None,
    y_tensor: np.ndarray | None,
    max_quanta: int, energy_bins: int, edge_max: float,
    steps: int, walkers: int, device: str, precision: str,
    flatness_fraction: float, minimum_visits_per_bin: int,
    check_interval: int, seed: int,
    excluded_moment_states: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, bool, float,
           np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Run independent WL biases on batched CPU/GPU walkers without races."""
    if device == "cpu" and precision == "float64" and find_spec("numba") is not None:
        from ._quantum_wl_cpu import independent_cpu_walkers
        terms = _cubic_terms(y_tensor)
        keys = np.array([key for key, _ in terms], np.int64).reshape(-1,3)
        coefficients = np.array([c for _, c in terms],float)
        levels = np.empty((len(fundamentals),0)) if mode_levels is None else mode_levels
        bias_np, total_np, moments, factor_np, refinement_np, one_t_np, accepted_np = independent_cpu_walkers(
            fundamentals, x_matrix, levels, keys, coefficients, moves, inverse_temperature,
            max_quanta, energy_bins, edge_max, steps, walkers, flatness_fraction,
            minimum_visits_per_bin, check_interval, seed, excluded_moment_states)
        active_np = total_np > 0
        state_count = comb(len(fundamentals)+max_quanta,max_quanta)
        walker_dos = np.zeros_like(bias_np)
        for walker in range(walkers):
            walker_dos[walker] = _normalize_integer_dos(bias_np[walker],total_np[walker],
                state_count,edge_max/energy_bins <= np.min(fundamentals))
        ratios = np.divide(walker_dos[:,:,None],total_np[:,:,None],
                           out=np.zeros_like(moments[0]),where=total_np[:,:,None]>0)
        isolated = edge_max/energy_bins <= np.min(fundamentals)
        if isolated:
            ratios[:,0,:] = 0.
        sums = [np.mean(np.sum(ratios*m,axis=1),axis=0) for m in moments]
        if isolated and not (excluded_moment_states is not None
                and np.any(np.all(excluded_moment_states == 0, axis=1))):
            sums[0] += 1.  # exact ground contribution, even if a walker did not revisit it
        return (np.mean(walker_dos,axis=0),np.any(active_np,axis=0),np.sum(total_np,axis=0),
                float(np.max(factor_np)),int(np.min(refinement_np)),bool(np.all(one_t_np)),
                float(np.sum(accepted_np)/(walkers*steps)),*sums,np.sum(active_np,axis=0),"cpu")
    if excluded_moment_states is not None:
        raise RuntimeError("mixed-sector moments require the compiled CPU float64 backend")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("parallel quantum Wang-Landau requires matrix-sentinel[cpu] or matrix-sentinel[gpu]") from exc
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if device not in {"cpu", "cuda", "mps"}:
        raise ValueError("device must be cpu, cuda, mps, or auto")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    if precision == "float64" and device == "mps":
        raise ValueError("MPS does not support FP64; select float32")
    dtype = torch.float32 if precision == "float32" else torch.float64
    torch_device = torch.device(device)
    generator = torch.Generator(device=torch_device).manual_seed(seed)
    rows = torch.arange(walkers, device=torch_device)
    move_table = torch.as_tensor(moves, dtype=torch.int64, device=torch_device)
    add_mask = np.any(moves > 0, axis=1)
    remove_mask = np.any(moves < 0, axis=1)
    add_index = torch.as_tensor(np.argmax(moves > 0, axis=1), device=torch_device)
    remove_index = torch.as_tensor(np.argmax(moves < 0, axis=1), device=torch_device)
    has_add = torch.as_tensor(add_mask, device=torch_device)
    has_remove = torch.as_tensor(remove_mask, device=torch_device)
    fundamental_t = torch.as_tensor(fundamentals, dtype=dtype, device=torch_device)
    diagonal_t = torch.as_tensor(np.diag(x_matrix).copy(), dtype=dtype, device=torch_device)
    off_t = torch.as_tensor(
        x_matrix - np.diag(np.diag(x_matrix)), dtype=dtype, device=torch_device,
    )
    level_t = (None if mode_levels is None else
               torch.as_tensor(mode_levels, dtype=dtype, device=torch_device))
    cubic_terms = _cubic_terms(y_tensor)
    cubic_indices = (torch.as_tensor([key for key, _ in cubic_terms], dtype=torch.int64, device=torch_device)
                     if cubic_terms else None)
    cubic_coeff = (torch.as_tensor([c for _, c in cubic_terms], dtype=dtype, device=torch_device)
                   if cubic_terms else None)
    cubic_offsets = (torch.as_tensor([[key[:k].count(key[k]) for k in range(3)]
                                      for key, _ in cubic_terms], dtype=dtype, device=torch_device)
                     if cubic_terms else None)
    def cubic_values(occupations):
        return torch.prod(occupations[:, cubic_indices].to(dtype) - cubic_offsets, dim=2) @ cubic_coeff
    beta = torch.as_tensor(inverse_temperature, dtype=dtype, device=torch_device)
    state = torch.zeros((walkers, len(fundamentals)), dtype=torch.int64, device=torch_device)
    energy = torch.zeros(walkers, dtype=dtype, device=torch_device)
    current_bin = torch.zeros(walkers, dtype=torch.int64, device=torch_device)
    bias = torch.zeros((walkers, energy_bins), dtype=dtype, device=torch_device)
    histogram = torch.zeros((walkers, energy_bins), dtype=torch.int64, device=torch_device)
    total = torch.zeros_like(histogram)
    moment_shape = (walkers, energy_bins, len(inverse_temperature))
    boltzmann = torch.zeros(moment_shape, dtype=dtype, device=torch_device)
    first = torch.zeros_like(boltzmann)
    second = torch.zeros_like(boltzmann)
    factor = torch.ones(walkers, dtype=dtype, device=torch_device)
    one_over_t = torch.zeros(walkers, dtype=torch.bool, device=torch_device)
    refinements = torch.zeros(walkers, dtype=torch.int64, device=torch_device)
    accepted = torch.zeros(walkers, dtype=torch.int64, device=torch_device)
    # Random draws are produced in blocks on the target device. The inner loop
    # does not copy walker states or energies back to the host.
    block_size = 1024
    for block_start in range(0, steps, block_size):
        count = min(block_size, steps - block_start)
        if len(fundamentals) > 1:
            singles = 2 * len(fundamentals)
            single_draws = torch.randint(
                singles, (count, walkers), generator=generator, device=torch_device,
            )
            transfer_draws = torch.randint(
                singles, len(moves), (count, walkers),
                generator=generator, device=torch_device,
            )
            move_draws = torch.where(
                torch.rand((count, walkers), generator=generator, device=torch_device) < 0.5,
                single_draws, transfer_draws,
            )
        else:
            move_draws = torch.randint(
                len(moves), (count, walkers), generator=generator, device=torch_device,
            )
        log_draws = torch.log(torch.rand(
            (count, walkers), generator=generator, device=torch_device, dtype=dtype,
        ).clamp_min(torch.finfo(dtype).tiny))
        for offset in range(count):
            step = block_start + offset + 1
            chosen_move = move_draws[offset]
            candidate = state + move_table[chosen_move]
            valid = torch.all(candidate >= 0, dim=1) & (
                torch.sum(candidate, dim=1) <= max_quanta
            )
            if len(fundamentals) <= 8:
                occupied = candidate.to(dtype)
                if level_t is None:
                    candidate_energy = (
                        occupied @ fundamental_t
                        + (occupied * (occupied - 1)) @ diagonal_t
                        + 0.5 * torch.sum((occupied @ off_t) * occupied, dim=1)
                    )
                else:
                    safe = candidate.clamp(0, max_quanta)
                    candidate_energy = (
                        torch.sum(level_t[torch.arange(len(fundamentals),
                            device=torch_device)[None, :], safe], dim=1)
                        + 0.5 * torch.sum((occupied @ off_t) * occupied, dim=1)
                    )
            else:
                add = add_index[chosen_move]
                remove = remove_index[chosen_move]
                occupied = state.to(dtype)
                add_field = torch.sum(occupied * off_t[add], dim=1)
                remove_field = torch.sum(occupied * off_t[remove], dim=1)
                if level_t is None:
                    addition = (
                        fundamental_t[add] + 2 * diagonal_t[add] * occupied[rows, add]
                        + add_field
                    ) * has_add[chosen_move]
                    removal = (
                        -fundamental_t[remove]
                        - 2 * diagonal_t[remove] * (occupied[rows, remove] - 1)
                        - remove_field
                    ) * has_remove[chosen_move]
                else:
                    count_add = state[rows, add]
                    count_remove = state[rows, remove]
                    addition = (
                        level_t[add, (count_add + 1).clamp(max=max_quanta)]
                        - level_t[add, count_add] + add_field
                    ) * has_add[chosen_move]
                    removal = (
                        level_t[remove, (count_remove - 1).clamp(min=0)]
                        - level_t[remove, count_remove] - remove_field
                    ) * has_remove[chosen_move]
                transfer = (
                    off_t[add, remove]
                    * (has_add[chosen_move] & has_remove[chosen_move])
                )
                candidate_energy = energy + addition + removal - transfer
            if cubic_terms:
                # Sparse unique monomials; shared batched device tensors, no dense Y contraction.
                candidate_energy += cubic_values(candidate)
                if len(fundamentals) > 8:
                    candidate_energy -= cubic_values(state)
            candidate_energy = torch.where(torch.sum(candidate, dim=1) == 0,
                                           torch.zeros_like(candidate_energy), candidate_energy)
            candidate_bin = torch.clamp(
                torch.floor(candidate_energy * (energy_bins / edge_max)).to(torch.int64),
                0, energy_bins - 1,
            )
            valid = valid & (candidate_energy >= 0) & (candidate_energy < edge_max)
            log_ratio = bias[rows, current_bin] - bias[rows, candidate_bin]
            take = valid & (log_draws[offset] < torch.minimum(
                log_ratio, torch.zeros_like(log_ratio),
            ))
            state = torch.where(take[:, None], candidate, state)
            energy = torch.where(take, candidate_energy, energy)
            current_bin = torch.where(take, candidate_bin, current_bin)
            accepted += take.to(torch.int64)
            new_bin = total[rows, current_bin] == 0
            histogram = torch.where(new_bin[:, None], torch.zeros_like(histogram), histogram)
            histogram[rows, current_bin] += 1
            total[rows, current_bin] += 1
            bias[rows, current_bin] += factor
            weights = torch.exp(-energy[:, None] * beta[None, :])
            boltzmann[rows, current_bin] += weights
            first[rows, current_bin] += weights * energy[:, None]
            second[rows, current_bin] += weights * energy[:, None] ** 2
            active = total > 0
            active_count = torch.sum(active, dim=1)
            factor = torch.where(one_over_t, active_count.to(dtype) / step, factor)
            if step % check_interval == 0:
                # Keep the FP32 bias near zero; only bias differences matter.
                bias -= bias[:, :1].clone()
                counts = torch.where(active, histogram, torch.iinfo(torch.int64).max)
                minimum = torch.min(counts, dim=1).values
                mean = torch.sum(histogram, dim=1) / active_count
                flat = (~one_over_t) & (minimum >= minimum_visits_per_bin) & (
                    minimum >= flatness_fraction * mean
                )
                factor = torch.where(flat, factor * 0.5, factor)
                histogram = torch.where(flat[:, None], torch.zeros_like(histogram), histogram)
                refinements += flat.to(torch.int64)
                one_over_t |= flat & (factor <= active_count.to(dtype) / step)
                factor = torch.where(one_over_t, active_count.to(dtype) / step, factor)

    bias_np = bias.cpu().numpy().astype(float)
    total_np = total.cpu().numpy()
    boltzmann_np = boltzmann.cpu().numpy().astype(float)
    first_np = first.cpu().numpy().astype(float)
    second_np = second.cpu().numpy().astype(float)
    active_np = total_np > 0
    state_count = comb(len(fundamentals) + max_quanta, max_quanta)
    walker_dos = np.zeros_like(bias_np)
    for walker in range(walkers):
        walker_dos[walker] = _normalize_integer_dos(bias_np[walker],total_np[walker],
            state_count,edge_max/energy_bins <= np.min(fundamentals))
    ratios = np.divide(
        walker_dos[:, :, None], total_np[:, :, None],
        out=np.zeros_like(boltzmann_np), where=total_np[:, :, None] > 0,
    )
    isolated = edge_max/energy_bins <= np.min(fundamentals)
    if isolated:
        ratios[:,0,:] = 0.
    sums = np.mean(np.sum(ratios * boltzmann_np, axis=1), axis=0)
    if isolated:
        sums += 1.
    first_moment = np.mean(np.sum(ratios * first_np, axis=1), axis=0)
    second_moment = np.mean(np.sum(ratios * second_np, axis=1), axis=0)
    return (
        np.mean(walker_dos, axis=0), np.any(active_np, axis=0),
        np.sum(total_np, axis=0), float(np.max(factor.cpu().numpy())),
        int(np.min(refinements.cpu().numpy())), bool(torch.all(one_over_t).item()),
        float(torch.sum(accepted).item() / (walkers * steps)),
        sums, first_moment, second_moment,
        np.sum(active_np, axis=0), device,
    )


def sample_integer_quadratic_wang_landau(
    fundamentals_cm: np.ndarray, x_matrix_cm: np.ndarray, *,
    max_total_quanta: int,
    inverse_temperatures: np.ndarray,
    mode_levels_cm: np.ndarray | None = None,
    y_tensor_cm: np.ndarray | None = None,
    energy_bins: int = 100,
    steps: int = 500_000,
    flatness_fraction: float = 0.8,
    minimum_visits_per_bin: int = 20,
    check_interval: int = 1000,
    seed: int = 61453,
    walkers: int = 1,
    device: str = "cpu",
    precision: str = "auto",
    excluded_moment_states: np.ndarray | None = None,
) -> QuantumWangLandauDOS:
    """Sample integer occupations with symmetric +/- quantum and transfer moves.

    The domain is all nonnegative occupations with total quanta <= the cutoff.
    ``excluded_moment_states`` removes states from Boltzmann moments only;
    the full-domain walk, DOS and exact state-count normalization are unchanged.
    This avoids disconnected complements and subtraction of two noisy sums.
    Currently this option requires the compiled CPU float64 backend.

    Invalid boundary moves are self-loops. DOS values are normalized to the
    exact number of occupation vectors in this finite domain. Thermochemistry
    uses within-bin sampled Boltzmann moments rather than bin-center energies.
    Optional symmetric Y uses normal-ordered falling cubic occupations.
    An optional table replaces the diagonal quadratic energy of each mode,
    permitting finite DVR levels while retaining quadratic intermode terms.
    """
    fundamentals = np.array(fundamentals_cm, dtype=float, copy=True)
    x_matrix = np.array(x_matrix_cm, dtype=float, copy=True)
    mode_levels = (None if mode_levels_cm is None else
                   np.asarray(mode_levels_cm, dtype=float))
    if (
        fundamentals.ndim != 1 or fundamentals.size < 1
        or x_matrix.shape != (fundamentals.size, fundamentals.size)
        or not np.all(np.isfinite(fundamentals))
        or not np.all(np.isfinite(x_matrix))
        or np.any(fundamentals <= 0)
        or not np.allclose(x_matrix, x_matrix.T, rtol=0, atol=1e-10)
    ):
        raise ValueError("invalid fundamentals or finite quadratic energy model")
    if (
        max_total_quanta < 1 or energy_bins < 2 or steps < 1 or walkers < 1
        or minimum_visits_per_bin < 1 or check_interval < 1
        or not 0 < flatness_fraction <= 1
        or device not in {"cpu", "cuda", "mps", "auto"}
        or precision not in {"auto", "float32", "float64"}
    ):
        raise ValueError("invalid finite quantum Wang-Landau controls")
    if mode_levels is not None and (
        mode_levels.shape != (len(fundamentals), max_total_quanta + 1)
        or not np.all(np.isfinite(mode_levels))
        or not np.allclose(mode_levels[:, 0], 0.0, rtol=0, atol=1e-10)
        or not np.allclose(mode_levels[:, 1], fundamentals, rtol=0, atol=1e-8)
    ):
        raise ValueError("mode-level table must contain ground and fundamental levels")
    inverse_temperature = np.asarray(inverse_temperatures, dtype=float)
    if inverse_temperature.ndim != 1 or inverse_temperature.size == 0 or np.any(inverse_temperature <= 0) or not np.all(np.isfinite(inverse_temperature)):
        raise ValueError("sampling requires positive finite inverse temperatures")
    if device == "auto":
        try:
            import torch
        except ImportError:
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu"
            )
    if precision == "auto":
        precision = "float32" if device in {"cuda", "mps"} else "float64"

    y = None if y_tensor_cm is None else np.asarray(y_tensor_cm, float)
    if y is not None and (y.shape != (len(fundamentals),)*3 or not np.all(np.isfinite(y))
                          or not np.allclose(y, y.swapaxes(0,1), rtol=0, atol=1e-10)
                          or not np.allclose(y, y.swapaxes(1,2), rtol=0, atol=1e-10)):
        raise ValueError("Y must be a finite symmetric rank-three tensor")
    cubic_terms = _cubic_terms(y)
    requested_max_total_quanta = max_total_quanta
    max_total_quanta, upper = _certified_polynomial_cutoff(
        fundamentals, x_matrix, y, requested_max_total_quanta, mode_levels)
    mode_count = fundamentals.size
    if excluded_moment_states is not None:
        excluded_moment_states = np.asarray(excluded_moment_states)
        if (excluded_moment_states.ndim != 2 or excluded_moment_states.shape[1] != mode_count
                or excluded_moment_states.dtype.kind not in 'iu'
                or np.any(excluded_moment_states < 0)
                or np.any(excluded_moment_states.sum(axis=1) > max_total_quanta)
                or len(np.unique(excluded_moment_states,axis=0)) != len(excluded_moment_states)):
            raise ValueError('unique excluded moment states must belong to the certified domain')
        if device != 'cpu' or precision != 'float64':
            raise ValueError('mixed-sector moments currently require CPU float64')
        excluded_moment_states = np.asarray(excluded_moment_states,dtype=np.int64)
    state_count = comb(mode_count + max_total_quanta, max_total_quanta)
    if state_count > np.finfo(float).max:
        raise ValueError("finite quantum state count exceeds floating-point DOS range")
    # FP32 needs a margin larger than one ulp at the highest state energy.
    grid_margin = 1e-5 if precision == "float32" else 1e-12
    edges = np.linspace(0.0, upper * (1 + grid_margin), energy_bins + 1)
    rng = np.random.default_rng(seed)
    state = np.zeros(mode_count, dtype=np.int64)
    energy = 0.0
    current_bin = 0
    log_dos = np.zeros(energy_bins)
    histogram = np.zeros(energy_bins, dtype=np.int64)
    total_histogram = np.zeros(energy_bins, dtype=np.int64)
    # The directed move set is symmetric, including at the domain boundary
    # where an invalid move leaves the current occupation unchanged.
    moves = [
        delta for mode in range(mode_count) for sign in (-1, 1)
        for delta in (tuple(sign if index == mode else 0 for index in range(mode_count)),)
    ]
    moves.extend(
        tuple((1 if index == to_mode else -1 if index == from_mode else 0)
              for index in range(mode_count))
        for from_mode in range(mode_count) for to_mode in range(mode_count)
        if from_mode != to_mode
    )
    moves_array = np.asarray(moves, dtype=np.int64)
    if walkers > 1 or device != "cpu" or precision != "float64" or excluded_moment_states is not None:
        (
            density, active, total_histogram, factor, refinements,
            one_over_t_active, acceptance_rate, sums, first, second,
            visited_walkers_per_bin, actual_device,
        ) = _parallel_walkers(
            fundamentals, x_matrix, moves_array, inverse_temperature,
            mode_levels=mode_levels, y_tensor=y,
            max_quanta=max_total_quanta, energy_bins=energy_bins,
            edge_max=float(edges[-1]), steps=steps, walkers=walkers,
            device=device, precision=precision,
            flatness_fraction=flatness_fraction,
            minimum_visits_per_bin=minimum_visits_per_bin,
            check_interval=check_interval, seed=seed,
            excluded_moment_states=excluded_moment_states,
        )
        return QuantumWangLandauDOS(
            requested_max_total_quanta=requested_max_total_quanta,
            max_total_quanta=max_total_quanta,
            truncated_by_positive_energy=(max_total_quanta < requested_max_total_quanta),
            state_count=state_count, walkers=walkers,
            device=actual_device, precision=precision,
            energy_bin_edges_cm=edges, density_of_states=density,
            visited_bins=active, histogram=total_histogram,
            visited_walkers_per_bin=visited_walkers_per_bin,
            ground_bin_state_count=float(density[0]),
            ground_bin_isolated=(edges[1] <= float(np.min(fundamentals))),
            final_log_modification_factor=factor, refinement_count=refinements,
            one_over_t_active=one_over_t_active,
            acceptance_rate=acceptance_rate,
            inverse_temperatures=inverse_temperature,
            partition_sums=sums, first_energy_sums=first,
            second_energy_sums=second,
        )
    boltzmann_sum = np.zeros((energy_bins, len(inverse_temperature)))
    first_sum = np.zeros_like(boltzmann_sum)
    second_sum = np.zeros_like(boltzmann_sum)
    factor = 1.0
    one_over_t_active = False
    refinements = accepted = 0
    for step in range(steps):
        if mode_count > 1 and rng.random() < 0.5:
            move = moves_array[rng.integers(2 * mode_count)]
        elif mode_count > 1:
            move = moves_array[rng.integers(2 * mode_count, len(moves_array))]
        else:
            move = moves_array[rng.integers(len(moves_array))]
        candidate = state + move
        if np.all(candidate >= 0) and int(np.sum(candidate)) <= max_total_quanta:
            candidate_energy = _energy_cm(
                candidate, fundamentals, x_matrix, mode_levels,
            ) + _cubic_energy(candidate, cubic_terms)
            candidate_bin = min(energy_bins - 1, int(np.searchsorted(edges, candidate_energy, side="right") - 1))
            if candidate_bin < 0 or candidate_energy >= edges[-1]:
                raise ValueError("quantum energy escaped the certified finite grid")
            log_ratio = log_dos[current_bin] - log_dos[candidate_bin]
            if np.log(max(rng.random(), np.finfo(float).tiny)) < min(0.0, log_ratio):
                state, energy, current_bin = candidate, candidate_energy, candidate_bin
                accepted += 1
        if total_histogram[current_bin] == 0:
            histogram.fill(0)
        histogram[current_bin] += 1
        total_histogram[current_bin] += 1
        log_dos[current_bin] += factor
        weights = np.exp(-inverse_temperature * energy)
        boltzmann_sum[current_bin] += weights
        first_sum[current_bin] += weights * energy
        second_sum[current_bin] += weights * energy**2
        if one_over_t_active:
            factor = int(np.count_nonzero(total_histogram)) / (step + 1)
        if (step + 1) % check_interval == 0:
            active = total_histogram > 0
            counts = histogram[active]
            if not one_over_t_active and (
                np.all(counts >= minimum_visits_per_bin)
                and np.min(counts) >= flatness_fraction * np.mean(counts)
            ):
                factor *= 0.5
                histogram.fill(0)
                refinements += 1
                if factor <= int(np.count_nonzero(active)) / (step + 1):
                    one_over_t_active = True
                    factor = int(np.count_nonzero(active)) / (step + 1)

    active = total_histogram > 0
    isolated = edges[1] <= np.min(fundamentals)
    density = _normalize_integer_dos(log_dos,total_histogram,state_count,isolated)
    moment_active = active
    if isolated:
        moment_active = active.copy()
        moment_active[0] = False
    bin_partition = density[moment_active, None] * boltzmann_sum[moment_active] / total_histogram[moment_active, None]
    sums = np.sum(bin_partition, axis=0) + (1. if isolated else 0.)
    first = np.sum(density[moment_active, None] * first_sum[moment_active] / total_histogram[moment_active, None], axis=0)
    second = np.sum(density[moment_active, None] * second_sum[moment_active] / total_histogram[moment_active, None], axis=0)
    return QuantumWangLandauDOS(
        requested_max_total_quanta=requested_max_total_quanta,
        max_total_quanta=max_total_quanta, state_count=state_count,
        truncated_by_positive_energy=(max_total_quanta < requested_max_total_quanta),
        walkers=1, device="cpu", precision="float64",
        energy_bin_edges_cm=edges, density_of_states=density,
        visited_bins=active, histogram=total_histogram,
        visited_walkers_per_bin=active.astype(int),
        ground_bin_state_count=float(density[0]),
        ground_bin_isolated=(edges[1] <= float(np.min(fundamentals))),
        final_log_modification_factor=factor, refinement_count=refinements,
        one_over_t_active=one_over_t_active,
        acceptance_rate=accepted / steps,
        inverse_temperatures=inverse_temperature,
        partition_sums=sums, first_energy_sums=first,
        second_energy_sums=second,
    )


__all__ = ["QuantumWangLandauDOS", "sample_integer_quadratic_wang_landau"]
