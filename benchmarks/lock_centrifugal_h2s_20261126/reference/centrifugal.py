"""Watson A quartic, sextic and octic constants from packed molecular tensors.

Requires Python 3.9+, NumPy and SciPy. See README.md for the tensor convention,
example, and domain of the isolated-state calculation.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import cache, lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement, product
from math import factorial, prod
from pathlib import Path
from tempfile import NamedTemporaryFile
import argparse
import json
import os

import numpy as np
import scipy
from scipy.sparse import csr_matrix

P, N, ZMAX = 6, 8, 7
GROUPS = sorted(product(range(P + 1), range(N + 1)), key=sum)
POW3 = [3**g for g in range(N + 1)]
SPARSE_PRODUCT_TEMPORARY_BYTES = 64 * 1024**2
NAMES = (
    "Delta_J",
    "Delta_JK",
    "Delta_K",
    "delta_J",
    "delta_K",
    "H_J",
    "H_JK",
    "H_KJ",
    "H_K",
    "h_J",
    "h_JK",
    "h_K",
    "L_J",
    "L_JJK",
    "L_JK",
    "L_KKJ",
    "L_K",
    "l_J",
    "l_JK",
    "l_KJ",
    "l_K",
)


def read_tensors(path):
    """Load ordinary polynomial coefficients in a common Eckart frame."""
    with np.load(path, allow_pickle=False) as field:
        omega = field["frequencies_cm"]
        potential_powers = field["potential_powers"]
        potential_coefficients = field["potential_coefficients_cm"]
        metric_powers = field["metric_powers"]
        metric_coefficients = field["metric_coefficients_cm"]
        scalar_coefficients = field["scalar_coefficients_cm"]
    n = omega.size
    if omega.shape != (n,) or n == 0 or not np.all(np.isfinite(omega) & (omega > 0)):
        raise ValueError("Expected a vector of strictly positive harmonic wavenumbers")

    def power_keys(powers, low, high):
        if (
            powers.ndim != 2
            or powers.shape[1] != n
            or powers.dtype.kind not in "iu"
            or np.any(powers < 0)
            or np.any((powers.sum(1) < low) | (powers.sum(1) > high))
        ):
            raise ValueError("Invalid nonnegative integer monomial powers")
        keys = [tuple(row) for row in powers]
        if len(set(keys)) != len(keys):
            raise ValueError("Each monomial may occur only once")
        return keys

    vp = power_keys(potential_powers, 3, P + 2)
    gp = power_keys(metric_powers, 0, P)
    if (
        potential_coefficients.shape != (len(vp),)
        or scalar_coefficients.shape != (len(gp),)
        or metric_coefficients.shape != (len(gp), n + 3, n + 3)
        or not all(
            np.isfinite(x).all() and np.isrealobj(x)
            for x in (potential_coefficients, metric_coefficients, scalar_coefficients)
        )
    ):
        raise ValueError("Tensor coefficients have incompatible shapes or values")
    metric = dict(zip(gp, metric_coefficients))
    zero = (0,) * n
    if zero not in metric or not np.allclose(
        metric_coefficients, metric_coefficients.swapaxes(1, 2), atol=1e-10
    ):
        raise ValueError("The metric requires a symmetric Taylor series with an equilibrium block")
    g0 = metric[zero]
    rotor = np.diag(g0[n:, n:])
    expected = np.diag(np.r_[omega, rotor])
    if not np.allclose(g0, expected, atol=1e-8) or not (rotor[0] > rotor[1] > rotor[2] > 0):
        raise ValueError("Expected normal modes and distinct equilibrium a, b, c rotational axes")
    return omega, dict(zip(vp, potential_coefficients)), metric, dict(zip(gp, scalar_coefficients))


@cache
def ladder(qp, n):
    if not qp:
        return (((0,) * n, (0,) * n, 1 + 0j),)
    prefix, (kind, i) = qp[:-1], qp[-1]
    result = defaultdict(complex)
    factor = (1j if kind == "p" else 1) / np.sqrt(2)
    for r, s, v in ladder(prefix, n):
        rr, ss = list(r), list(s)
        rr[i] += 1
        ss[i] += 1
        result[tuple(rr), s] += factor * v
        result[r, tuple(ss)] += (-factor if kind == "p" else factor) * v
        if s[i]:
            ss[i] -= 2
            result[r, tuple(ss)] += factor * v * s[i]
    return tuple((r, s, v) for (r, s), v in result.items() if v)


def vertices(potential, metric, scalar, n_modes):
    labels = defaultdict(lambda: defaultdict(complex))

    def add(order, word, qp, factor):
        if factor:
            for r, s, v in ladder(qp, n_modes):
                labels[order, word][r, s] += v * factor

    def qword(p):
        return tuple(("q", i) for i, n in enumerate(p) for _ in range(n))

    for p, v in potential.items():
        add(sum(p) - 2, (), qword(p), v)
    for p, g in metric.items():
        order, q = sum(p), qword(p)
        for a, b in product(range(3), repeat=2):
            add(order, (a, b), q, g[n_modes + a, n_modes + b] / 2)
        if order:
            for i, j in product(range(n_modes), repeat=2):
                add(order, (), (("p", i),) + q + (("p", j),), g[i, j] / 2)
            for i, a in product(range(n_modes), range(3)):
                add(order, (a,), (("p", i),) + q, g[i, n_modes + a] / 2)
                add(order, (a,), q + (("p", i),), g[i, n_modes + a] / 2)
        if order + 2 <= P:
            add(order + 2, (), q, scalar[p])
    return labels


def reachable_sectors(blocks, sectors, size):
    """Keep oscillator paths that can leave and return within both cutoffs."""
    supports = {}
    for (degree, word), (_, matrix) in blocks.items():
        key = (degree, len(word))
        if key == (0, 0):
            continue
        support = matrix.astype(bool)
        supports[key] = supports[key].maximum(support) if key in supports else support
    reverse = {key: matrix.T for key, matrix in supports.items()}

    returning = {}
    for p, g in reversed(GROUPS[1:]):
        possible = np.zeros(size, dtype=bool)
        for (dp, dg), matrix in reverse.items():
            later = returning.get((p + dp, g + dg))
            if later is not None:
                possible |= matrix @ later
        indices = sectors[p, g % 2]
        mask = np.zeros(size, dtype=bool)
        mask[indices] = possible[indices]
        mask[0] = True  # The next vertex may finish this excursion.
        returning[p, g] = mask

    initial = np.zeros(size, dtype=bool)
    initial[0] = True
    reached = {(0, 0): initial}
    active = {(0, 0): sectors[0, 0]}
    for p, g in GROUPS[1:]:
        mask = np.zeros(size, dtype=bool)
        for (dp, dg), matrix in supports.items():
            earlier = reached.get((p - dp, g - dg))
            if earlier is not None:
                mask |= matrix @ earlier
        mask &= returning[p, g]
        mask[0] = False
        reached[p, g] = mask
        active[p, g] = np.flatnonzero(mask)
    return active


def _write_contraction_checkpoint(path, fingerprint, sigma, wave):
    arrays = {}
    for prefix, blocks in (("sigma", sigma), ("wave", wave)):
        arrays.update({f"{prefix}_{p}_{g}": value for (p, g), value in blocks.items()})
    _write_checkpoint(path, fingerprint, arrays)


def _write_checkpoint(path, fingerprint, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".tmp",
                            delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, fingerprint=fingerprint, stage=path.stem, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _read_contraction_checkpoint(path, fingerprint, prefix):
    with np.load(path, allow_pickle=False) as archive:
        _validate_checkpoint(archive, path, fingerprint)
        return {
            tuple(map(int, name.split("_")[1:])): archive[name]
            for name in archive.files if name.startswith(prefix + "_")
        }


def _validate_checkpoint(archive, path, fingerprint):
    if archive["fingerprint"].item() != fingerprint or archive["stage"].item() != path.stem:
        raise ValueError(f"Incompatible checkpoint: {path}")


def _checkpoint_directory(root, omega, labels, target, workers):
    # Bind the checkpoint to the actual numerical input and build.
    contract = sha256(Path(__file__).read_bytes())
    contract.update(str((np.__version__, scipy.__version__, P, N, ZMAX, target,
                         workers, SPARSE_PRODUCT_TEMPORARY_BYTES)).encode())
    contract.update(np.asarray(omega).tobytes())
    for key, row in labels.items():
        contract.update(repr(key).encode())
        for position, coefficient in row.items():
            contract.update(repr((position, complex(coefficient))).encode())
    return Path(root) / contract.hexdigest()


def closed_moments(omega, labels, target, *, workers=1, checkpoint_root=None):
    if workers < 1:
        raise ValueError("workers must be positive")
    # Group words by excursions between returns to d=0. Away from the target
    # denominator coefficients are [z^k](D+z)^-1. Their geometric convolution
    # is exactly the SI complete homogeneous sum B_a.
    n_modes = len(omega)
    zero = (0,) * n_modes
    shell = sum(target) + 3 * P // 2
    occupations = (
        tuple(np.bincount(word, minlength=n_modes))
        for size in range(shell + 1)
        for word in combinations_with_replacement(range(n_modes), size)
    )
    source_occupations = [target, *(n for n in sorted(occupations) if n != target)]
    shifts = [tuple(x - y for x, y in zip(n, target)) for n in source_occupations[1:]]
    positions = {d: i + 1 for i, d in enumerate(shifts)}
    positions[zero] = 0
    all_shifts = [zero, *shifts]
    displacement = np.asarray(shifts)
    gap = -displacement @ omega
    distance = np.sum(np.abs(displacement), axis=1)
    # Every physical vertex changes oscillator parity by its combined
    # vibrational and angular degree. Check the input so custom operator
    # sets that violate this rule still use the unrestricted sectors.
    parity_conserved = all(
        not value or (sum(r) - sum(s) - p - len(word)) % 2 == 0
        for (p, word), terms in labels.items() for (r, s), value in terms.items()
    )
    sector = {}
    for p in range(P + 1):
        allowed = distance <= 3 * min(p, P - p)
        for parity in (0, 1):
            mask = allowed & (distance % 2 == (p + parity) % 2) if parity_conserved else allowed
            sector[p, parity] = np.flatnonzero(mask) + 1
    factorials = [factorial(k) for k in range(shell + 1)]

    # A vertex of angular degree g has the phase i**g times a real
    # coefficient. The mixed metric contains one oscillator momentum;
    # the pure vibration terms contain zero or two. The phase factors
    # multiply when angular words concatenate, so it suffices to restore
    # the phase after the contractions.
    real_words = all(
        (value.real == 0 if len(word) % 2 else value.imag == 0)
        for (_, word), terms in labels.items() for value in terms.values()
    )
    dtype = float if real_words else complex
    phases = (1, 1j, -1, -1j)
    shape = (len(all_shifts),) * 2
    # Vectorized accumulation is economical for small shells. Large
    # shells use sparse keys throughout to avoid quadratic storage.
    row_bytes = shape[0] * np.dtype(dtype).itemsize
    vectorize = shape[0] * row_bytes <= SPARSE_PRODUCT_TEMPORARY_BYTES
    # Allocate both lookup caches against a common memory budget.
    bytes_per_state = 24 if vectorize else 144
    cache_size = max(1, min(4096, SPARSE_PRODUCT_TEMPORARY_BYTES // (bytes_per_state * shape[0])))

    # The mixed-radix occupation codes are additive. The radix is larger
    # than any difference between a candidate and a valid occupation.
    bits = (2 * shell + 1).bit_length()
    packed = bits * n_modes <= 61
    if packed:
        encoding = np.array([1 << (bits * i) for i in range(n_modes)], dtype=np.int64)
        codes = np.asarray(all_shifts, dtype=np.int64) @ encoding
        row_indices = np.argsort(codes)
        ordered_codes = codes[row_indices]

    @lru_cache(maxsize=cache_size)
    def annihilation_weights(powers):
        pairs = tuple(
            (i, prod(factorials[k] // factorials[k - power] for k, power in zip(n, powers)))
            for i, n in enumerate(source_occupations)
            if all(k >= power for k, power in zip(n, powers))
        )
        if not vectorize:
            return pairs
        indices, weights = zip(*pairs) if pairs else ((), ())
        return np.asarray(indices, dtype=np.intp), np.asarray(weights, dtype=float)

    @lru_cache(maxsize=cache_size)
    def destinations(delta):
        if packed:
            if max(map(abs, delta)) > shell:
                return np.full(shape[0], -1, dtype=np.intp) if vectorize else (-1,) * shape[0]
            targets = codes + np.asarray(delta, dtype=np.int64) @ encoding
            indices = np.searchsorted(ordered_codes, targets)
            np.minimum(indices, len(ordered_codes) - 1, out=indices)
            found = np.where(ordered_codes[indices] == targets, row_indices[indices], -1)
            return found if vectorize else tuple(found.tolist())
        indices = tuple(
            positions.get(tuple(a + b for a, b in zip(d, delta)), -1) for d in all_shifts
        )
        return np.asarray(indices, dtype=np.intp) if vectorize else indices

    blocks = {}
    for (p, w), terms in labels.items():
        matrix = np.zeros(shape, dtype) if vectorize else defaultdict(dtype)
        phase = phases[len(w) % 4]
        for (r, s), value in terms.items():
            if not value:
                continue
            if real_words:
                value = (value / phase).real
            delta = tuple(a - b for a, b in zip(r, s))
            destination = destinations(delta)
            sources = annihilation_weights(s)
            if vectorize:
                i, weights = sources
                j = destination[i]
                valid = j >= 0
                matrix[j[valid], i[valid]] += value * weights[valid]
            else:
                for i, weight in sources:
                    j = destination[i]
                    if j >= 0:
                        matrix[j, i] += value * weight
        if vectorize:
            # Clip in batches to limit the additional dense temporaries.
            batch_rows = max(1, SPARSE_PRODUCT_TEMPORARY_BYTES // (2 * row_bytes))
            for start in range(0, shape[0], batch_rows):
                rows = matrix[start:start + batch_rows]
                rows[~(np.abs(rows) > 1e-15)] = 0
            m = csr_matrix(matrix)
        else:
            ij = [(i, j, v) for (i, j), v in matrix.items() if abs(v) > 1e-15]
            if not ij:
                continue
            rr, cc, vv = zip(*ij)
            m = csr_matrix((vv, (rr, cc)), shape=shape)
        if m.nnz:
            word_index = sum(x * 3 ** (len(w) - i - 1) for i, x in enumerate(w))
            blocks[p, w] = (word_index, m)
    annihilation_weights.cache_clear()
    destinations.cache_clear()

    # Preserve the detailed amplitude-based resonance check when any gap
    # is small. Otherwise, graph reachability can exclude entire rows.
    if np.any(abs(gap) <= 0.01):
        active = {(p, g): sector[p, g % 2] for p, g in GROUPS}
    else:
        active = reachable_sectors(blocks, sector, shape[0])
    sector_by_id, id_by_indices, sector_id = {}, {}, {}
    for group, indices in active.items():
        index = id_by_indices.setdefault(indices.tobytes(), len(id_by_indices))
        sector_by_id[index] = indices
        sector_id[group] = index
    empty_id = sector_id[0, 0]

    @lru_cache(maxsize=128)
    def restricted_vertex(degree, word, incoming_id, outgoing_id):
        matrix = blocks[degree, word][1]
        incoming = sector_by_id[incoming_id]
        outgoing = sector_by_id[outgoing_id]
        return matrix[0, incoming], matrix[outgoing, :][:, incoming]

    vertex_degrees = {(degree, len(word)) for degree, word in blocks}
    # A vertex prepends its word, so the last angular letter is conserved
    # once it is present. At high degree, contract one such suffix at a time.
    # The standard metric has vertices of angular degree at most two.
    tile_from = N - 1 if N >= 10 and all(g <= 2 for _, g in vertex_degrees) else N + 1
    low_groups = [group for group in GROUPS if group[1] < tile_from]
    high_groups = [group for group in GROUPS if group[1] >= tile_from]
    steps = [(p, g, None) for p, g in low_groups]
    steps.extend((p, g, suffix) for suffix in range(3) for p, g in high_groups)

    # Each group is topologically ordered within its suffix. Keep lower
    # groups that feed a tiled group until the final suffix consumes them.
    order = low_groups + high_groups
    group_index = {group: index for index, group in enumerate(order)}
    release_at = defaultdict(list)
    retained = set()
    for index, (p, g) in enumerate(order[1:], 1):
        last_use = max(
            (group_index.get((p + degree, g + angular), index)
             for degree, angular in vertex_degrees),
            default=index,
        )
        if last_use > index:
            retained.add((p, g))
            release_at[order[last_use]].append((p, g))
    wave, sigma = {}, {}
    pending = steps[1:]
    checkpoints = {}
    if checkpoint_root is not None:
        directory = _checkpoint_directory(checkpoint_root, omega, labels, target, workers)
        fingerprint = directory.name
        checkpoints[steps.index((*low_groups[-1], None))] = directory / "boundary.npz"
        for suffix in range(3) if high_groups else ():
            end = steps.index((*high_groups[-1], suffix))
            checkpoints[end] = directory / f"angular-{suffix}.npz"
        for end, saved in reversed(checkpoints.items()):
            if saved.is_file():
                sigma = _read_contraction_checkpoint(saved, fingerprint, "sigma")
                pending = steps[end + 1:]
                if pending:
                    wave = _read_contraction_checkpoint(
                        directory / "boundary.npz", fingerprint, "wave")
                break
    start = len(steps) - len(pending)
    with ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        for index, (p, g, suffix) in enumerate(pending, start):
            outgoing_id = sector_id[p, g] if (p, g) in retained else empty_id
            ns = sector_by_id[outgoing_id]
            maxz = 1 + (P + N - p - g) // 2
            stride = 1 if suffix is None else 3
            width = POW3[g] // stride
            direct = np.zeros((maxz + 1, width), dtype)
            cur = np.zeros((len(ns), maxz + 1, width), dtype)
            jobs = []
            for (deg, w), (idx, m) in blocks.items():
                ang = len(w)
                if deg > p or ang > g:
                    continue
                pp, gg = p - deg, g - ang
                if (pp, gg) == (0, 0):
                    jobs.append((idx, 1, None, m[0, 0], m[ns, 0].toarray().ravel()))
                elif (pp, gg) in wave:
                    prior = wave[pp, gg][:, :maxz + 1]
                    if suffix is not None and gg < tile_from:
                        prior = prior[:, :, suffix::stride]
                    exit_row, qm = restricted_vertex(deg, w, sector_id[pp, gg], outgoing_id)
                    if exit_row.nnz or qm.nnz:
                        words = POW3[gg] // stride
                        jobs.append((idx * words, words, prior, exit_row, qm))
                    del prior

            # Angular-word ranges write to disjoint slices; every word sees
            # the same ordered vertex updates as in serial. Share the prior
            # amplitudes and divide the temporary workspace among workers.
            lanes = 1
            if pool is not None and len(jobs) > 1:
                lanes = min(workers, width, max(1, cur.nbytes // (8 * 1024**2)))
            lane_width = (width + lanes - 1) // lanes
            lane_budget = SPARSE_PRODUCT_TEMPORARY_BYTES // lanes

            def accumulate(first):
                last = min(first + lane_width, width)
                for offset, words, prior, exit_row, qm in jobs:
                    left = max(first, offset)
                    right = min(last, offset + words)
                    if left >= right:
                        continue
                    if prior is None:
                        direct[0, offset] += exit_row
                        cur[:, 0, offset] += qm
                        continue
                    n_incoming = prior.shape[0]
                    bytes_per_column = prior.itemsize * (n_incoming + len(ns) + 1)
                    batch = max(1, lane_budget // bytes_per_column)
                    if right - left == words and (maxz + 1) * words <= batch:
                        # Delay reshape until it fits: a sliced z axis can
                        # otherwise copy the entire unbatched input.
                        flat = prior.reshape(n_incoming, -1)
                        if exit_row.nnz:
                            direct[:, left:right] += (exit_row @ flat).reshape(maxz + 1, words)
                        if qm.nnz:
                            cur[:, :, left:right] += (qm @ flat).reshape(len(ns), maxz + 1, words)
                    else:
                        for z in range(maxz + 1):
                            for start in range(left, right, batch):
                                stop = min(start + batch, right)
                                block = np.ascontiguousarray(prior[:, z, start - offset:stop - offset])
                                if exit_row.nnz:
                                    direct[z, start:stop] += (exit_row @ block).ravel()
                                if qm.nnz:
                                    cur[:, z, start:stop] += qm @ block

            if lanes == 1:
                accumulate(0)
            else:
                # Drain the work before advancing to consumers of this grade.
                for _ in pool.map(accumulate, range(0, width, lane_width)):
                    pass
            jobs.clear()
            for key in release_at.get((p, g), ()):
                if suffix is None or suffix == 2 or key[1] >= tile_from:
                    wave.pop(key, None)
            has_direct = np.any(direct)
            if has_direct:
                if suffix is None:
                    sigma[p, g] = direct
                else:
                    if (p, g) not in sigma:
                        sigma[p, g] = np.zeros((maxz + 1, POW3[g]), dtype)
                    sigma[p, g][:, suffix::stride] = direct
            valid = np.any(cur, axis=(1, 2))
            if np.any(valid):
                gaps = gap[ns - 1]
                if np.any((abs(gaps) <= 0.01) & valid):
                    raise ValueError("A coupled vibrational treatment is required for a near-zero gap")
                denominators = np.where(valid, gaps, 1)
                for z in range(maxz + 1):
                    if z:
                        cur[:, z] -= cur[:, z - 1]
                    cur[:, z] /= denominators[:, None]
                wave[p, g] = cur
            # The smallest nonzero self-energy word has combined grade two.
            if p + g == 1 and has_direct:
                raise ValueError("the grade-one diagonal must vanish")
            if index in checkpoints:
                # Only the boundary between untiled and tiled groups has
                # amplitudes needed by the next block. Persist them once.
                boundary = wave if suffix is None and high_groups else {}
                _write_contraction_checkpoint(checkpoints[index], fingerprint, sigma, boundary)
    del wave
    restricted_vertex.cache_clear()

    def polynomial_product(a, b, maximum_grade=P + N):
        out = {}
        for (p, g), x in a.items():
            for (q, h), y in b.items():
                key = p + q, g + h
                if key[0] > P or key[1] > N or sum(key) > maximum_grade:
                    continue
                val = np.multiply.outer(x, y).ravel()
                if key in out:
                    out[key] += val
                else:
                    out[key] = val
        return out

    # m excursions leave m+1 returns to the target in the full resolvent.
    # S is the z^-1 residue and T the z^-2 residue before inverse-root dressing.
    one = {(0, 0): np.ones(1, dtype)}
    accum = {(0, 0): one}
    S, T = {}, {}
    degs = [
        {key: sigma[key][z] for key in GROUPS
         if key in sigma and z < len(sigma[key]) and np.any(sigma[key][z])}
        for z in range(ZMAX + 1)
    ]
    for m in range(1, (P + N) // 2 + 1):
        nxt = {}
        for (_, z), old in accum.items():
            for k in range(ZMAX + 1 - z):
                # An exponent above m needs at least z+k-m more
                # excursions to contribute to either residue. Each
                # excursion adds at least two to the combined degree.
                exponent = z + k
                maximum_grade = P + N - 2 * max(exponent - m, 0)
                value = polynomial_product(degs[k], old, maximum_grade)
                if not value:
                    continue
                dest = nxt.setdefault((m, exponent), {})
                for d, c in value.items():
                    if d in dest:
                        dest[d] += c
                    else:
                        dest[d] = c
        for z, output in ((m, S), (m - 1, T)):
            for d, c in nxt.get((m, z), {}).items():
                if d in output:
                    output[d] += c
                else:
                    output[d] = c.copy()
        if not nxt:
            break
        accum = nxt
    factor, power = 1.0, one
    inv = {k: v.copy() for k, v in one.items()}
    for n in range(1, (P + N) // 2 + 1):
        factor *= -(2 * n - 1) / (2 * n)
        power = polynomial_product(power, S)
        for d, c in power.items():
            if d in inv:
                inv[d] += factor * c
            else:
                inv[d] = factor * c
    result = polynomial_product(polynomial_product(inv, T), inv)
    if real_words:
        for key, coefficients in result.items():
            result[key] = np.multiply(coefficients, phases[key[1] % 4], dtype=complex)
    return result


@cache
def ordered(word):
    for i, (a, b) in enumerate(zip(word, word[1:])):
        if a > b:
            corrections = {(1, 0): (-1, 1), (2, 0): (1, 2), (2, 1): (-2, 0)}
            factor, axis = corrections[a, b]
            left, right = word[:i], word[i + 2 :]
            out = dict(ordered(left + (b, a) + right))
            for w, c in ordered(left + (axis,) + right):
                out[w] = out.get(w, 0) + factor * c
            return tuple((w, c) for w, c in out.items() if c)
    return ((word, 1),)


def plus(out, value, scale=1):
    for w, c in value.items():
        if c:
            out[w] = out.get(w, 0) + scale * c
    return out


def mul(a, b):
    out = defaultdict(complex)
    for x, c in a.items():
        for y, d in b.items():
            if c and d:
                for w, k in ordered(x + y):
                    out[w] += c * d * k
    return {w: c for w, c in out.items() if c}


def bracket(a, b):
    return plus(mul(a, b), mul(b, a), -1)


UNIT = {(): 1}
A = {(0,): 1}
B = {(1,): 0.5, (2,): 0.5}
C = {(1,): 0.5j, (2,): -0.5j}
AXES = A, B, C
SQUARE = [mul(x, x) for x in AXES]
J2 = plus(plus({}, SQUARE[0]), plus(dict(SQUARE[1]), SQUARE[2]))
Y = plus(dict(SQUARE[1]), SQUARE[2], -1)


@cache
def ang_power(base, n):
    return mul(ang_power(base, n - 1), (J2, A)[base]) if n else UNIT


@cache
def cart(word):
    return mul(cart(word[:-1]), AXES[word[-1]]) if word else UNIT


@cache
def weyl(p):
    if not sum(p):
        return UNIT
    out = {}
    for i, k in enumerate(p):
        if k:
            smaller = tuple(n - (j == i) for j, n in enumerate(p))
            plus(out, mul(AXES[i], weyl(smaller)), k / sum(p))
    return out


def order_angular_words(raw, evaluate_first=False):
    h = {key: {} for key in GROUPS}
    for (p, g), row in raw.items():
        group = (0 if evaluate_first else p, g)
        for w, c in zip(product(range(3), repeat=g), row):
            if c:
                plus(h[group], cart(w), c)
    return h


def contact(raw, evaluate_first=False):
    ordered_input = order_angular_words(raw, evaluate_first)
    return apply_rotational_contact(ordered_input, 1 if evaluate_first else P + 1)


def apply_rotational_contact(h, ps):
    rigid = [h[p, 2] for p in range(ps)]
    basis = [UNIT, *SQUARE]
    for grade in range(3, N + 1):
        n = grade // 2
        if grade % 2 == 0:
            basis.extend(mul(ang_power(0, n - k), ang_power(1, 2 * k)) for k in range(n + 1))
            basis.extend(
                mul(
                    ang_power(0, n - k - 1),
                    plus(mul(ang_power(1, 2 * k), Y), mul(Y, ang_power(1, 2 * k))),
                )
                for k in range(n)
            )
        generators = [
            {w: 1j * c for w, c in weyl((a, b, d - a - b)).items()}
            for d in range(1, 2 * n, 2)
            for a in range(d + 1)
            for b in range(d - a + 1)
        ]
        columns = [*basis, *(bracket(k, rigid[0]) for k in generators)]
        rows = sorted(
            {w for column in columns for w, c in column.items() if abs(c) > 1e-13}
            | {w for p in range(ps) for w in h[p, grade]}
        )
        matrix = np.array([[x.get(w, 0) for x in columns] for w in rows])
        matrix = np.vstack((matrix.real, matrix.imag))
        # Equilibrate the angular rows at high degree, then factor once for
        # all vibrational orders. Measure the residual in the original units.
        row_weight = np.array([4.0**len(w) if grade >= 12 else 1.0 for w in rows] * 2)
        weighted = matrix * row_weight[:, None]
        norm = np.linalg.norm(weighted, axis=0)
        if np.any(norm == 0):
            raise ValueError(f"Empty Watson contact column at angular grade {grade}")
        left, singular, right = np.linalg.svd(weighted / norm, full_matrices=False)
        rank = np.count_nonzero(singular > singular[0] * 1e-12)
        if rank != len(columns):
            raise ValueError(f"Watson contact rank {rank}/{len(columns)} at angular grade {grade}")
        project = (left.T / singular[:, None]) * row_weight
        before = {key: val.copy() for key, val in h.items()}
        applied = []
        for p in range(ps):
            rhs = h[p, grade].copy()
            for q, k in enumerate(applied):
                plus(rhs, bracket(k, rigid[p - q]), -1)
            missing = max((abs(c) for w, c in rhs.items() if w not in rows), default=0)
            if missing > 1e-10:
                raise ValueError(f"Missing contact rows: {missing}")
            target = np.array([rhs.get(w, 0) for w in rows])
            target = np.r_[target.real, target.imag]
            u = (right.T @ (project @ target)) / norm
            err = np.max(abs(matrix @ u - target))
            if err > 1e-10:
                raise ValueError(f"Contact residual {err} at Taylor {p} angular {grade}")
            reduced = {}
            for weight, w in zip(u, basis):
                plus(reduced, w, weight)
            h[p, grade] = reduced
            k = {}
            for weight, w in zip(u[len(basis) :], generators):
                plus(k, w, weight)
            applied.append(k)
        step = grade - 2
        for g in range(grade + 1, N + 1):
            for m in range(1, (g - 2) // step + 1):
                if g - m * step < 2:
                    continue
                series = [before[p, g - m * step] for p in range(ps)]
                for _ in range(m):
                    next_series = []
                    for p in range(ps):
                        value = {}
                        for q in range(p + 1):
                            plus(value, bracket(applied[q], series[p - q]))
                        next_series.append(value)
                    series = next_series
                for p, val in enumerate(series):
                    plus(h[p, g], val, (-1) ** m / factorial(m))
    return h


def extract(h, p):
    total = {}
    for g in range(N + 1):
        plus(total, h.get((p, g), {}))

    def k(a, b, c):
        return total.get((0,) * a + (1,) * b + (2,) * c, 0).real

    # Remove the higher Watson operators as complete polynomials, including
    # the lower-length monomials generated by noncommuting angular components.
    for n in range(N // 2, 4, -1):
        for asymmetric in (False, True):
            m = n - int(asymmetric)
            for j in range(m + 1):
                coefficient = k(2 * j, m - j, m - j + 2 * int(asymmetric))
                if not coefficient:
                    continue
                angular = ang_power(1, 2 * j)
                if asymmetric:
                    angular = plus(mul(angular, Y), mul(Y, angular))
                plus(total, mul(ang_power(0, m - j), angular), -coefficient)
    excess = max((abs(value) for word, value in total.items() if len(word) > 8), default=0.)
    if excess > 1e-9:
        raise ValueError(f"Unsubtracted high-degree Watson coefficients: {excess}")

    a0, a1, a2, a3, a4 = [k(2 * i, 4 - i, 4 - i) for i in range(5)]
    b0, b1, b2, b3 = [k(2 * i, 3 - i, 5 - i) for i in range(4)]
    octic = [
        a0,
        a1 - 4 * a0,
        a2 - 3 * a1 + 6 * a0,
        a3 - 2 * a2 + 3 * a1 - 4 * a0,
        a4 - a3 + a2 - a1 + a0,
        b0,
        b1 - 3 * b0,
        b2 - 2 * b1 + 3 * b0,
        b3 - b2 + b1 - b0,
    ]

    def subtract(n, diagonal, asymmetry):
        for i, c in enumerate(diagonal):
            plus(total, mul(ang_power(0, n - i), ang_power(1, 2 * i)), -c)
        for i, c in enumerate(asymmetry):
            z = ang_power(1, 2 * i)
            plus(total, mul(ang_power(0, n - i - 1), plus(mul(z, Y), mul(Y, z))), -c)

    subtract(4, octic[:5], octic[5:])
    c0, c1, c2, c3 = [k(2 * i, 3 - i, 3 - i) for i in range(4)]
    e0, e1, e2 = [k(2 * i, 2 - i, 4 - i) for i in range(3)]
    sextic = [
        c0,
        c1 - 3 * c0,
        c2 - 2 * c1 + 3 * c0,
        c3 - c2 + c1 - c0,
        e0,
        e1 - 2 * e0,
        e2 - e1 + e0,
    ]
    subtract(3, sextic[:4], sextic[4:])
    a, b, c, d, e = k(0, 2, 2), k(2, 1, 1), k(4, 0, 0), k(0, 1, 3), k(2, 0, 2)
    quartic = [-a, 2 * a - b, -c + b - a, -d, d - e]
    return [*quartic, *sextic, *octic]


def constants(omega, labels, occupation, *, workers=1, checkpoint_root=None):
    """Return the individual constants for both Taylor/contact conventions."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if checkpoint_root is not None:
        directory = _checkpoint_directory(checkpoint_root, omega, labels, occupation, workers)
        final = directory / "constants.npz"
        if final.is_file():
            with np.load(final, allow_pickle=False) as archive:
                _validate_checkpoint(archive, final, directory.name)
                values = archive["strict"], archive["evaluated_first"]
                if any(v.shape != (len(NAMES),) or v.dtype.kind != "f"
                       or not np.all(np.isfinite(v)) for v in values):
                    raise ValueError(f"Invalid final constants in {final}")
                return values
    moments = closed_moments(omega, labels, occupation, workers=workers,
                             checkpoint_root=checkpoint_root)
    ordered_input = order_angular_words(moments)
    summed_input = {(0, g): {} for g in range(N + 1)}
    for (p, g), coefficients in ordered_input.items():
        plus(summed_input[0, g], coefficients)
    reduced = apply_rotational_contact(ordered_input, P + 1)
    order_by_order = np.sum([extract(reduced, p) for p in range(P + 1)], axis=0)
    evaluate_first = np.array(extract(apply_rotational_contact(summed_input, 1), 0))
    if checkpoint_root is not None:
        _write_checkpoint(final, directory.name,
                          {"strict": order_by_order, "evaluated_first": evaluate_first})
    return order_by_order, evaluate_first


def main():
    global P, N, ZMAX, POW3, GROUPS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Packed tensor data (.npz)")
    parser.add_argument("output", type=Path, help="Output constants (.json)")
    parser.add_argument("--mode", type=int, default=1, help="Fundamental mode (1-based)")
    parser.add_argument("--vibrational-order", type=int, default=P, help="Vibrational Taylor cutoff")
    parser.add_argument("--angular-order", type=int, default=N, help="Angular cutoff, at least eight and even")
    parser.add_argument("--workers", type=int, default=1, help="Threads for the sparse contractions")
    parser.add_argument("--checkpoint-dir", type=Path, help="Save and resume completed blocks and states")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.vibrational_order < 2 or args.angular_order < 8 or args.angular_order % 2:
        parser.error("use a vibrational order of at least two and an even angular order of at least eight")
    P, N = args.vibrational_order, args.angular_order
    ZMAX = (P + N) // 2
    POW3 = [3**g for g in range(N + 1)]
    GROUPS = sorted(product(range(P + 1), range(N + 1)), key=sum)
    omega, potential, metric, scalar = read_tensors(args.input)
    if not 1 <= args.mode <= len(omega):
        parser.error("--mode must select one of the input normal modes")
    labels = vertices(potential, metric, scalar, len(omega))
    ground = (0,) * len(omega)
    fundamental = tuple(int(i == args.mode - 1) for i in range(len(omega)))
    lower = constants(omega, labels, ground, workers=args.workers, checkpoint_root=args.checkpoint_dir)
    upper = constants(omega, labels, fundamental, workers=args.workers, checkpoint_root=args.checkpoint_dir)
    output = {
        "units": "cm^-1",
        "reduction": "Watson A, Ir",
        "taylor_order": P,
        "angular_order": N,
        "fundamental_mode": args.mode,
    }
    for name, g, v in zip(("strict", "evaluated_first"), lower, upper):
        output[name] = {
            state: dict(zip(NAMES, map(float, values)))
            for state, values in (("ground", g), ("fundamental", v), ("shift", v - g))
        }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
