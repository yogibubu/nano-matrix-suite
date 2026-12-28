"""Sparse closed contractions reused from the centrifugal standalone.

Each request owns its grading and workspace; no mutable module-wide orders.
The contraction, parity/reachability pruning and checkpoint stages are the
existing standalone algorithm. Rotational reduction remains in its native owner.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement, product
from math import factorial, prod
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import numpy as np
import scipy
from scipy.sparse import csr_matrix


class SparseCentrifugalContraction:
    def __init__(self, taylor_order, angular_order, gap_tolerance_cm, workspace_bytes):
        self.P, self.N = taylor_order, angular_order
        self.ZMAX = (taylor_order + angular_order) // 2
        self.POW3 = [3**g for g in range(angular_order + 1)]
        self.GROUPS = sorted(product(range(taylor_order + 1), range(angular_order + 1)), key=sum)
        self.gap_tolerance_cm = gap_tolerance_cm
        self.SPARSE_PRODUCT_TEMPORARY_BYTES = workspace_bytes

    def reachable_sectors(self, blocks, sectors, size):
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
        for p, g in reversed(self.GROUPS[1:]):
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
        for p, g in self.GROUPS[1:]:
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


    def _write_contraction_checkpoint(self, path, fingerprint, sigma, wave):
        arrays = {}
        for prefix, blocks in (("sigma", sigma), ("wave", wave)):
            arrays.update({f"{prefix}_{p}_{g}": value for (p, g), value in blocks.items()})
        self._write_checkpoint(path, fingerprint, arrays)


    def _write_checkpoint(self, path, fingerprint, arrays):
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


    def _read_contraction_checkpoint(self, path, fingerprint, prefix):
        with np.load(path, allow_pickle=False) as archive:
            self._validate_checkpoint(archive, path, fingerprint)
            return {
                tuple(map(int, name.split("_")[1:])): archive[name]
                for name in archive.files if name.startswith(prefix + "_")
            }


    def _validate_checkpoint(self, archive, path, fingerprint):
        if archive["fingerprint"].item() != fingerprint or archive["stage"].item() != path.stem:
            raise ValueError(f"Incompatible checkpoint: {path}")


    def _checkpoint_directory(self, root, omega, labels, target, workers):
        # Bind the checkpoint to the actual numerical input and build.
        contract = sha256(Path(__file__).read_bytes())
        contract.update(str((np.__version__, scipy.__version__, self.P, self.N, self.ZMAX, target,
                             workers, self.SPARSE_PRODUCT_TEMPORARY_BYTES, self.gap_tolerance_cm)).encode())
        contract.update(np.asarray(omega).tobytes())
        for key, row in labels.items():
            contract.update(repr(key).encode())
            for position, coefficient in row.items():
                contract.update(repr((position, complex(coefficient))).encode())
        return Path(root) / contract.hexdigest()


    def closed_moments(self, omega, labels, target, *, workers=1, checkpoint_root=None):
        if workers < 1:
            raise ValueError("workers must be positive")
        # Group words by excursions between returns to d=0. Away from the target
        # denominator coefficients are [z^k](D+z)^-1. Their geometric convolution
        # is exactly the SI complete homogeneous sum B_a.
        n_modes = len(omega)
        zero = (0,) * n_modes
        shell = sum(target) + 3 * self.P // 2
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
        for p in range(self.P + 1):
            allowed = distance <= 3 * min(p, self.P - p)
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
        vectorize = shape[0] * row_bytes <= self.SPARSE_PRODUCT_TEMPORARY_BYTES
        # Allocate both lookup caches against a common memory budget.
        bytes_per_state = 24 if vectorize else 144
        cache_size = max(1, min(4096, self.SPARSE_PRODUCT_TEMPORARY_BYTES // (bytes_per_state * shape[0])))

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
                batch_rows = max(1, self.SPARSE_PRODUCT_TEMPORARY_BYTES // (2 * row_bytes))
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
        if np.any(abs(gap) <= self.gap_tolerance_cm):
            active = {(p, g): sector[p, g % 2] for p, g in self.GROUPS}
        else:
            active = self.reachable_sectors(blocks, sector, shape[0])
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
        tile_from = self.N - 1 if self.N >= 10 and all(g <= 2 for _, g in vertex_degrees) else self.N + 1
        low_groups = [group for group in self.GROUPS if group[1] < tile_from]
        high_groups = [group for group in self.GROUPS if group[1] >= tile_from]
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
            directory = self._checkpoint_directory(checkpoint_root, omega, labels, target, workers)
            fingerprint = directory.name
            checkpoints[steps.index((*low_groups[-1], None))] = directory / "boundary.npz"
            for suffix in range(3) if high_groups else ():
                end = steps.index((*high_groups[-1], suffix))
                checkpoints[end] = directory / f"angular-{suffix}.npz"
            for end, saved in reversed(checkpoints.items()):
                if saved.is_file():
                    sigma = self._read_contraction_checkpoint(saved, fingerprint, "sigma")
                    pending = steps[end + 1:]
                    if pending:
                        wave = self._read_contraction_checkpoint(
                            directory / "boundary.npz", fingerprint, "wave")
                    break
        start = len(steps) - len(pending)
        with ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
            for index, (p, g, suffix) in enumerate(pending, start):
                outgoing_id = sector_id[p, g] if (p, g) in retained else empty_id
                ns = sector_by_id[outgoing_id]
                maxz = 1 + (self.P + self.N - p - g) // 2
                stride = 1 if suffix is None else 3
                width = self.POW3[g] // stride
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
                            words = self.POW3[gg] // stride
                            jobs.append((idx * words, words, prior, exit_row, qm))
                        del prior

                # Angular-word ranges write to disjoint slices; every word sees
                # the same ordered vertex updates as in serial. Share the prior
                # amplitudes and divide the temporary workspace among workers.
                lanes = 1
                if pool is not None and len(jobs) > 1:
                    lanes = min(workers, width, max(1, cur.nbytes // (8 * 1024**2)))
                lane_width = (width + lanes - 1) // lanes
                lane_budget = self.SPARSE_PRODUCT_TEMPORARY_BYTES // lanes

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
                            sigma[p, g] = np.zeros((maxz + 1, self.POW3[g]), dtype)
                        sigma[p, g][:, suffix::stride] = direct
                valid = np.any(cur, axis=(1, 2))
                if np.any(valid):
                    gaps = gap[ns - 1]
                    if np.any((abs(gaps) <= self.gap_tolerance_cm) & valid):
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
                    self._write_contraction_checkpoint(checkpoints[index], fingerprint, sigma, boundary)
        del wave
        restricted_vertex.cache_clear()

        def polynomial_product(a, b, maximum_grade=self.P + self.N):
            out = {}
            for (p, g), x in a.items():
                for (q, h), y in b.items():
                    key = p + q, g + h
                    if key[0] > self.P or key[1] > self.N or sum(key) > maximum_grade:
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
            {key: sigma[key][z] for key in self.GROUPS
             if key in sigma and z < len(sigma[key]) and np.any(sigma[key][z])}
            for z in range(self.ZMAX + 1)
        ]
        for m in range(1, (self.P + self.N) // 2 + 1):
            nxt = {}
            for (_, z), old in accum.items():
                for k in range(self.ZMAX + 1 - z):
                    # An exponent above m needs at least z+k-m more
                    # excursions to contribute to either residue. Each
                    # excursion adds at least two to the combined degree.
                    exponent = z + k
                    maximum_grade = self.P + self.N - 2 * max(exponent - m, 0)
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
        for n in range(1, (self.P + self.N) // 2 + 1):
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

