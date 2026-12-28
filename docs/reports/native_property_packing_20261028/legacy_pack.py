"""Unmodified pre-optimization packing reference for matched benchmarks."""
from __future__ import annotations
import numpy as np
from matrix_trinity.native_resonant_property import _Data

def _pack(reduced):
    field = reduced.field
    rng = np.random.default_rng(9371)
    weights = rng.integers(1, np.iinfo(np.uint64).max, size=len(field.frequencies), dtype=np.uint64)
    def code(row):
        return int(np.asarray(row, np.int64).astype(np.uint64)@weights)
    tables = [field.base['c'], field.base['h'], *(reduced.base[f'p{k}'] for k in range(3))]
    shifts, hashes, offsets, terms = [], [], [0], [0]
    modes, annih, creation, coefficients = [], [], [], []
    for table in tables:
        for shift, polynomial in sorted(table.items(), key=lambda item: code(item[0])):
            shifts.append(shift); hashes.append(code(shift))
            for (u, v), value in polynomial.items():
                active = [i for i, (a, b) in enumerate(zip(u, v)) if a or b]
                modes.append(active); creation.append([u[i] for i in active]); annih.append([v[i] for i in active])
                coefficients.append(np.broadcast_to(value, (reduced.components,)).copy())
            terms.append(len(modes))
        offsets.append(len(shifts))
    width = max(map(len, modes), default=0)
    def padded(rows, fill):
        result = np.full((len(rows), width), fill, np.int64)
        for i, row in enumerate(rows):
            result[i, :len(row)] = row
        return result
    mask = {n: tuple(p for p in partners if p != n) for n, partners in field.exclusions.items()}
    mask = {n: partners for n, partners in mask.items() if partners}
    mask_states = sorted(mask, key=code)
    mask_offsets, targets = [0], []
    for n in mask_states:
        targets.extend(mask[n]); mask_offsets.append(len(targets))
    count = len(weights)
    return _Data(np.asarray(field.frequencies, float), np.asarray(shifts, np.int64).reshape(-1, count),
        np.asarray(hashes, np.uint64), weights, np.asarray(offsets, np.int64), np.asarray(terms, np.int64),
        padded(modes, -1), padded(annih, 0), padded(creation, 0),
        np.asarray(coefficients, complex).reshape(-1, reduced.components),
        np.asarray(mask_states, np.int64).reshape(-1, count), np.asarray([code(s) for s in mask_states], np.uint64),
        np.asarray(mask_offsets, np.int64), np.asarray(targets, np.int64).reshape(-1, count), field.tolerance, True)

