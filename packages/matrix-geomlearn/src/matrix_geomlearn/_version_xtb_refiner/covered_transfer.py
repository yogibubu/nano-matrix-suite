"""Source-only coverage splitting and precise internal-coordinate evaluation.

This experiment has no Cartesian reconstruction loss and no dihedral targets.
Four-atom plane context remains an input feature of the reference architecture.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .data import tensorize_batch
from .losses import angle_values, pair_distances
from .train import run_model

popcount = getattr(int, 'bit_count', lambda value: bin(value).count('1'))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def motifs(record):
    """Element/degree motifs with source geometry, never PCS2 target values."""
    xyz = np.asarray(record['hpcs2'], dtype=np.float64)
    degree = Counter(i for b in record['bonds'] for i in b['atoms'])
    labels = [(s, degree[i]) for i, s in enumerate(record['symbols'])]
    result = []
    for b in record['bonds']:
        i, j = b['atoms']
        result.append(('bond', tuple(sorted((labels[i], labels[j]))),
                       float(np.linalg.norm(xyz[i] - xyz[j]))))
    for i, j, k in record['angles']:
        a, b = xyz[i] - xyz[j], xyz[k] - xyz[j]
        value = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))
        result.append(('angle', (labels[j], tuple(sorted((labels[i], labels[k])))), float(value)))
    return result


def covered_split(hpcs, xtb, *, seed=20261015, val_size=32, test_size=34,
                  min_support=3, bond_window=0.05, angle_window=5., attempts=96):
    """Keep correlated scaffold groups intact; all holdout motifs need support.

    Both source domains are checked separately. Every held-out primitive needs
    >= min_support DISTINCT training molecules of matching element/degree motif
    within the specified geometry window. Multiple primitives never inflate it.
    Random restarts are chosen by SOURCE-only element/ring/geometry balance.
    Failure to attain exact sizes raises; constraints are never silently relaxed.
    """
    if min_support < 1 or min(bond_window, angle_window) <= 0 or attempts < 1:
        raise ValueError('Invalid coverage thresholds')
    if min(val_size, test_size) < 1 or val_size + test_size >= len(hpcs):
        raise ValueError('Invalid holdout sizes')
    hpcs = sorted(hpcs, key=lambda r: r['name'])
    xtb_by_name = {r['name']: r for r in xtb}
    names = [r['name'] for r in hpcs]
    if len(set(names)) != len(names) or set(names) != set(xtb_by_name):
        raise ValueError('Paired source records must have identical unique names')
    domains = [hpcs, [xtb_by_name[name] for name in names]]
    n = len(names)
    all_bits = (1 << n) - 1
    # Union group membership across BOTH source domains and the historical
    # scaffold IDs: changes in inferred connectivity must not split a family.
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    groups = defaultdict(set)
    for domain in domains:
        for i, row in enumerate(domain):
            for key in row.get('coverage_groups', [row['scaffold']]):
                groups[key].add(i)
    for members in groups.values():
        ids = sorted(members)
        for i in ids[1:]:
            parent[find(i)] = find(ids[0])
    grouped = defaultdict(list)
    for i in range(n):
        grouped[find(i)].append(i)
    group_rows = sorted(grouped.values(), key=lambda ids: names[ids[0]])
    group_bits = [sum(1 << i for i in ids) for ids in group_rows]
    support = [set() for _ in range(n)]
    for domain in domains:
        features = [motifs(row) for row in domain]
        index = defaultdict(list)
        for i, rows in enumerate(features):
            for kind, key, value in rows:
                index[(kind, key)].append((i, value))
        for i, rows in enumerate(features):
            for kind, key, value in rows:
                window = bond_window if kind == 'bond' else angle_window
                matches = {j for j, other in index[(kind, key)] if abs(value - other) <= window}
                support[i].add(sum(1 << j for j in matches))
    group_queries = [set.union(*(support[i] for i in ids)) for ids in group_rows]
    eligible = [g for g, bits in enumerate(group_bits)
                if all(popcount(q & (all_bits ^ bits)) >= min_support for q in group_queries[g])]
    if sum(len(group_rows[g]) for g in eligible) < val_size + test_size:
        raise ValueError('Not enough covered molecules for requested holdouts; inspect split feasibility')
    # Balance indicators are all input-only. This is NOT full chemical-class
    # stratification: element sets, rings, size and angular regimes are proxies.
    elements = sorted({s for r in hpcs for s in r['symbols'] if s != 'H'})
    vectors = []
    for row in hpcs:
        angles = [v for kind, _, v in motifs(row) if kind == 'angle']
        heavy = sum(s != 'H' for s in row['symbols'])
        vectors.append([float(e in row['symbols']) for e in elements] + [
            float(len(row['bonds']) >= len(row['symbols'])),
            float(heavy <= 5), float(6 <= heavy <= 10), float(heavy > 10),
            float(any(v < 90 for v in angles)), float(any(v > 175 for v in angles))])
    vectors = np.asarray(vectors)
    eligible_ids = [i for g in eligible for i in group_rows[g]]
    target = vectors[eligible_ids].mean(axis=0)
    rng = random.Random(seed)
    best = None
    for attempt in range(attempts):
        remaining = all_bits
        queries = set()
        chosen = {'validation': [], 'test': []}
        order = list(eligible)
        rng.shuffle(order)
        # Alternate the order to avoid always prioritizing one holdout.
        splits = ('validation', 'test') if attempt % 2 else ('test', 'validation')
        for split in splits:
            size = val_size if split == 'validation' else test_size
            for g in order:
                ids, bits = group_rows[g], group_bits[g]
                if not remaining & bits or len(chosen[split]) + len(ids) > size:
                    continue
                proposed = remaining ^ bits
                new_queries = queries | group_queries[g]
                if all(popcount(q & proposed) >= min_support for q in new_queries):
                    remaining = proposed
                    queries = new_queries
                    chosen[split].extend(ids)
                if len(chosen[split]) == size:
                    break
        if len(chosen['validation']) != val_size or len(chosen['test']) != test_size:
            continue
        score = sum(float(np.abs(vectors[chosen[s]].mean(axis=0) - target).mean()) for s in chosen)
        candidate = (score, attempt, copy.deepcopy(chosen), remaining)
        if best is None or score < best[0]:
            best = candidate
    if best is None:
        raise ValueError('Unable to meet exact holdout sizes with intact groups and strict coverage')
    score, attempt, chosen, remaining = best
    assignment = {name: 'train' for name in names}
    for split, ids in chosen.items():
        for i in ids:
            assignment[names[i]] = split
    per_molecule = []
    for split, ids in chosen.items():
        for i in ids:
            counts = [popcount(q & remaining) for q in support[i]]
            assert counts and min(counts) >= min_support
            per_molecule.append(dict(name=names[i], split=split, minimum_train_support=min(counts)))
    for ids in group_rows:
        assert len({assignment[names[i]] for i in ids}) == 1
    return dict(assignment=assignment, counts=dict(Counter(assignment.values())), seed=seed,
                criterion=dict(minimum_distinct_train_molecules=min_support,
                    bond_window_angstrom=bond_window, angle_window_degrees=angle_window,
                    source_domains=['XTB', 'HPCS2'], motif='element and covalent degree',
                    group='union of source scaffold groups; entire groups kept together'),
                source_only_balance_score=score, chosen_attempt=attempt, attempts=attempts,
                eligible_molecules=len(eligible_ids),
                train_only_due_to_insufficient_support=sorted(names[i] for g in range(len(group_rows))
                    if g not in eligible for i in group_rows[g]),
                coverage=sorted(per_molecule, key=lambda r: (r['split'], r['name'])),
                target_values_or_model_errors_used=False)


def precise_batch(records, device=torch.device('cpu')):
    sample = tensorize_batch(records, device)
    loss_sample = dict(sample)
    loss_sample['source'] = sample['source_precise']
    loss_sample['target'] = torch.tensor([x for r in records for x in r['pcs2']],
                                        dtype=torch.float64, device=device)
    return sample, loss_sample


def load_model(path):
    from .model import GeometryRefiner
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = GeometryRefiner(**saved['model_config'])
    model.load_state_dict(saved['model'])
    return model.eval()


@torch.no_grad()
def evaluate_models(models, records, *, batch_size=16, detailed=False):
    pools = {kind: dict(source=[], corrected=[]) for kind in ('bond', 'angle')}
    systems = []
    raw_angle_errors, projected_angles = [], 0
    for m in models:
        m.eval()
    for start in range(0, len(records), batch_size):
        rows = records[start:start + batch_size]
        sample, precise = precise_batch(rows)
        outputs = [run_model(m, sample) for m in models]
        corrections = {key: torch.stack([o[key] for o in outputs]).mean(0).double()
                       for key in ('bond_correction', 'angle_correction')}
        offsets = {'bond': 0, 'angle': 0}
        system_rows = [dict(name=r['name'], split=r['split'], primitives={}) for r in rows]
        for kind, fn, key, factor in (
            ('bond', pair_distances, 'bond_correction', 1.),
            ('angle', angle_values, 'angle_correction', 180 / math.pi)):
            ids = sample['bonds' if kind == 'bond' else 'angles']
            source = fn(precise['source'], ids) * factor
            target = fn(precise['target'], ids) * factor
            pred = source + corrections[key] * factor
            raw_pred = pred.clone()
            if kind == 'angle':
                # Valid valence-angle targets lie in [0,180]. This fixed
                # inference prior cannot increase absolute error to such targets.
                # The TRAINING loss stays unprojected to avoid zero gradients.
                pred = pred.clamp(0., 180.)
                raw_angle_errors.extend((raw_pred - target).abs().tolist())
                projected_angles += int((raw_pred != pred).sum())
            errors = (pred - target).abs()
            baseline = (source - target).abs()
            if not torch.isfinite(pred).all():
                raise FloatingPointError('Nonfinite predictions')
            pools[kind]['source'].extend(baseline.tolist())
            pools[kind]['corrected'].extend(errors.tolist())
            for row, system in zip(rows, system_rows):
                atom_ids = [b['atoms'] for b in row['bonds']] if kind == 'bond' else row['angles']
                lo, hi = offsets[kind], offsets[kind] + len(atom_ids)
                system[f'{kind}_mae'] = float(errors[lo:hi].mean()) if hi > lo else None
                if detailed:
                    system['primitives'][kind] = [dict(atoms_1based=[i + 1 for i in atoms],
                        source=float(x), source_plus_delta_ml=float(y), pcs2=float(t),
                        raw_source_plus_delta_ml=float(raw),
                        corrected_abs_error=float(e), source_abs_error=float(e0))
                        for atoms, x, y, t, raw, e, e0 in zip(atom_ids, source[lo:hi], pred[lo:hi],
                                                      target[lo:hi], raw_pred[lo:hi], errors[lo:hi], baseline[lo:hi])]
                offsets[kind] = hi
        systems.extend(system_rows)
    metrics = {}
    for kind in pools:
        base = np.asarray(pools[kind]['source'])
        errors = np.asarray(pools[kind]['corrected'])
        unit = 'angstrom' if kind == 'bond' else 'degrees'
        metrics[f'{kind}_mae_{unit}'] = float(errors.mean()) if len(errors) else 0.
        metrics[f'source_{kind}_mae_{unit}'] = float(base.mean()) if len(base) else 0.
        metrics[f'{kind}_rmse_{unit}'] = float(np.sqrt(np.mean(errors ** 2))) if len(errors) else 0.
        metrics[f'{kind}_count'] = len(errors)
        metrics[f'{kind}_fraction_within_target'] = float(np.mean(errors <= (.001 if kind == 'bond' else .1))) if len(errors) else None
    metrics['selection_score'] = metrics['bond_mae_angstrom'] / .001 + metrics['angle_mae_degrees'] / .1
    metrics['angle_mae_degrees_unprojected'] = float(np.mean(raw_angle_errors)) if raw_angle_errors else 0.
    metrics['angle_predictions_projected'] = projected_angles
    if not detailed:
        return metrics
    cases = {}
    for kind in pools:
        eligible = sorted((r for r in systems if r[f'{kind}_mae'] is not None), key=lambda r: r[f'{kind}_mae'])
        cases[kind] = dict(best=eligible[0] if eligible else None, worst=eligible[-1] if eligible else None)
    invalid = {kind: sum(p['source_plus_delta_ml'] <= 0 if kind == 'bond' else
                        not 0 <= p['source_plus_delta_ml'] <= 180
                        for r in systems for p in r['primitives'][kind]) for kind in pools}
    return dict(metrics=metrics, systems=systems, best_worst=cases,
                physically_out_of_range_predictions=invalid, angle_predictions_clipped=True,
                angle_projection_degrees=[0., 180.], raw_predictions_retained=True)
