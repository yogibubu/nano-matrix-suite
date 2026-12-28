"""Bounded, overlap-matched line comparisons after a saved support enlargement.

Uses exact saved eigenvector coefficients at both endpoints. Missing bare
moments are acquired with the declared support guard; failure leaves an
explicit incomplete result, never a zero-filled transition probability.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import time

import numpy as np
from threadpoolctl import threadpool_limits
from requalify_cascade import atomic, sha, result_from_reference
from prepare_cascade_case import load_field
from exact_property_selection import ExactPropertySelection
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def endpoint_block(ref, root):
    for k in range(int(ref['block_count'])):
        ids = ref[f'indices_{k}']
        hit = np.flatnonzero(ids == root)
        if len(hit):
            return ids, ref[f'c_{k}'], int(hit[0])
    return np.array([root]), np.ones((1, 1), complex), 0


def match_endpoint(old, new, root, capture=.99):
    oi, oc, oj = endpoint_block(old, root)
    ni, nc, _ = endpoint_block(new, root)
    lookup = dict(zip(map(int, ni), range(len(ni))))
    embedded = np.zeros(len(ni), complex)
    for i, value in zip(oi, oc[:, oj]):
        if value != 0 and int(i) not in lookup:
            raise ValueError('Enlargement split the old endpoint support')
        if int(i) in lookup:
            embedded[lookup[int(i)]] = value
    overlaps = abs(embedded.conj() @ nc)**2
    np.testing.assert_allclose(overlaps.sum(), 1., atol=2e-9)
    order = np.argsort(overlaps)[::-1]
    count = int(np.searchsorted(np.cumsum(overlaps[order]), capture)) + 1
    selected = order[:count]
    return (oi, oc[:, oj]), (ni, nc[:, selected]), dict(
        original_root=int(root), matched_roots=ni[selected].tolist(),
        overlap_probabilities=overlaps[selected].tolist(),
        captured_overlap=float(overlaps[selected].sum()),
        external_weight_best=float(np.sum(abs(nc[ni >= len(old['states']), order[0]])**2)))


def required_pairs(left, right):
    li, lc = left; ri, rc = right
    li = li[np.any(np.asarray(lc).reshape(len(li), -1) != 0, axis=1)]
    ri = ri[np.any(np.asarray(rc).reshape(len(ri), -1) != 0, axis=1)]
    return {tuple(sorted((int(i), int(j)))) for i in li for j in ri}


def contract(left, right, orders):
    li, lc = left; ri, rc = right
    lc = np.asarray(lc).reshape(len(li), -1)
    rc = np.asarray(rc).reshape(len(ri), -1)
    output = np.zeros((lc.shape[1], rc.shape[1], 6), complex)
    for i, a in zip(li, lc):
        if not np.any(a):
            continue
        for j, b in zip(ri, rc):
            if not np.any(b):
                continue
            key = tuple(sorted((int(i), int(j))))
            value = orders[key].sum(axis=0)
            if i > j:
                value = value.conj()
            output += a.conj()[:, None, None] * b[None, :, None] * value
    return output


def read_orders(archive, identity, wanted):
    found = {}
    for path in sorted((archive / 'bare_parts').glob('part_*.npz')):
        if not path.stem[5:].isdigit():
            continue
        with np.load(path) as z:
            if str(z['identity']) != identity:
                raise ValueError('Moment journal identity mismatch')
            pairs = z['pairs']
            rows = [(k, tuple(map(int, pair))) for k, pair in enumerate(pairs)
                    if tuple(map(int, pair)) in wanted]
            if rows:
                values = z['orders']
                for k, pair in rows:
                    if pair in found:
                        np.testing.assert_array_equal(found[pair], values[k])
                    found[pair] = values[k].copy()
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('case', 'old-model', 'new-model', 'old-archive', 'new-archive', 'selection', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--compute-host', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seconds', type=float, default=900)
    parser.add_argument('--maximum-pairs', type=int, default=20000)
    args = parser.parse_args()
    if socket.gethostname() != args.compute_host or args.compute_host != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    start = time.monotonic(); args.output.mkdir(parents=True, exist_ok=True)
    old = np.load(args.old_model / 'reference.npz')
    new = np.load(args.new_model / 'reference.npz')
    states = new['states']
    np.testing.assert_array_equal(states[:len(old['states'])], old['states'])
    for key in ('frequencies_cm', 'virtual_fermi_shifts', 'virtual_fermi_zero_cm'):
        np.testing.assert_array_equal(old[key], new[key])
    fixed = {str(p.resolve()): sha(p) for p in (
        args.old_model / 'reference.npz', args.new_model / 'reference.npz',
        args.case / 'field.npz', args.case / 'dipole.npz', args.selection, Path(__file__))}
    if (args.output / 'inputs.json').exists():
        if json.loads((args.output / 'inputs.json').read_text()) != fixed:
            raise ValueError('Existing output belongs to different inputs')
    else:
        atomic(args.output / 'inputs.json', fixed)
    selection = json.loads(args.selection.read_text())
    plans = []; wanted = [set(), set()]
    for line in selection:
        lower = match_endpoint(old, new, line['lower'])
        upper = match_endpoint(old, new, line['upper'])
        endpoints = [(lower[k], upper[k]) for k in (0, 1)]
        pairs = [required_pairs(*endpoint) for endpoint in endpoints]
        for k in (0, 1):
            wanted[k].update(pairs[k])
        plans.append((line, endpoints, pairs, [lower[2], upper[2]]))
    if max(map(len, wanted)) > args.maximum_pairs:
        raise ValueError('Declared bare-pair budget exceeded')
    atomic(args.output / 'plan.json', dict(required_pairs=list(map(len,wanted)),
        selection=[dict(selection=line, endpoint_mapping=mapping)
                   for line, _, _, mapping in plans], coefficient_cutoff=0.))
    def status(phase, **kw):
        atomic(args.output / 'status.json', dict(phase=phase, elapsed_s=time.monotonic()-start, **kw))
    status('reading-saved-orders', required=[len(p) for p in wanted])
    values = [read_orders(p, str(r['identity']), wanted[k]) for k, (p, r) in enumerate(
        ((args.old_archive, old), (args.new_archive, new)))]
    archived_new = sorted(values[1])
    controls_new = set(archived_new[len(archived_new)//2:len(archived_new)//2+1])
    if archived_new:
        controls_new.add(max(archived_new, key=lambda p: np.linalg.norm(values[1][p][2])))
        controls_new.add(max(archived_new, key=lambda p: np.linalg.norm(values[1][p].sum(0))))
    for k, ref in enumerate((old, new)):
        cached = args.output / f'acquired_{k}.npz'
        if cached.exists():
            with np.load(cached) as z:
                if str(z['identity']) != str(ref['identity']):
                    raise ValueError('Acquired moment identity mismatch')
                values[k].update({tuple(pair): value for pair, value in zip(z['pairs'], z['orders'])})
    field = load_field(args.case)
    with np.load(args.case / 'field.npz') as z:
        if 'quartic_coverage' in z:
            from dataclasses import replace
            field = replace(field, quartic_coverage=str(z['quartic_coverage']))
    with np.load(args.case / 'dipole.npz') as z:
        d1, d2, d3 = (z[k] for k in ('D1', 'D2', 'D3_repeated_model'))
    prop = SonicPropertyDerivatives(np.r_[d1,d1], np.r_[d2,np.zeros_like(d2)], np.r_[d3,np.zeros_like(d3)])
    controls = dict(modalized=_modalize_sonic_field(field), maximum_work=1000000000,
                    moment_cache_bytes=0, field_cache_bytes=64*1024**2,
                    structural_cache_bytes=64*1024**2, support_wave_limit=.3)
    providers = [NativeResonantProperty.from_gvpt2(result_from_reference(old), field, prop, **controls)]
    providers.append(NativeResonantProperty.from_gvpt2(result_from_reference(new), field, prop,
                                                    prepared=providers[0], **controls))
    status('checking-reused-enlarged-moments', controls=len(controls_new))
    fresh_error = 0.
    for pair in sorted(controls_new):
        actual = providers[1].moments(states[[pair[0]]], states[[pair[1]]])[0]
        expected = values[1][pair]
        fresh_error = max(fresh_error, float(np.max(abs(actual-expected))))
        np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=2e-10)
    failures = [{}, {}]; acquired = [0, 0]; reused = list(map(len, values))
    for k, provider in enumerate(providers):
        missing = np.array(sorted(wanted[k] - values[k].keys()), np.int64).reshape(-1, 2)
        zero = ExactPropertySelection(states, provider).zeros(missing)
        for pair in missing[zero]:
            values[k][tuple(pair)] = np.zeros((3,6), complex)
        missing = missing[~zero]
        status('acquiring-selected-moments', model=k, missing=len(missing), reused=reused)
        def evaluate(pair):
            if time.monotonic()-start >= args.seconds:
                return tuple(pair), None, dict(reason='wall-time budget')
            try:
                value = provider.moments(states[pair[:1]], states[pair[1:]])[0]
                return tuple(pair), value, None
            except ValueError as error:
                if not error.args or error.args[0] != 'resonant support required':
                    raise
                _, n, shift, real, imag, gap = error.args
                return tuple(pair), None, dict(reason=error.args[0], occupations=[n.tolist(),(n+shift).tolist()],
                                               numerator_cm=[real,imag],gap_cm=gap)
        # Bounded packets avoid queuing the whole budget after a guard failure.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for first in range(0, len(missing), args.workers):
                for pair, value, error in pool.map(evaluate, missing[first:first+args.workers]):
                    if error is None:
                        values[k][pair] = value; acquired[k] += 1
                    else:
                        failures[k][pair] = error
                cached_pairs = sorted(values[k])
                pending = args.output / f'acquired_{k}.pending.npz'
                np.savez_compressed(pending, identity=str((old,new)[k]['identity']),
                                    pairs=np.asarray(cached_pairs,np.int64),
                                    orders=np.array([values[k][p] for p in cached_pairs]))
                pending.replace(args.output / f'acquired_{k}.npz')
                status('acquiring-selected-moments', model=k, acquired=acquired, failed=len(failures[k]))
                if failures[k] or time.monotonic()-start >= args.seconds:
                    break
    reports = []
    for line, endpoints, pairs, mapping in plans:
        row = dict(selection=line, endpoint_mapping=mapping, comparisons=[])
        for k, ref in enumerate((old, new)):
            absent = pairs[k] - values[k].keys()
            record = dict(complete=not absent, missing_pairs=len(absent),
                          support_failures=[dict(pair=list(pair), **failures[k][pair])
                                            for pair in sorted(pairs[k] & failures[k].keys())])
            if not absent:
                mu = contract(*endpoints[k], values[k])
                ids = [[line['lower']], [line['upper']]] if k == 0 else [m['matched_roots'] for m in mapping]
                frequency = ref['energies_cm'][ids[1]][None,:] - ref['energies_cm'][ids[0]][:,None]
                strength = np.stack([np.sum(abs(mu[...,sl])**2, axis=-1)
                                     for sl in (slice(0,3),slice(3,6))],axis=-1)
                rate = EINSTEIN_PER_CM3_AU2 * np.maximum(frequency,0)[...,None]**3 * strength
                record.update(frequency_cm=frequency.tolist(), strength_au=strength.tolist(),
                              rates_s_inverse=rate.tolist(), summed_rates_s_inverse=rate.sum((0,1)).tolist())
            row['comparisons'].append(record)
        reports.append(row)
    for path, digest in fixed.items():
        assert sha(Path(path)) == digest
    report = dict(verified=True, scope='Selected lines and 99%-overlap endpoint subspaces; no cascade',
                  models=[str(old['identity']),str(new['identity'])], elapsed_s=time.monotonic()-start,
                  fresh_enlarged_controls=[list(p) for p in sorted(controls_new)],
                  maximum_fresh_control_error_au=fresh_error,
                  reused_pairs=reused, acquired_pairs=acquired, lines=reports,
                  all_lines_complete=all(c['complete'] for r in reports for c in r['comparisons']))
    atomic(args.output / 'comparison.json', report)
    status('finished', all_lines_complete=report['all_lines_complete'])


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
