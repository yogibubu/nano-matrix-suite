"""Time exact degree-seven acceleration on distributed saved-column pairs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import inspect
import json
from pathlib import Path
import socket
from threading import local
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits
import saturated_second_order

from complete_fixed_ranked_column import fast_orders, packet_partners
from exact_property_selection import ExactPropertySelection
from prepare_cascade_case import load_field
from requalify_cascade import atomic, result_from_reference, sha
from saturated_second_order import prepare, saturated_moments, workspace
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('case', 'model', 'checkpoint', 'output'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--workers', default=12, type=int)
    parser.add_argument('--fused-wave', action='store_true')
    args = parser.parse_args()
    if socket.gethostname() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    cfg = json.loads((args.checkpoint/'inputs.json').read_text())
    model = args.model/'reference.npz'
    force, dipole = (args.case/name for name in ('field.npz', 'dipole.npz'))
    for path in (model, force, dipole):
        if sha(path) != cfg['files'][str(path.resolve())]:
            raise ValueError('Fixed physical inputs differ')
    field = load_field(args.case)
    with np.load(force) as z:
        if 'quartic_coverage' in z:
            field = replace(field, quartic_coverage=str(z['quartic_coverage']))
    with np.load(dipole) as z:
        d1, d2, d3 = (z[key] for key in ('D1', 'D2', 'D3_repeated_model'))
    prop = SonicPropertyDerivatives(np.r_[d1, d1], np.r_[d2, np.zeros_like(d2)], np.r_[d3, np.zeros_like(d3)])
    with np.load(model) as ref:
        states = ref['states']
        identity = str(ref['identity'])
        provider = NativeResonantProperty.from_gvpt2(result_from_reference(ref), field, prop,
            modalized=_modalize_sonic_field(field), support_wave_limit=np.inf, maximum_work=10**9,
            moment_cache_bytes=0, field_cache_bytes=64*1024**2, structural_cache_bytes=64*1024**2)
    with np.load(args.checkpoint/'inventory.npz') as inv:
        sources, targets = inv['sources'], inv['targets']
    priority = np.full(len(states), -1, np.int64)
    priority[sources] = np.arange(len(sources))
    is_target = np.zeros(len(states), bool)
    is_target[targets] = True
    select = ExactPropertySelection(states, provider)
    allowed = np.zeros(1 << int(int(np.max(np.r_[select.labels, select.allowed])).bit_length()), bool)
    allowed[select.allowed] = True
    screen = states.sum(1), select.labels, allowed, priority, is_target
    samples = []
    for i in sources[np.linspace(0, len(sources)-1, 48, dtype=int)]:
        js, degrees = packet_partners(i, targets, states, *screen)
        pick = np.unique(np.linspace(0, len(js)-1, min(len(js), 384), dtype=int))
        samples.append((np.repeat(states[i:i+1], len(pick), axis=0), states[js[pick]], degrees[pick]))
    tables = prepare(provider.data)
    caches = local()

    def evaluate(sample, faster):
        initial, final, degrees = sample
        if not faster:
            return fast_orders(provider, initial, final, degrees)
        saturated = degrees == 7
        values = np.zeros((len(initial), 3, provider.components), complex)
        values[~saturated] = fast_orders(provider, initial[~saturated], final[~saturated], degrees[~saturated])
        if not hasattr(caches, 'plans'):
            caches.plans = workspace()
        values[saturated, 2] = saturated_moments(initial[saturated], final[saturated], provider.data,
                                                  tables, caches.plans)
        return values

    original_data = provider.data
    modes = [('baseline', False, False), ('saturated', False, True)]
    if args.fused_wave:
        modes = [('baseline', False, False), ('fused', True, False), ('combined', True, True)]
    for name, fuse, faster in modes:
        provider.data = original_data._replace(fuse_wave_products=fuse) if fuse else original_data
        evaluate(tuple(x[:16] for x in samples[0]), faster)
    print(json.dumps(dict(phase='compiled', states=len(states), partners=cfg['partners'])), flush=True)
    times = {name: [] for name, _, _ in modes}
    results = {}
    for name, fuse, faster in (*modes, *reversed(modes)):
        provider.data = original_data._replace(fuse_wave_products=fuse) if fuse else original_data
        start = monotonic()
        with ThreadPoolExecutor(args.workers) as pool:
            values = np.concatenate(list(pool.map(lambda sample: evaluate(sample, faster), samples)))
        times[name].append(monotonic()-start)
        if name in results:
            np.testing.assert_array_equal(values, results[name])
        results[name] = values
        print(json.dumps(dict(phase='timed', method=name, seconds=times[name][-1])), flush=True)
    candidates = [name for name, _, _ in modes[1:]]
    for name in candidates:
        np.testing.assert_allclose(results[name], results['baseline'], atol=2e-12, rtol=2e-10)
    best = min(candidates, key=lambda name: np.median(times[name]))
    report = dict(identity=identity, states=len(states), partners=cfg['partners'], workers=args.workers,
        kernel_sha256=sha(Path(saturated_second_order.__file__)),
        native_sha256=sha(Path(inspect.getfile(NativeResonantProperty))),
        baseline_native_sha256=next(digest for path, digest in cfg['files'].items()
                                    if Path(path).name=='native_resonant_property.py'),
        physics_sha256={path.name:cfg['files'][str(path.resolve())] for path in (model,force,dipole)},
        pairs=len(values), degrees=np.bincount(np.concatenate([s[2] for s in samples]), minlength=8).tolist(),
        maximum_error_au=float(np.max(abs(results[best]-results['baseline']), initial=0)),
        speedup=float(np.median(times['baseline'])/np.median(times[best])),
        method=best, times_s=times)
    atomic(args.output, report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
