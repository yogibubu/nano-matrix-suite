"""Census a larger finite cascade and replay a bounded saved property sample.

This is a resource and kernel qualification, not a completed cooling cascade.
No field is fitted or acquired. The archived metric and resonance masks are kept.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401  # Local package imports.
from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.targeted_polyads import _decode
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--maximum-quanta', type=int, default=3)
    parser.add_argument('--cutoff-cm', type=float, default=3500.)
    parser.add_argument('--sample-pairs', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.case/'field.npz') as z:
        w, c, q, g1, g2 = (z[k] for k in ('frequencies_cm', 'cubic_cm',
            'semidiagonal_quartic_cm', 'metric_first_cm', 'metric_second_cm'))
    field = SonicVPT2Input(np.diag(w/CM_PER_HARTREE), c/CM_PER_HARTREE,
        q/CM_PER_HARTREE, np.diag(w/(HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE)),
        g1/(HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE),
        g2/(HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE), 0.,
        quartic_coverage='semidiagonal')
    with np.load(args.case/'dipole.npz') as z:
        d1, d2, d3 = (z[k] for k in ('D1', 'D2', 'D3_repeated_model'))
    derivatives = SonicPropertyDerivatives(np.concatenate((d1,d1)),
        np.concatenate((d2,np.zeros_like(d2))),
        np.concatenate((d3,np.zeros_like(d3))))
    with np.load(args.case.parent/'reference.npz') as z:
        actions = z['symmetry_actions']
    characters = np.sign(np.diagonal(actions, axis1=1, axis2=2)).T.astype(int)
    action_error = float(np.max(abs(actions-np.array([np.diag(a) for a in characters.T]))))
    if action_error > 1e-6:
        raise ValueError('Census requires resolved one-dimensional characters')
    dipole_characters = {tuple(characters[np.argmax(abs(component))]) for component in d1
                         if np.max(abs(component)) > 1e-10}
    counts, sectors, states = [], {}, []
    for order in range(args.maximum_quanta+1):
        count = 0
        for modes in combinations_with_replacement(range(len(w)), order):
            if sum(w[list(modes)]) > args.cutoff_cm:
                continue
            state = np.bincount(modes, minlength=len(w))
            states.append(state)
            char = tuple(np.prod(characters[list(modes)], axis=0)) if modes else (1,)*len(actions)
            sectors[char] = sectors.get(char,0)+1
            count += 1
        counts.append(count)
    n = len(states)
    print('Census states',n,'counts by quanta',counts,flush=True)
    allowed = sum(a*b for ca,a in sectors.items() for cb,b in sectors.items()
                  if tuple(np.array(ca)*cb) in dipole_characters)//2
    raw = json.loads((args.case/'cold_ch/polyads.json').read_text(), object_hook=_decode)['result']
    raw['states'] = tuple(map(tuple,raw['states']))
    result = SimpleNamespace(**raw)
    saved = np.load(args.case/'cold_ch/native_bare.npz')
    sample = np.flatnonzero(np.max(abs(saved['orders']),axis=(1,2)) > 1e-12)[:args.sample_pairs]
    pairs, expected = saved['pairs'][sample], saved['orders'][sample]
    old_states = np.asarray(result.states)
    modal = _modalize_sonic_field(field)
    measurements = []
    for workers in (1,4):
        start = perf_counter()
        provider = NativeResonantProperty.from_gvpt2(result,field,derivatives,
            modalized=modal,maximum_work=1000000000)
        provider.moments(old_states[pairs[:1,0]],old_states[pairs[:1,1]])
        build_warmup = perf_counter()-start
        print('Warmup',workers,'workers',build_warmup,'seconds',flush=True)
        # Rebuild after warmup to avoid a completed-moment cache advantage.
        provider = NativeResonantProperty.from_gvpt2(result,field,derivatives,
            modalized=modal,maximum_work=1000000000)
        start = perf_counter()
        def evaluate(pair):
            return provider.moments(old_states[pair[:1]],old_states[pair[1:]])[0]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            orders = np.asarray(list(pool.map(evaluate,pairs)))
        seconds = perf_counter()-start
        error = float(np.max(abs(orders-expected)))
        np.testing.assert_allclose(orders,expected,atol=2e-12,rtol=2e-10)
        measurements.append(dict(workers=workers,pairs=len(pairs),seconds=seconds,
            build_and_first_pair_warmup_seconds=build_warmup,
            maximum_amplitude_order_error_au=error))
        print('Sample verified',measurements[-1],flush=True)
    paths = [args.case/'field.npz',args.case/'dipole.npz',
        args.case.parent/'reference.npz',args.case/'cold_ch/polyads.json',
        args.case/'cold_ch/native_bare.npz',Path(__file__)]
    report = dict(modes=len(w),maximum_quanta=args.maximum_quanta,cutoff_cm=args.cutoff_cm,
        states=n,counts_by_quanta=counts,character_action_error=action_error,
        character_sector_sizes=sorted(sectors.values(),reverse=True),
        dipole_character_count=len(dipole_characters),
        symmetry_allowed_unordered_pairs=allowed,total_unordered_pairs=n*(n-1)//2,
        dense_six_real_cache_bytes=6*n*n*8,
        symmetry_filtered_six_real_pair_payload_bytes=allowed*6*8,
        retained_metric_first_norm=float(np.linalg.norm(g1)),
        retained_metric_second_norm=float(np.linalg.norm(g2)),
        saved_cold_domain_states=len(old_states),
        saved_cold_largest_block=max(map(lambda b:len(b['indices']),raw['blocks'])),
        property_sample=measurements,new_electronic_jobs=0,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        scope='Unfitted archived common-rDSD tangent. Census and saved cold-domain kernel replay only; full-catalog resonances, grouping and cooling coverage remain to be qualified. Pair payload excludes indices, complex orders and workspaces; existing runner still allocates its dense cache.')
    np.savez_compressed(args.output/'census.npz',states=states,frequencies_cm=w,
        sample_pairs=pairs,sample_orders=expected)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
