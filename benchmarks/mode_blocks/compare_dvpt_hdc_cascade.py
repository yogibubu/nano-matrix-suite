"""Compare finite resolved-prefix cascade yields using identical bare moments.

Only complete downward columns are propagated. Missing allowed moments remain
unknown and produce absorbing first-hit frontiers, never numerical zeros.
This is a finite-journal sensitivity test, not support or experimental validation.
"""
import argparse
import json
import socket
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import eye
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic, sha, result_from_reference
from verify_cascade_probabilities import reference_columns
from native_hdc_state_energy import native_hdc_state_energies
from cascade_pair_inventory import SparsePairCoverage
from cascade_degree_coverage import pt2_d3_selection
from cascade_moment_index import SparseMomentIndex, PreparedCascadeProjection
from run_sparse_cascade import projected_rates
from replay_verified_cascade import propagate, profile
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import _gf2_reduce


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('case', 'model', 'moment-model', 'archive', 'cold-control', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--compute-host', required=True)
    args = parser.parse_args()
    if socket.gethostname() != args.compute_host or args.compute_host != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def status(phase, **values):
        record = dict(phase=phase, elapsed_s=time.time()-started, **values)
        atomic(args.output/'status.json', record)
        print(json.dumps(record), flush=True)

    fixed = {str(p.resolve()): sha(p) for p in (
        args.case/'field.npz', args.case/'dipole.npz', args.model/'reference.npz',
        args.model/'preparation.npz', args.moment_model/'reference.npz',
        args.cold_control, Path(__file__), Path(__file__).with_name('native_hdc_state_energy.py'))}
    atomic(args.output/'inputs.json', fixed)
    ref = np.load(args.model/'reference.npz')
    moment_ref = np.load(args.moment_model/'reference.npz')
    states = ref['states']; n = len(states)
    np.testing.assert_array_equal(states, moment_ref['states'][:n])
    for key in ('frequencies_cm', 'virtual_fermi_shifts', 'virtual_fermi_zero_cm'):
        np.testing.assert_array_equal(ref[key], moment_ref[key])
    vacuum = int(np.flatnonzero(states.sum(1) == 0)[0])
    field = load_field(args.case)
    with np.load(args.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            field = replace(field, quartic_coverage=str(z['quartic_coverage']))
    modal = _modalize_sonic_field(field)
    with np.load(args.case/'dipole.npz') as z:
        d1, d2, d3 = (z[k] for k in ('D1', 'D2', 'D3_repeated_model'))
    prop = SonicPropertyDerivatives(np.r_[d1,d1], np.r_[d2,np.zeros_like(d2)], np.r_[d3,np.zeros_like(d3)])
    provider = NativeResonantProperty.from_gvpt2(result_from_reference(moment_ref), field,
        prop, modalized=modal, moment_cache_bytes=0, support_wave_limit=.3)
    parity = [_gf2_reduce(int.from_bytes(row.tobytes(), 'little'), provider.h_symmetry_basis)
              for row in np.packbits(states & 1, axis=1, bitorder='little')]
    labels = list(zip(parity, np.minimum(states.sum(1), 2).tolist()))
    unique = sorted(set(labels)); label_id = {v:i for i,v in enumerate(unique)}
    sectors = np.array([label_id[v] for v in labels], np.int32)
    allowed = np.array([[(x[0]^y[0] in provider.allowed_property_cosets) or {x[1],y[1]} == {0,1}
                         for y in unique] for x in unique])
    finite = SparsePairCoverage(sectors, allowed, pt2_d3_selection(states))
    index = SparseMomentIndex(n)
    journal = []
    status('loading-preserved-moments', states=n)
    for path in sorted((args.archive/'bare_parts').glob('part_*.npz')):
        if not path.stem[5:].isdigit():
            continue
        with np.load(path) as z:
            if str(z['identity']) != str(moment_ref['identity']):
                raise ValueError('Moment identity mismatch')
            keep = np.all(z['pairs'] < n, axis=1)
            pairs, orders = z['pairs'][keep], z['orders'][keep]
        finite.add(pairs); index.add(pairs, orders)
        journal.append(dict(file=str(path), sha256=sha(path), retained_pairs=len(pairs)))
    with np.load(args.cold_control) as z:
        ids, orders = z['cold_basis_indices'], z['deperturbed_moment_orders']
        keep = ~finite.known(ids, vacuum)
        pairs = np.sort(np.column_stack((np.full(keep.sum(), vacuum), ids[keep])), axis=1)
        finite.add(pairs); index.add(pairs, orders[keep])
    index.compact()
    atomic(args.output/'moment_inputs.json', journal)
    status('evaluating-HDCPT2-energies', states=n)
    energies, hdc_report = native_hdc_state_energies(field, states, modalized=modal)
    energies -= energies[vacuum]
    if np.any(energies < -1e-8):
        raise ValueError('HDCPT2 excited energy below the vacuum')
    np.savez_compressed(args.output/'HDCPT2_energies.npz', energies_cm=energies, states=states)
    columns = reference_columns(ref)
    identity = eye(n, format='csc', dtype=float)
    carrier = np.flatnonzero((ref['frequencies_cm'] >= 2800) & (ref['frequencies_cm'] <= 3400))
    lookup = {tuple(s):i for i,s in enumerate(states)}
    rows = [lookup[tuple(np.eye(states.shape[1], dtype=int)[i])] for i in carrier]
    weights = np.sum(d1[:,carrier]**2, axis=0)
    with np.load(args.model/'preparation.npz') as z:
        edges = z['frequency_edges_cm'].copy(); saved_initial = z['initial_population'].copy()
    # Cover every possible emitted gap so histogram energy conservation is exact.
    if edges[0] > 0:
        edges = np.r_[0.,edges]
    largest = max(float(ref['energies_cm'].max()), float(ref['deperturbed_cm'].max()), float(energies.max()))
    if edges[-1] <= largest:
        edges = np.r_[edges, largest+1.]
    specifications = [('mixed_GVPT2', columns, ref['energies_cm']),
                      ('DVPT2', identity, ref['deperturbed_cm']),
                      ('DVPT2_HDCPT2', identity, energies)]
    summaries = {}; results = {}; grid = np.linspace(2800.,3400.,2401)
    for name, c, e in specifications:
        e = np.asarray(e)-e[vacuum]
        initial = np.asarray(abs(c[rows,:]).power(2).T @ weights).ravel()
        initial /= initial.sum()
        if name == 'mixed_GVPT2':
            np.testing.assert_allclose(initial, saved_initial, atol=1e-13, rtol=1e-11)
        projection = PreparedCascadeProjection(c,e); acquired = {}
        directory = args.output/name; directory.mkdir(exist_ok=True)
        status('projecting-complete-source-columns', model=name)
        for source in range(n):
            if e[source] <= 1e-9:
                continue
            if finite.complete(projection.targets(source), c[:,source].indices):
                lower, rates = projected_rates(source,c,e,{},finite,index,projection)
                acquired[source] = lower,rates
                np.savez_compressed(directory/f'source_{source:06d}.npz', source=source,lower=lower,rates=rates)
            if source % 100 == 0:
                status('projecting-complete-source-columns', model=name, checked=source, complete=len(acquired))
        result = propagate(e,initial,acquired,edges)
        result['CH_profile'] = profile(result['line_gaps_cm'], result['line_flow'], grid)
        np.savez_compressed(directory/'cascade.npz', energies_cm=e, initial_population=initial,
            frequency_edges_cm=edges, grid_cm=grid,
            **{k:v for k,v in result.items() if k != 'summary'})
        summaries[name] = dict(complete_sources=len(acquired), summary=result['summary'],
            initial_mean_energy_cm=float(initial@e))
        atomic(directory/'summary.json', summaries[name]); results[name] = result
        status('resolved-prefix-cascade-saved', model=name, **summaries[name])
    baseline = results['mixed_GVPT2']; comparisons = {}
    for name in ('DVPT2','DVPT2_HDCPT2'):
        value = results[name]
        norm = np.trapezoid(baseline['CH_profile'],grid,axis=1)
        comparisons[name] = dict(CH_photons=np.trapezoid(value['CH_profile'],grid,axis=1).tolist(),
            CH_profile_relative_L1=(np.trapezoid(abs(value['CH_profile']-baseline['CH_profile']),grid,axis=1)/norm).tolist(),
            photon_yield_absolute_L1=np.abs(value['photon_yields']-baseline['photon_yields']).sum(1).tolist())
    for path,digest in fixed.items():
        if sha(Path(path)) != digest:
            raise ValueError('Input changed during comparison')
    atomic(args.output/'comparison.json', dict(summaries=summaries, comparisons=comparisons,
        HDCPT2=hdc_report, elapsed_s=time.time()-started, states=n,
        scope='Resolved-prefix finite-journal sensitivity; all unknown columns are explicit frontiers. '
              'No full-support convergence or experimental validation. Identical bare property orders in every model.',
        reference_CH_photons=np.trapezoid(baseline['CH_profile'],grid,axis=1).tolist()))
    status('yield-comparison-complete', summaries=summaries)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
