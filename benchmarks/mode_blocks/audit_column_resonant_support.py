"""Collect external second-order partners for an entire saved source column.

Only W2 D1 and D1 W2 can request support. Enumerate their directed mechanical
edges from either bare endpoint to every external D1 neighbour of the opposite
support. Screen with a triangle bound on the actual quartic and two-cubic
terms, then apply the original native numerator and denominator test. No
moment, resonance threshold, or occupation is approximated.
"""
import argparse
import inspect
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import socket
from time import monotonic

import numpy as np
from numba import njit, types
from numba.typed import Dict
from threadpoolctl import threadpool_limits

from prepare_cascade_case import load_field
from requalify_cascade import atomic, result_from_reference, sha
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import (
    NativeResonantProperty, _bare, _field_value, _find, _hash, _internal, _weight,
)
from matrix_trinity.reduced_resonant_transitions import _gf2_reduce


@njit(nogil=True)
def shift_bounds(data, maximum, out):
    """Bound |H4 + H3 W1 - W1 H3_internal| for each second-order shift.

    Every cubic intermediate is at most three quanta above the largest
    initial occupation, componentwise. Ladder weights increase with that
    occupation. Omission of first-order masks only increases this bound.
    Hash collisions add bounds; exact occupations are used at acceptance.
    """
    end = data.offsets[2]
    amplitude = np.zeros(end)
    inverse = np.empty(data.offsets[1])
    for g in range(end):
        for t in range(data.terms[g], data.terms[g+1]):
            amplitude[g] += abs(data.hamiltonian_coefficients[t]) * _weight(t, maximum, data)
        if g < len(inverse):
            gap = abs(np.dot(data.omega, data.shifts[g].astype(np.float64)))
            inverse[g] = np.inf if gap <= data.tolerance else 1. / gap
        elif amplitude[g] > 0:
            code = data.hashes[g]
            out[code] = out.get(code, 0.) + amplitude[g]
    for i in range(len(inverse)):
        if not amplitude[i]:
            continue
        for j in range(i, len(inverse)):
            if not amplitude[j]:
                continue
            value = amplitude[i] * amplitude[j] * (inverse[i] + inverse[j])
            code = np.uint64(data.hashes[i] + data.hashes[j])
            out[code] = out.get(code, 0.) + (value if i == j else 2 * value)


@njit(nogil=True)
def screen_edges(roots, other, data, memo, bounds):
    selected = []
    tested = 0
    root_codes = np.empty(len(roots), np.uint64)
    for i in range(len(roots)):
        root_codes[i] = _hash(roots[i], data.weights)
    codes = np.empty(len(other), np.uint64)
    energies = np.empty(len(other))
    for j in range(len(other)):
        codes[j] = _hash(other[j], data.weights)
        energies[j] = np.dot(data.omega, other[j].astype(np.float64))
    for i, n in enumerate(roots):
        energy = np.dot(data.omega, n.astype(np.float64))
        for j, m in enumerate(other):
            code = np.uint64(codes[j]-root_codes[i])
            bound = bounds.get(code, 0.)
            if bound == 0:
                continue
            # Protect the upper bound and the subtraction of harmonic energies
            # against floating point roundoff. The final test below uses the
            # same dot product and comparison as the native guard.
            lower_gap = abs(energies[j]-energy)-1e-7
            if (lower_gap > data.tolerance and bound * 1.000001 + 1e-12
                    < data.support_wave_limit * lower_gap):
                continue
            delta = m-n
            if np.abs(delta).sum() > 6 or delta.sum() % 2 or _internal(n, delta, data):
                continue
            tested += 1
            counter = np.zeros(1, np.int64)
            value = (_field_value(1,n,delta,data,counter,1000000000,memo)
                + _field_value(8,n,delta,data,counter,1000000000,memo)
                - _field_value(9,n,delta,data,counter,1000000000,memo))
            gap = -np.dot(data.omega, delta.astype(np.float64))
            if abs(value) > 1e-12 and (abs(gap) <= data.tolerance
                                       or abs(value) > data.support_wave_limit * abs(gap)):
                selected.append((i, j, value, gap))
    return selected, tested


@njit(nogil=True)
def linear_contexts(roots, data):
    start, stop = data.offsets[2:4]
    shifts = data.shifts[start:stop].astype(np.int64)
    reverse = np.array([_find(2, -s, data) for s in shifts])
    result = np.empty((len(roots)*len(shifts), roots.shape[1]), np.int64)
    count = 0
    for n in roots:
        for k, s in enumerate(shifts):
            virtual = n+s
            if np.any(virtual < 0):
                continue
            if np.any(_bare(start+k,n,data)) or np.any(_bare(reverse[k],virtual,data)):
                result[count] = virtual
                count += 1
    return result[:count]


def column_support(ref, source):
    """Match reference_columns' existing cutoff without building its full CSC."""
    states = ref['states']
    e = ref['energies_cm']
    if not 0 <= source < len(e):
        raise ValueError('Source index outside reference')
    covered = np.zeros(len(e), bool)
    targets = []
    roots = [source]
    for k in range(int(ref['block_count'])):
        ids = ref[f'indices_{k}']
        if len(np.unique(ids)) != len(ids) or np.any(covered[ids]):
            raise ValueError('Disjoint reference blocks required')
        covered[ids] = True
        lower = np.flatnonzero(e[ids] < e[source])
        where = np.flatnonzero(ids == source)
        if len(lower) or len(where):
            c = ref[f'c_{k}']
            if c.shape != (len(ids), len(ids)):
                raise ValueError('Expected a square reference eigenvector block')
        if len(lower):
            used = np.zeros(len(ids), bool)
            for j in range(0, len(lower), 128):
                used |= np.any(abs(c[:, lower[j:j+128]]) >= 1e-12, axis=1)
            targets.extend(ids[used])
        if len(where):
            roots = ids[abs(c[:, where[0]]) >= 1e-12]
    targets.extend(np.flatnonzero(~covered & (e < e[source])))
    return states[np.asarray(roots)], states[np.asarray(targets, dtype=np.int64)]


def collect(provider, left, right, workers, output, *, chunk=64):
    data = provider.data
    if not np.isfinite(data.support_wave_limit):
        raise ValueError('A finite native support guard is required')
    known = set(map(tuple, data.mask_states))
    if not all(tuple(n) in known for side in (left, right) for n in side):
        raise ValueError('Column endpoints must belong to the saved reference')
    if not len(left) or not len(right):
        return [], 0, 0

    def outside(roots):
        return np.array(sorted({tuple(n) for n in linear_contexts(roots,data)}
                               - known), np.int64).reshape(-1, len(data.omega))

    def by_symmetry(rows):
        groups = {}
        packed = np.packbits(rows & 1, axis=1, bitorder='little')
        for i, row in enumerate(packed):
            key = (_gf2_reduce(int.from_bytes(row.tobytes(),'little'), provider.h_symmetry_basis),
                   int(rows[i].sum()) % 2)
            groups.setdefault(key, []).append(i)
        return {k: rows[v] for k, v in groups.items()}

    external = [outside(right), outside(left)]
    tasks = []
    for side, roots in enumerate((left, right)):
        groups = by_symmetry(external[side])
        for index, (k, a) in enumerate(sorted(by_symmetry(roots).items())):
            b = groups.get(k)
            if b is not None:
                for j in range(0, len(a), chunk):
                    tasks.append((side, index, j, a[j:j+chunk], b))
    maximum = np.maximum(left.max(0), right.max(0)) + 3
    bounds = Dict.empty(key_type=types.uint64, value_type=types.float64)
    print(json.dumps(dict(phase='bounding-second-order-shifts',
        cubic_groups=int(data.offsets[1]), virtual_contexts=list(map(len, external)),
        visits=sum(len(a)*len(b) for _,_,_,a,b in tasks))), flush=True)
    screen_edges(left[:0], right[:0], data, provider._field_cache(), bounds)
    shift_bounds(data, maximum, bounds)
    print(json.dumps(dict(phase='screening-column',shift_bounds=len(bounds),packets=len(tasks))),flush=True)

    def check(task):
        side,index,j,a,b=task
        path=output/f'packet_{side}_{index}_{j:08d}.json' if output is not None else None
        if path is not None and path.exists():
            return json.loads(path.read_text())
        selected,tested=screen_edges(a,b,data,provider._field_cache(),bounds)
        rows = [dict(occupations=[a[i].tolist(),b[k].tolist()],
                     numerator_cm=[float(v.real),float(v.imag)],gap_cm=float(gap))
                for i,k,v,gap in selected]
        result=dict(visits=len(a)*len(b),tested=tested,records=rows)
        if path is not None:
            atomic(path,result)
        return result

    unique={}; visited=tested=0; last=monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(check,tasks):
            visited+=result['visits'];tested+=result['tested']
            for row in result['records']:
                key=tuple(sorted(tuple(n) for n in row['occupations']))
                unique[key]=row
            if monotonic()-last >= 30:
                print(json.dumps(dict(phase='screening-column',visits=visited,
                                      tested=tested,requests=len(unique))),flush=True)
                last=monotonic()
    return [unique[key] for key in sorted(unique)], visited, tested


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('case','model','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--source',type=int,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--previous-requests',type=Path)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if a.workers < 1:
        raise ValueError('Positive worker count required')
    a.output.mkdir(parents=True,exist_ok=True)
    owner=(a.output/'owner.lock').open('a')
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    start=monotonic()
    model=a.model/'reference.npz'
    paths=[model,a.case/'field.npz',a.case/'dipole.npz',Path(__file__),
           Path(inspect.getfile(NativeResonantProperty))]
    if a.previous_requests is not None:
        paths.append(a.previous_requests)
    config=dict(files={str(path.resolve()):sha(path) for path in paths},source=a.source,
                native_limit=.3)
    inputs=a.output/'inputs.json'
    if inputs.exists():
        if json.loads(inputs.read_text())!=config:
            raise ValueError('Column-audit inputs changed')
    else:
        atomic(inputs,config)
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:
        d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    with np.load(model) as ref:
        identity=str(ref['identity'])
        left,right=column_support(ref,a.source)
        provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
            modalized=_modalize_sonic_field(field),support_wave_limit=.3,maximum_work=1000000000,
            moment_cache_bytes=0,field_cache_bytes=64*1024**2,structural_cache_bytes=64*1024**2)
    records,visits,tested=collect(provider,left,right,a.workers,a.output)
    if provider._cold_correction is not None:
        # The pole-first remainder may consult isolated cold fundamental
        # moments. Cover them separately even when the full dipole path did
        # not need the corresponding bare cold endpoints.
        cold=a.output/'cold';cold.mkdir(exist_ok=True)
        extra,v,t=collect(provider,np.zeros((1,len(d1[0])),np.int64),
                          np.eye(len(d1[0]),dtype=np.int64),a.workers,cold)
        records+=extra;visits+=v;tested+=t
    unique={tuple(sorted(tuple(n) for n in r['occupations'])):r for r in records}
    if a.previous_requests is not None:
        prior=json.loads(a.previous_requests.read_text())
        expected={tuple(sorted(tuple(n) for n in pair)) for pair in prior['pairs']}
        if not expected.issubset(unique):
            raise ValueError('Complete scan did not recover all previously guarded partners')
    pairs=[list(key) for key in sorted(unique)]
    for path,digest in config['files'].items():
        if sha(Path(path))!=digest:
            raise ValueError('Audit inputs changed')
    atomic(a.output/'required_support.json',dict(pairs=pairs,occupations=[n for pair in pairs for n in pair],
        records=[unique[key] for key in sorted(unique)]))
    report=dict(complete=True,reference_identity=identity,source=a.source,source_occupations=len(left),
                target_occupations=len(right),candidate_visits=visits,numerators_tested=tested,
                requests=len(pairs),elapsed_s=monotonic()-start)
    atomic(a.output/'audit.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
