"""Replay every complete sparse cascade column and its population balances."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from run_sparse_cascade import symmetry_sectors,projected_rates,atomic_json
from verify_cascade_probabilities import reference_columns
from replay_verified_cascade import propagate,profile
from cascade_pair_inventory import SparsePairCoverage, restore_pair_coverage
from cascade_degree_coverage import pt2_d3_selection
from cascade_moment_index import SparseMomentIndex, PreparedCascadeProjection
from cascade_journal_projection import JournalMomentProjection


# Private, independently reconstructed verification state. Acquisition never
# supplies these arrays. Reuse requires byte-identical inputs and old files.
_VERIFICATION_SESSIONS = {}


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def _append_only(paths, previous):
    current = {str(p.resolve()): _digest(p) for p in paths}
    if not previous.keys() <= current.keys():
        raise ValueError('Previously verified files were removed')
    if any(current[p] != digest for p, digest in previous.items()):
        raise ValueError('Previously verified file changed')
    return current



def _restore_order_batch(cache, pairs, orders, previously_known):
    """Validate repeated orders in bounded arrays rather than per pair."""
    nonzero = np.any(orders, axis=(1, 2))
    repeated, previous, new_nonzero = [], [], []
    for offset, ((i, j), order, keep) in enumerate(zip(pairs, orders, nonzero)):
        pair = int(i), int(j)
        if pair in cache:
            repeated.append(offset)
            previous.append(cache[pair])
        elif previously_known[offset]:
            if keep:
                np.testing.assert_array_equal(order, 0.)
        elif keep:
            cache[pair] = order.copy()
            new_nonzero.append(offset)
    if repeated:
        # The exact same comparison, including complex phases and NaN handling,
        # now runs once per archive instead of once per repeated pair.
        np.testing.assert_array_equal(np.asarray(previous), orders[repeated])
    return new_nonzero


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--coefficient-norm-tolerance',type=float,default=0.)
    p.add_argument('--full-replay',action='store_true',help='Rebuild the independent verification state')
    a=p.parse_args();start=perf_counter()
    key=str(a.output.resolve())
    inputs=[a.model/'reference.npz',a.model/'preparation.npz',a.case/'field.npz',a.case/'dipole.npz',
        a.output/'cache_provenance.json',Path(__file__),
        *[Path(__file__).with_name(name) for name in ('run_sparse_cascade.py','cascade_pair_inventory.py',
            'cascade_degree_coverage.py','cascade_moment_index.py','cascade_journal_projection.py',
            'verify_cascade_probabilities.py','replay_verified_cascade.py')]]
    from coefficient_support_configuration import configure_support
    support_settings=configure_support(a.output,a.coefficient_norm_tolerance,create=False)
    if support_settings is not None:inputs.append(support_settings)
    context={str(path.resolve()):_digest(path) for path in inputs}
    session=None if a.full_replay else _VERIFICATION_SESSIONS.get(key)
    if session is not None and session['context']!=context:
        raise ValueError('Changed verification field, reference or implementation')
    if session is not None and not session['complete']:
        raise ValueError('Interrupted verification requires an explicit full replay')
    prefix_start=perf_counter()
    part_paths=sorted(path for path in (a.output/'bare_parts').glob('part_*.npz') if '.pending' not in path.name)
    source_paths=sorted(path for path in a.output.glob('source_*.npz') if '.pending' not in path.name)
    old_parts={} if session is None else session['parts']
    old_sources={} if session is None else session['sources']
    parts=_append_only(part_paths,old_parts)
    source_hashes=_append_only(source_paths,old_sources)
    prefix_seconds=perf_counter()-prefix_start
    fresh_parts=[path for path in part_paths if str(path.resolve()) not in old_parts]
    new_sources={int(path.stem.split('_')[1]) for path in source_paths if str(path.resolve()) not in old_sources}
    z=np.load(a.model/'reference.npz');identity=str(z['identity'])
    if session is None:
        states=z['states'];e=z['energies_cm'];columns=reference_columns(z,a.coefficient_norm_tolerance)
        projection=PreparedCascadeProjection(columns,e)
        sectors,allowed,qualification=symmetry_sectors(a.case,states,z)
        degree_selection=pt2_d3_selection(states)
        finite=SparsePairCoverage(sectors,allowed,degree_selection);cache={};known_pairs=0
        moment_index=SparseMomentIndex(len(e));journal_projection=JournalMomentProjection(len(e))
        acquired={}
        session=dict(context=context,complete=False)
        _VERIFICATION_SESSIONS[key]=session
    else:
        session['complete']=False
        states,e,columns,projection,sectors,allowed,qualification,degree_selection,finite,cache,known_pairs,moment_index,journal_projection,acquired=(session[name] for name in (
            'states','e','columns','projection','sectors','allowed','qualification','degree_selection','finite','cache','known_pairs','moment_index','journal_projection','acquired'))
    restoration_start=perf_counter()
    index_seconds=0.;buffer_pairs=[];buffer_orders=[];buffer_count=0
    def flush_index():
        nonlocal index_seconds,buffer_count
        if not buffer_count:return
        when=perf_counter();pp=np.concatenate(buffer_pairs);oo=np.concatenate(buffer_orders)
        moment_index.add(pp,oo);journal_projection.add(pp,oo)
        buffer_pairs.clear();buffer_orders.clear();buffer_count=0
        index_seconds+=perf_counter()-when
    def restored_batches():
        nonlocal buffer_count
        for path in fresh_parts:
            with np.load(path) as part:
                if str(part['identity'])!=identity:raise ValueError('Property model identity mismatch')
                pairs,orders=part['pairs'],part['orders']
                degree_selection.validate_moments(pairs,orders)
                forbidden=~allowed[sectors[pairs[:,0]],sectors[pairs[:,1]]]
                np.testing.assert_array_equal(orders[forbidden],0.)
                if len(np.unique(pairs,axis=0))!=len(pairs):raise ValueError('Duplicate pair in journal batch')
                previously_known=np.zeros(len(pairs),bool)
                sort=np.argsort(pairs[:,0],kind='stable')
                boundaries=np.r_[0,np.flatnonzero(np.diff(pairs[sort,0]))+1,len(pairs)]
                for lo,hi in zip(boundaries[:-1],boundaries[1:]):
                    take=sort[lo:hi]
                    if len(take):previously_known[take]=finite.known(pairs[take,1],int(pairs[take[0],0]))
                new_nonzero=_restore_order_batch(cache,pairs,orders,previously_known)
                if new_nonzero:
                    take=np.asarray(new_nonzero,int)
                    buffer_pairs.append(pairs[take]);buffer_orders.append(orders[take]);buffer_count+=len(take)
                    if buffer_count>=65536:flush_index()
                yield pairs
    known_pairs+=restore_pair_coverage(None,finite,restored_batches())
    flush_index()
    restoration_seconds=perf_counter()-restoration_start
    when=perf_counter();moment_index.compact();index_seconds+=perf_counter()-when
    moment_index_seconds=index_seconds
    projection_start=perf_counter()
    paths=source_paths
    sources=[int(path.stem.split('_')[1]) for path in paths]
    # Independently scan canonical journal endpoints on three distributed
    # sources and the largest resonant support, with a SciPy final projection.
    controls=set(sources[k] for k in np.linspace(0,len(sources)-1,min(3,len(sources)),dtype=int))
    if sources:controls.add(max(sources,key=lambda j:columns.indptr[j+1]-columns.indptr[j]))
    max_l1=session.get('max_l1',np.zeros(2)).copy();downward=0;replayed=0;reused=0
    for path in paths:
        if '.pending' in path.name:continue
        source=int(path.stem.split('_')[1])
        if source in acquired and source not in controls and source not in new_sources:
            downward+=len(acquired[source][0]);reused+=1;continue
        with np.load(path) as part:
            if str(part['identity'])!=identity:raise ValueError('Source model identity mismatch')
            if int(part['source'])!=source:raise ValueError('Source filename mismatch')
            lower=part['lower'];rates=part['rates']
        replayed+=1
        low,actual=projected_rates(source,columns,e,cache,finite,moment_index,projection)
        if source in controls:
            direct_low,direct=projected_rates(source,columns,e,cache,finite,journal_projection)
            np.testing.assert_array_equal(direct_low,low)
            np.testing.assert_allclose(actual,direct,atol=1e-14,rtol=1e-10)
        np.testing.assert_array_equal(low,lower);np.testing.assert_allclose(actual,rates,atol=1e-14,rtol=1e-10)
        discrepancy=np.sum(abs(actual-rates),axis=1)/np.maximum(np.sum(rates,axis=1),1e-300)
        max_l1=np.maximum(max_l1,discrepancy);acquired[source]=(lower,rates);downward+=len(lower)
    projection_seconds=perf_counter()-projection_start
    propagation_start=perf_counter()
    with np.load(a.model/'preparation.npz') as part:initial=part['initial_population'];edges=part['frequency_edges_cm']
    cascade=propagate(e,initial,acquired,edges)
    with np.load(a.output/'cascade.npz') as saved:
        for name in ('frontier','terminal','visits','photon_yields','emitted_energy_histogram_cm'):
            np.testing.assert_allclose(cascade[name],saved[name],atol=1e-12,rtol=1e-12)
    propagation_seconds=perf_counter()-propagation_start
    profile_start=perf_counter()
    q=cascade['frontier'].sum(axis=1);grid=np.linspace(2800.,3400.,2401)
    ch=profile(cascade['line_gaps_cm'],cascade['line_flow'],grid)
    np.savez_compressed(a.output/'spectrum.npz',grid_cm=grid,CH_profile=ch)
    bounds=[]
    for m in range(2):
        frontier=cascade['frontier'][m]
        unresolved_CH=float(frontier@np.floor(e/2800.))
        bounds.append(dict(additional_unbroadened_CH_photons_upper_bound=unresolved_CH,
            resolved_broadened_CH_integral=float(np.trapezoid(ch[m],grid))))
    profile_seconds=perf_counter()-profile_start
    report=dict(verified=True,verified_sources=len(acquired),verified_downward_entries=downward,
        identity=identity,unresolved_probability=q.tolist(),target_reached=bool(max(q)<.01),
        rectangular_projection_controls=sorted(controls),
        independent_control_contraction='canonical journal scan; SciPy rectangular final projection',
        maximum_rate_replay_relative_L1=max_l1.tolist(),summary=cascade['summary'],CH_bounds=bounds,
        initially_populated_states=int(np.sum(initial>0)),visited_states=(cascade['visits']>0).sum(axis=1).tolist(),
        positive_frontier_states=(cascade['frontier']>0).sum(axis=1).tolist(),
        positive_terminal_states=(cascade['terminal']>0).sum(axis=1).tolist(),
        symmetry_qualification=qualification,canonical_bare_pairs=known_pairs,
        nonzero_order_pairs=len(cache),new_electronic_jobs=0,
        restoration_seconds=restoration_seconds,moment_index_seconds=moment_index_seconds,
        projection_seconds=projection_seconds,propagation_seconds=propagation_seconds,profile_seconds=profile_seconds,
        incremental_replay=bool(old_parts),replayed_sources=replayed,reused_verified_sources=reused,
        new_journal_parts=len(fresh_parts),prefix_integrity_seconds=prefix_seconds,
        seconds=perf_counter()-start)
    session.update({name:locals_value for name,locals_value in (
        ('states',states),('e',e),('columns',columns),('projection',projection),('sectors',sectors),('allowed',allowed),
        ('qualification',qualification),('degree_selection',degree_selection),('finite',finite),('cache',cache),
        ('known_pairs',known_pairs),('moment_index',moment_index),('journal_projection',journal_projection),('acquired',acquired))})
    session.update(parts=parts,sources=source_hashes,context=context,complete=True,max_l1=max_l1.copy())
    atomic_json(a.output/'verification.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
