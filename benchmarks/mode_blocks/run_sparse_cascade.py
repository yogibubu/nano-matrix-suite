"""Acquire a fixed cascade with sparse coherent orders and exact symmetry zeros.

Unknown allowed pairs remain unknown. No harmonic tail or empirical rate model
is substituted. Complete downward columns and partial property work are resumed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from prepare_cascade_case import load_field
from verify_cascade_probabilities import reference_columns
from extend_cached_cascade import native_pair_batches
from cascade_pair_inventory import CanonicalPairInventory, SparsePairCoverage, coverage_complete, restore_pair_coverage
from cascade_degree_coverage import pt2_d3_selection
from cascade_moment_index import SparseMomentIndex, PreparedCascadeProjection
from cascade_frontier_only import FrontierOnlyPropagation
from cascade_acquisition_budget import select_source, budgeted_pairs
from replay_verified_cascade import propagate
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def atomic_json(path,value):
    pending=path.with_suffix('.pending.json')
    pending.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');pending.replace(path)


# Exact dense predecessor qualified against the sparse representation. An
# explicit migration never relaxes checks on fields or moment implementations.
DENSE_COVERAGE_PREDECESSOR = {
    'cascade_pair_inventory.py': '5088f3482d35cb61f2fb6ba87247a90573505521e2e9e269ef48cea6dda5fc82',
    'run_sparse_cascade.py': '995cc64fd9789e319f66fd0ce5e5f529e7a619a72d037630dd6e6a2cfee1ee05',
}


def validate_cache_provenance(saved, current, migrate_coverage=False):
    def canonical(records):
        result = {}
        for name, digest in records.items():
            path = str(Path(name).resolve())
            if path in result and result[path] != digest:
                raise ValueError('Conflicting sparse cache path aliases')
            result[path] = digest
        return result
    # Oracle exposes the same filesystem under /home and /local/scratch/home.
    # File identity and every digest stay mandatory; only spelling is normalized.
    saved, current = canonical(saved), canonical(current)
    if saved == current:
        return False
    changed = [p for p in saved if saved[p] != current.get(p)]
    if (not migrate_coverage or saved.keys() != current.keys() or not changed
            or any(saved[p] != DENSE_COVERAGE_PREDECESSOR.get(Path(p).name) for p in changed)):
        raise ValueError('Changed sparse cache field or implementation')
    return True


def symmetry_sectors(case,states,reference):
    """Prove tensor and Hamiltonian selection rules before declaring zeros."""
    with np.load(case.parent/'reference.npz') as z:actions=z['symmetry_actions']
    char=np.sign(np.diagonal(actions,axis1=1,axis2=2)).astype(int)
    if np.max(abs(actions-np.asarray([np.diag(c) for c in char])))>1e-8:
        raise ValueError('Resolved one-dimensional characters required')
    with np.load(case/'dipole.npz') as z:
        props=[z[k] for k in ('D1','D2','D3_repeated_model')]
    dc=np.array([char[:,np.argmax(abs(d))] for d in props[0]])
    maximum=0.
    with np.load(case/'field.npz') as z:
        tensors=[z[k] for k in ('cubic_cm','semidiagonal_quartic_cm','metric_first_cm','metric_second_cm')]
    for op,c in enumerate(char):
        masks={1:c}
        for rank in (2,3,4):masks[rank]=np.multiply.outer(masks[rank-1],c)
        for tensor in tensors:
            maximum=max(maximum,float(np.max(abs(tensor[masks[tensor.ndim]!=1]),initial=0)))
        for rank,tensor in enumerate(props,1):
            for component in range(3):
                maximum=max(maximum,float(np.max(abs(tensor[component][masks[rank]!=dc[component,op]]),initial=0)))
    if maximum>1e-9:raise ValueError('Symmetry zero qualification fails for supplied tensors')
    state_char=np.prod(np.where(states[:,:,None]%2,char.T[None,:,:],1),axis=1)
    unique,sectors=np.unique(state_char,axis=0,return_inverse=True)
    allowed=np.array([[any(np.array_equal(a*b,d) for d in dc) for b in unique] for a in unique])
    for k in range(int(reference['block_count'])):
        ix=reference[f'indices_{k}'];h=reference[f'h_{k}']
        if np.max(abs(h[sectors[ix,None]!=sectors[ix][None,:]]),initial=0)>1e-9:
            raise ValueError('Full Hamiltonian mixes distinct symmetry sectors')
    return sectors,allowed,dict(operations=len(actions),sectors=len(unique),
        maximum_forbidden_tensor_coefficient=maximum,full_resonance_masks_checked=True)


def projected_rates(source,columns,energies,cache,finite,moment_index=None,projection=None):
    lower=np.flatnonzero(energies<energies[source])
    if projection is not None and moment_index is not None:
        if projection.columns is not columns or projection.energies is not energies:
            raise ValueError('Prepared projection belongs to a different reference')
        targets=projection.targets(source)
    else:
        sub=columns[:,lower];targets=np.unique(sub.indices)
    col=columns[:,source];ids=col.indices
    if not coverage_complete(finite,targets,ids):raise ValueError('Incomplete downward bare inventory')
    if moment_index is not None:
        contracted=moment_index.contract(ids,col.data)
        if projection is not None:
            amplitudes=projection.amplitudes(lower,contracted)
        else:
            contracted=contracted[targets]
    else:
        contracted=np.zeros((len(targets),6),complex)
        for j,c in zip(ids,col.data):
            for row,i in enumerate(targets):
                value=cache.get((min(int(i),int(j)),max(int(i),int(j))))
                if value is not None:
                    moment=value.sum(axis=0)
                    contracted[row]+=c*(moment.conjugate() if i<=j else moment)
    if projection is None or moment_index is None:
        amplitudes=sub[targets,:].conj().T@contracted
    gaps=energies[source]-energies[lower]
    rates=EINSTEIN_PER_CM3_AU2*gaps[None,:]**3*np.sum(abs(amplitudes.reshape(-1,2,3))**2,axis=2).T
    return lower,rates



SESSION_FIELDS = ('reference', 'states', 'e', 'identity', 'columns', 'initial', 'edges', 'sectors', 'allowed', 'symmetry', 'finite', 'inventory', 'journal', 'cache', 'known_pairs', 'acquired', 'provider', 'frontier_engine', 'moment_index', 'projection')

def checkpoint_fingerprint(output):
    """Bind live acquisition state to every completed source and bare part."""
    digest=hashlib.sha256()
    paths=sorted(output.glob('source_*.npz'))+sorted((output/'bare_parts').glob('part_*.npz'))
    for path in paths:
        if '.pending' in path.name:continue
        digest.update(str(path.relative_to(output)).encode())
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024**2),b''):
                digest.update(block)
    return digest.hexdigest()


@contextmanager
def acquisition_pool(session, workers):
    """Retain worker-local contraction caches across qualified live stages."""
    if session is None:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            yield pool
        return
    stored=session.get('worker_pool')
    if stored is not None and stored[0]!=workers:
        stored[1].shutdown(wait=True)
        session.pop('worker_pool')
        stored=None
    if stored is None:
        stored=(workers,ThreadPoolExecutor(max_workers=workers))
        session['worker_pool']=stored
    try:
        yield stored[1]
    except BaseException:
        stored[1].shutdown(wait=True,cancel_futures=True)
        session.pop('worker_pool',None)
        raise


def main(session=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--native-batch-size',type=int,default=16)
    parser.add_argument('--collect-support-requests',action='store_true',
                        help='Preserve valid pair batches and collect a queued group of required resonant parents')
    parser.add_argument('--scan-support-budget',action='store_true',
                        help='Collect requests across the supplied pair budget, respecting the time limit')
    parser.add_argument('--coefficient-norm-tolerance',type=float,default=0.)
    parser.add_argument('--maximum-seconds',type=float,default=1800.)
    parser.add_argument('--maximum-new-pairs',type=int,default=150000)
    parser.add_argument('--target',type=float,default=.01)
    parser.add_argument('--maximum-new-sources',type=int)
    parser.add_argument('--prefer-complete-sources',action='store_true',
                        help='Bounded completion pass; alternate with ordinary passes to retain large-column progress')
    parser.add_argument('--migrate-dense-coverage',action='store_true',
                        help='Resume the exactly qualified dense predecessor; preserve its provenance')
    args=parser.parse_args()
    if session and session['output']!=str(args.output.resolve()):
        raise ValueError('Changed in-memory acquisition checkpoint or provenance')
    if args.native_batch_size<1:parser.error('Positive native batch size required')
    if args.scan_support_budget and not args.collect_support_requests:
        parser.error('Support-budget scanning requires --collect-support-requests')
    args.output.mkdir(parents=True,exist_ok=True)
    from coefficient_support_configuration import configure_support
    support_settings=configure_support(args.output,args.coefficient_norm_tolerance)
    implementation=Path(benzonitrile.ROOT/'packages/matrix-trinity/src/matrix_trinity')
    fixed=[Path(__file__).with_name(name) for name in ('cascade_pair_inventory.py','cascade_degree_coverage.py','cascade_frontier_only.py','cascade_acquisition_budget.py','cascade_moment_index.py','extend_cached_cascade.py','verify_cascade_probabilities.py')]
    fixed += [support_settings,args.model/'reference.npz',args.model/'preparation.npz',args.case/'field.npz',args.case/'dipole.npz',Path(__file__),
        *(implementation/name for name in ('native_resonant_property.py','reduced_resonant_transitions.py',
                                          'reduced_transition_polynomials.py','gvpt2_spectroscopy.py'))]
    provenance={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in fixed}
    saved_provenance=args.output/'cache_provenance.json'
    if saved_provenance.exists():
        previous=json.loads(saved_provenance.read_text())
        if validate_cache_provenance(previous,provenance,args.migrate_dense_coverage):
            atomic_json(args.output/'dense_coverage_predecessor_provenance.json',previous)
            atomic_json(saved_provenance,provenance)
    else:atomic_json(saved_provenance,provenance)
    start=perf_counter();restore_start=start
    reused_memory_session=bool(session)
    if reused_memory_session:
        if (session['output'] != str(args.output.resolve()) or session['provenance'] != provenance
                or session['checkpoint'] != checkpoint_fingerprint(args.output)):
            raise ValueError('Changed in-memory acquisition checkpoint or provenance')
        (reference, states, e, identity, columns, initial, edges, sectors, allowed, symmetry, finite, inventory, journal, cache, known_pairs, acquired, provider, frontier_engine, moment_index, projection) = (session['state'][name] for name in SESSION_FIELDS)
    else:
        reference=np.load(args.model/'reference.npz');states=reference['states'];e=reference['energies_cm']
        identity=str(reference['identity']);columns=reference_columns(reference,args.coefficient_norm_tolerance)
        with np.load(args.model/'preparation.npz') as z:initial=z['initial_population'];edges=z['frequency_edges_cm']
        sectors,allowed,symmetry=symmetry_sectors(args.case,states,reference)
        degree_selection=pt2_d3_selection(states)
        finite=SparsePairCoverage(sectors,allowed,degree_selection)
        inventory=CanonicalPairInventory(columns,e,sectors,allowed,degree_selection)
        projection=PreparedCascadeProjection(columns,e,inventory.activation)
        journal=args.output/'bare_parts';journal.mkdir(exist_ok=True);cache={};known_pairs=0
        moment_index=SparseMomentIndex(len(e))
        def restored_batches():
            for path in sorted(journal.glob('part_*.npz')):
                if '.pending' in path.name:continue
                with np.load(path) as z:
                    if str(z['identity'])!=identity:raise ValueError('Changed property model')
                    pairs,orders=z['pairs'],z['orders']
                    degree_selection.validate_moments(pairs,orders)
                    for offset in np.flatnonzero(np.any(orders,axis=(1,2))):
                        i,j=map(int,pairs[offset])
                        cache[i,j]=orders[offset].copy()
                    moment_index.add(pairs,orders)
                    yield pairs
        known_pairs=restore_pair_coverage(inventory,finite,restored_batches())
        acquired={}
        for path in sorted(args.output.glob('source_*.npz')):
            if '.pending' in path.name:continue
            with np.load(path) as z:
                if str(z['identity'])!=identity:raise ValueError('Changed source model')
                source=int(z['source']);lower=z['lower'];rates=z['rates']
                np.testing.assert_array_equal(lower,np.flatnonzero(e<e[source]))
                if rates.shape!=(2,len(lower)) or not np.all(np.isfinite(rates)) or np.any(rates<0):
                    raise ValueError('Invalid rate column')
                acquired[source]=(lower,rates)
        provider=None
        frontier_engine=FrontierOnlyPropagation(e,initial,acquired)
    restoration_seconds=perf_counter()-restore_start
    acquisition_start=perf_counter()
    old_pairs=known_pairs;old_sources=len(acquired);history=[]
    scheduling_seconds=0.;inventory_update_seconds=0.;projection_seconds=0.;propagation_seconds=0.
    part=max((int(p.stem.split('_')[1]) for p in journal.glob('part_*.npz') if '.pending' not in p.name),default=-1)+1
    status='budget';validation=[]
    with acquisition_pool(session,args.workers) as pool:
        while True:
            phase_start=perf_counter()
            frontier_matrix,_=frontier_engine.propagate();q=frontier_matrix.sum(axis=1)
            propagation_seconds+=perf_counter()-phase_start
            row=dict(sources=len(acquired),unresolved_probability=q.tolist(),bare_pairs=known_pairs,nonzero_order_pairs=len(cache),seconds=perf_counter()-start,
                scheduling_seconds=scheduling_seconds,inventory_update_seconds=inventory_update_seconds,
                projection_seconds=projection_seconds,propagation_seconds=propagation_seconds)
            history.append(row)
            atomic_json(args.output/'progress.json',dict(phase='acquiring',identity=identity,history=history))
            print('coverage',json.dumps(row),flush=True)
            if max(q)<args.target:status='target-reached';break
            if args.maximum_new_sources is not None and len(acquired)-old_sources>=args.maximum_new_sources:
                status='source-budget';break
            if perf_counter()-acquisition_start>=args.maximum_seconds:status='time-budget';break
            phase_start=perf_counter()
            frontier=frontier_matrix[int(np.argmax(q))]
            remaining_pairs=args.maximum_new_pairs-(known_pairs-old_pairs)
            selected=select_source(frontier,acquired,inventory.counts,remaining_pairs,
                                   prefer_complete=args.prefer_complete_sources)
            scheduling_seconds+=perf_counter()-phase_start
            if selected is None:status='pair-budget';break
            source,count=selected;targets,ids=inventory.supports(source)
            limit=min(count,max(0,remaining_pairs))
            needed=[tuple(map(int,pair)) for pair in finite.missing_prefix(targets,ids,limit)]
            if len(needed)!=limit:raise ValueError('Canonical pair prefix count mismatch')
            work=budgeted_pairs(needed,remaining_pairs)
            if needed and provider is None:
                field=load_field(args.case);modal=_modalize_sonic_field(field)
                with np.load(args.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
                prop=SonicPropertyDerivatives(np.concatenate((d1,d1)),np.concatenate((d2,np.zeros_like(d2))),
                    np.concatenate((d3,np.zeros_like(d3))))
                result=SimpleNamespace(states=tuple(map(tuple,states)),frequencies_cm=reference['frequencies_cm'],
                    direct_resonance_states=tuple((tuple(states[i]),tuple(states[j]))
                        for i,j in reference['explicit_resonance_pairs']) if 'explicit_resonance_pairs' in reference.files else (),
                    blocks=tuple(dict(indices=reference[f'indices_{k}'],hamiltonian_cm=reference[f'h_{k}'])
                                 for k in range(int(reference['block_count']))))
                print('Building native provider with complete resonance masks',flush=True)
                provider=NativeResonantProperty.from_gvpt2(result,field,prop,modalized=modal,maximum_work=1000000000)
                # Warm the shared cold correction before parallel source contractions.
                cold=[p for p in needed if states[p[0]].sum()==0 and states[p[1]].sum()==1]
                checks=np.asarray(cold[:1] or needed[:1])
                try:provider.moments(states[checks[:,0]],states[checks[:,1]])
                except ValueError as error:
                    if not args.collect_support_requests or not error.args or error.args[0]!='resonant support required':raise
            print('acquiring source',source,'new pairs',count,flush=True)
            for pairs,orders in native_pair_batches(provider,states,work,pool if len(work)>=64 else None,args.workers,
                                                    completion_order=True,batch_size=args.native_batch_size,
                                                    stop=lambda:perf_counter()-acquisition_start>=args.maximum_seconds,
                                                    **({'collect_support_requests':True} if args.collect_support_requests else {}),
                                                    **({'scan_support_budget':True} if args.scan_support_budget else {})):
                if np.max(abs(orders.imag),initial=0.)>1e-12:raise ValueError('Unexpected complex real-field orders')
                for offset in np.flatnonzero(np.any(orders,axis=(1,2))):
                    i,j=map(int,pairs[offset])
                    cache[i,j]=orders[offset].copy()
                moment_index.add(pairs,orders)
                phase_start=perf_counter()
                known_pairs+=inventory.mark_known(pairs,finite)
                inventory_update_seconds+=perf_counter()-phase_start
                pending=journal/f'part_{part:08d}.pending.npz';target=journal/f'part_{part:08d}.npz'
                np.savez_compressed(pending,identity=identity,pairs=pairs,orders=orders);pending.replace(target);part+=1
                atomic_json(args.output/'property_progress.json',dict(source=source,bare_pairs=known_pairs,nonzero_order_pairs=len(cache),seconds=perf_counter()-start))
            if not coverage_complete(finite,targets,ids):
                status=('time-budget-partial-source' if perf_counter()-acquisition_start>=args.maximum_seconds
                        else 'pair-budget-partial-source');break
            phase_start=perf_counter()
            lower,rates=projected_rates(source,columns,e,cache,finite,moment_index,projection)
            projection_seconds+=perf_counter()-phase_start
            # Independent coherent root contraction for selected roots, including hot endpoints.
            for pos in np.linspace(0,len(lower)-1,min(3,len(lower)),dtype=int):
                ell=int(lower[pos]);amplitude=np.zeros(6,complex)
                for i,a in zip(columns[:,ell].indices,columns[:,ell].data):
                    for j,b in zip(columns[:,source].indices,columns[:,source].data):
                        order=cache.get((min(int(i),int(j)),max(int(i),int(j))))
                        if order is not None:
                            m=order.sum(axis=0);amplitude+=a.conjugate()*b*(m.conjugate() if i<=j else m)
                actual=EINSTEIN_PER_CM3_AU2*(e[source]-e[ell])**3*np.sum(abs(amplitude.reshape(2,3))**2,axis=1)
                np.testing.assert_allclose(actual,rates[:,pos],atol=1e-14,rtol=1e-10)
            acquired[source]=(lower,rates)
            frontier_engine.add(source,lower,rates)
            pending=args.output/f'source_{source:06d}.pending.npz';target=args.output/f'source_{source:06d}.npz'
            np.savez_compressed(pending,identity=identity,source=source,lower=lower,rates=rates);pending.replace(target)
            validation.append(source)
    # Full spectra, waiting-time sums and conservation checks at the checkpoint.
    cascade=propagate(e,initial,acquired,edges)
    np.testing.assert_array_equal(cascade['frontier'],frontier_matrix)
    np.savez_compressed(args.output/'cascade.npz',identity=identity,energies_cm=e,initial_population=initial,
        frequency_edges_cm=edges,**{k:cascade[k] for k in ('frontier','terminal','visits','photon_yields','emitted_energy_histogram_cm')})
    report=dict(status=status,identity=identity,states=len(e),starting_sources=old_sources,final_sources=len(acquired),
        total_downward_entries=sum(len(v[0]) for v in acquired.values()),history=history,
        summary=cascade['summary'],new_pairs=known_pairs-old_pairs,total_bare_pairs=known_pairs,
        nonzero_order_pairs=len(cache),
        acquisition_policy=('complete-first-bounded-pass' if args.prefer_complete_sources else 'frontier-per-new-pair'),
        pair_queue='bounded-continuous-completion-order',
        source_projection_samples_verified=validation,symmetry=symmetry,target_residual=args.target,
        seconds=perf_counter()-start,workers=args.workers,native_batch_size=args.native_batch_size,new_electronic_jobs=0,
        scheduling_seconds=scheduling_seconds,inventory_update_seconds=inventory_update_seconds,
        projection_seconds=projection_seconds,propagation_seconds=propagation_seconds,
        property_storage='Sparse canonical complex orders; exact symmetry and PT2/D3 degree zeros implicit; unknown allowed pairs unknown',
        boolean_coverage_bytes=0,coverage_storage=finite.storage(),
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (args.model/'reference.npz',args.model/'preparation.npz',args.case/'field.npz',args.case/'dipole.npz',Path(__file__))})
    report.update(coefficient_norm_tolerance=args.coefficient_norm_tolerance,
        acquisition_seconds=perf_counter()-acquisition_start,restoration_seconds=restoration_seconds, reused_memory_session=reused_memory_session)
    if session is not None:
        session.update(output=str(args.output.resolve()), provenance=provenance,
            checkpoint=checkpoint_fingerprint(args.output), state=dict(
            reference=reference,
            states=states,
            e=e,
            identity=identity,
            columns=columns,
            initial=initial,
            edges=edges,
            sectors=sectors,
            allowed=allowed,
            symmetry=symmetry,
            finite=finite,
            inventory=inventory,
            journal=journal,
            cache=cache,
            known_pairs=known_pairs,
            acquired=acquired,
            provider=provider,
            frontier_engine=frontier_engine,
            moment_index=moment_index,
            projection=projection,
        ))
    atomic_json(args.output/'report.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
