"""Reduce the saved cascade frontier using complete cached complex properties.

Acquire complete downward source columns using cached and selected native
complex moments. Unknown entries remain unknown. Resume old rates unchanged.
"""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from collections import deque
import hashlib
import json
from types import SimpleNamespace
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
from verify_cascade_probabilities import load_acquired, load_bare_properties, reference_columns
from replay_verified_cascade import propagate
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def native_provider(inputs,reference):
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, _modalize_sonic_field
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    with np.load(inputs/'inputs/field.npz') as z:
        w,c,q=(z[k] for k in ('frequencies_cm','cubic_cm','semidiagonal_quartic_cm'))
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,
        np.diag(w/(HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE)),np.zeros_like(c),np.zeros_like(q),0.,quartic_coverage='semidiagonal')
    with np.load(inputs/'inputs/dipole.npz') as z:
        d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    derivatives=SonicPropertyDerivatives(np.concatenate((d1,d1)),
        np.concatenate((d2,np.zeros_like(d2))),np.concatenate((d3,np.zeros_like(d3))))
    # Reuse the complete archived-reference reader. Finite block membership
    # alone does not specify the virtual-state Fermi partition.
    from requalify_cascade import result_from_reference
    if 'virtual_fermi_shifts' not in reference or 'virtual_fermi_zero_cm' not in reference:
        raise ValueError('saved virtual Fermi partition required; qualify the archived reference first')
    packet=dict(reference)
    packet.setdefault('frequencies_cm',w)
    result=result_from_reference(packet)
    return NativeResonantProperty.from_gvpt2(result,field,derivatives,
        modalized=_modalize_sonic_field(field),maximum_work=1000000000)



def missing_pair_count(finite, targets, ids):
    """Count canonical Hermitian pairs without constructing a Python pair set."""
    count=int(np.count_nonzero(~finite[np.ix_(targets,ids)]))
    common=np.intersect1d(targets,ids,assume_unique=True)
    # Off-diagonal pairs with both endpoints in the intersection appear twice.
    return count-int(np.count_nonzero(np.triu(~finite[np.ix_(common,common)],k=1)))


def cost_ranked_frontier(frontier, acquired, columns, energies, finite,
                         remaining_pairs, native, inventories):
    """Order affordable sources by first-hit weight per additional bare pair.

    This changes acquisition order only. Complete source coverage remains the
    acceptance criterion. Static bare supports are reused between updates.
    """
    ranked=[];diagnostics=[]
    for source in np.argsort(frontier)[::-1]:
        source=int(source)
        if frontier[source]<=0:break
        if source in acquired:continue
        if source not in inventories:
            lower=np.flatnonzero(energies<energies[source])
            inventories[source]=(np.unique(columns[:,lower].indices),columns[:,source].indices)
        targets,ids=inventories[source]
        count=missing_pair_count(finite,targets,ids)
        score=float(frontier[source])/(1+count)
        if len(diagnostics)<20:
            diagnostics.append(dict(source=source,frontier_probability=float(frontier[source]),
                                    missing_bare_pairs=count,priority_score=score))
        if count>remaining_pairs or (count and not native):continue
        ranked.append((score,float(frontier[source]),-source,source))
    ranked.sort(reverse=True)
    return [row[-1] for row in ranked],diagnostics


def priority_frontier(frontier, residual, policy):
    """Use the most unresolved model when scheduling to a common threshold."""
    if policy=='limiting-model-per-new-pair':
        model=int(np.argmax(residual))
        return frontier[model],model
    return np.max(frontier,axis=0),None


class ResonantSupportBatch(ValueError):
    """Distinct support requests collected while valid pairs were checkpointed."""
    def __init__(self,records):
        unique={tuple(sorted(map(tuple,r['occupations']))):r for r in records}
        self.support_requests=[unique[key] for key in sorted(unique)]
        first=self.support_requests[0];n,target=map(np.asarray,first['occupations'])
        real,imag=first['numerator_cm']
        super().__init__('resonant support required',n,target-n,real,imag,first['gap_cm'])


def native_pair_batches(provider, states, needed, pool=None, workers=1, *, completion_order=False, stop=None, batch_size=16,collect_support_requests=False,scan_support_budget=False):
    """Evaluate bounded groups in parallel, optionally in completion order.

    The native provider owns thread-local contraction workspaces. Only the
    calling thread writes canonical amplitudes and persistent checkpoints.
    Queue at most eight chunks per worker to balance heterogeneous pair costs.
    ``batch_size`` controls task granularity independently of saved journal groups.
    Completion order continuously refills the queue, avoiding a barrier behind
    the slowest chunk. Each pair keeps its original full numerical contraction.
    The default retains input order for callers requiring ordered results.
    A stop predicate halts submission and drains all already submitted work,
    allowing the caller to persist every completed result before its checkpoint.
    With ``scan_support_budget``, collect support requests across the remaining
    supplied pair budget, rather than stopping submission at the first request.
    The stop predicate still applies and failed moments remain unknown.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('positive native pair batch size required')
    if scan_support_budget and not collect_support_requests:
        raise ValueError('Support-budget scanning requires request collection')
    # Keep journal/checkpoint groups unchanged when task granularity changes.
    width=16*(8*workers if pool is not None else 1)
    def evaluate(pairs):
        try:return pairs,provider.moments(states[pairs[:,0]],states[pairs[:,1]]),[]
        except ValueError as error:
            if not collect_support_requests or not error.args or error.args[0]!='resonant support required':raise
        accepted=[];orders=[];requests=[]
        for pair in pairs:
            try:
                value=provider.moments(states[pair[:1]],states[pair[1:]])[0]
                accepted.append(pair);orders.append(value)
            except ValueError as error:
                if not error.args or error.args[0]!='resonant support required':raise
                _,n,shift,real,imag,gap=error.args
                requests.append(dict(occupations=[n.tolist(),(n+shift).tolist()],
                                     numerator_cm=[real,imag],gap_cm=gap))
        return np.asarray(accepted,np.int64).reshape(-1,2),np.asarray(orders),requests
    requests=[]
    if pool is None:
        for first in range(0,len(needed),batch_size):
            if stop is not None and stop():break
            pairs=np.asarray(needed[first:first+batch_size],int)
            pairs,values,missing=evaluate(pairs);requests.extend(missing)
            if len(pairs):yield pairs,values
            if requests and not scan_support_budget:break
        if requests:raise ResonantSupportBatch(requests)
        return
    next_start=0
    pending={}
    ordered=deque()
    def submit():
        nonlocal next_start
        pairs=np.asarray(needed[next_start:next_start+batch_size],int)
        next_start+=len(pairs)
        future=pool.submit(evaluate,pairs)
        pending[future]=pairs
        ordered.append(future)
    pair_parts=[];order_parts=[];size=0
    try:
        while (next_start<len(needed) and len(pending)<8*workers
               and (stop is None or not stop())):
            submit()
        while pending:
            ready=(wait(pending,return_when=FIRST_COMPLETED).done if completion_order
                   else (ordered.popleft(),))
            for future in ready:
                pending.pop(future)
                pairs,values,missing=future.result();requests.extend(missing)
                if completion_order:
                    ordered.remove(future)
                if len(pairs):
                    pair_parts.append(pairs);order_parts.append(values);size+=len(pairs)
                if (not requests or scan_support_budget) and next_start<len(needed) and (stop is None or not stop()):
                    submit()
            if size and (size>=width or not pending):
                yield np.concatenate(pair_parts),np.concatenate(order_parts)
                pair_parts=[];order_parts=[];size=0
        if requests:raise ResonantSupportBatch(requests)
    finally:
        for future in pending:
            future.cancel()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','reference-export','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--maximum-new-sources',type=int,default=64)
    p.add_argument('--target-residual',type=float,default=.001)
    p.add_argument('--native',action='store_true')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--native-batch-size',type=int,default=16)
    p.add_argument('--maximum-new-bare-pairs',type=int,default=5000)
    p.add_argument('--maximum-seconds',type=float,default=300.)
    p.add_argument('--priority',choices=('frontier','frontier-per-new-pair','limiting-model-per-new-pair'),default='frontier')
    a=p.parse_args()
    if a.workers<1:p.error('At least one native worker required')
    if a.native_batch_size<1:p.error('Positive native batch size required')
    a.output.mkdir(parents=True,exist_ok=True);start=perf_counter()
    pool=ThreadPoolExecutor(max_workers=a.workers) if a.workers>1 else None
    reference=np.load(a.inputs/'reference.npz');e=reference['energies_cm'];identity=str(reference['identity'])
    states=reference['states']
    acquired,_=load_acquired(a.inputs,reference);starting=set(acquired)
    for path in a.output.glob('source_*/resolved_source.npz'):
        with np.load(path) as z:
            if str(z['coordinate_id'])!=identity:raise ValueError('resumed source identity mismatch')
            acquired[int(z['source'])]=(z['lower'].copy(),z['rates'].copy())
    with np.load(a.reference_export) as z:initial=z['initial_population'].copy();edges=z['frequency_edges_cm'].copy()
    columns=reference_columns(reference);support=abs(columns).astype(bool).astype(int)
    bare,_,property_info=load_bare_properties(a.inputs,reference)
    finite=np.isfinite(bare[0]);values=np.nan_to_num(bare,nan=0.,copy=True)
    del bare
    extra={};additional=a.output/'bare_additions.npz'
    if additional.exists():
        with np.load(additional) as z:
            if str(z['identity'])!=identity:raise ValueError('added bare moment identity mismatch')
            extra={tuple(map(int,pair)):orders for pair,orders in zip(z['pairs'],z['orders_au'])}
        for (i,j),orders in extra.items():
            moment=orders.sum(axis=0)
            if max(abs(moment.imag))>1e-13:raise ValueError('real-field moment convention mismatch')
            values[:,i,j]=values[:,j,i]=moment.real;finite[i,j]=finite[j,i]=True
    initial_extra=len(extra);run_starting_sources=len(acquired);provider=None;validation=None
    old_report=a.output/'report.json'
    history=json.loads(old_report.read_text())['history'] if old_report.exists() else []
    missing=[];status='source-budget';inventories={};priority_seconds=0.

    for step in range(a.maximum_new_sources+1):
        cascade=propagate(e,initial,acquired,edges)
        residual=cascade['frontier'].sum(axis=1)
        history.append(dict(sources=len(acquired),unresolved_probability=residual.tolist(),seconds=perf_counter()-start))
        print('coverage',json.dumps(history[-1]),flush=True)
        (a.output/'progress.json').write_text(json.dumps(dict(status='acquiring-from-cache',history=history),indent=2)+'\n')
        if max(residual)<=a.target_residual:status='target-reached';break
        if step==a.maximum_new_sources:break
        if perf_counter()-start>=a.maximum_seconds:status='time-budget';break
        frontier,priority_model=priority_frontier(cascade['frontier'],residual,a.priority)
        missing=[];selected=None;needed=[]
        candidates=np.argsort(frontier)[::-1]
        if a.priority in ('frontier-per-new-pair','limiting-model-per-new-pair'):
            ranking_start=perf_counter()
            candidates,missing=cost_ranked_frontier(frontier,acquired,columns,e,finite,
                a.maximum_new_bare_pairs-(len(extra)-initial_extra),a.native,inventories)
            priority_seconds+=perf_counter()-ranking_start
        for source in candidates:
            if frontier[source]<=0:break
            if int(source) in acquired:continue
            ids=columns[:,source].indices;available=np.all(finite[:,ids],axis=1)
            known=np.asarray(support.T@(~available).astype(int)).ravel()==0
            lower=np.flatnonzero(e<e[source]);bad=lower[~known[lower]]
            if len(bad):
                missing.append(dict(source=int(source),frontier_probability=float(frontier[source]),
                                    missing_transition_rows=len(bad),bare_source_columns=ids.tolist()))
                if not a.native:continue
                targets=np.unique(columns[:,lower].indices)
                row,col=np.nonzero(~finite[np.ix_(targets,ids)])
                pairs=sorted({tuple(sorted((int(targets[i]),int(ids[j])))) for i,j in zip(row,col)})
                if len(extra)-initial_extra+len(pairs)>a.maximum_new_bare_pairs:continue
                needed=pairs
            selected=int(source);break
        if selected is None:status='cache-frontier-exhausted';break
        history[-1].update(selected_next_source=selected,selected_new_bare_pairs=len(needed),
            priority_score=float(frontier[selected])/(1+len(needed)),priority_model=priority_model)
        if needed:
            if provider is None:
                provider=native_provider(a.inputs,reference)
                with np.load(a.inputs/'bare_properties.npz') as archive:
                    candidates=np.flatnonzero(np.max(abs(archive['amplitudes_au']),axis=1)>1e-7)
                    sample=candidates[np.linspace(0,len(candidates)-1,12,dtype=int)]
                    checks=archive['pairs'][sample];expected=archive['amplitudes_au'][sample]
                fresh=provider.moments(states[checks[:,0]],states[checks[:,1]]).sum(axis=1)
                np.testing.assert_allclose(fresh,expected,atol=2e-12,rtol=2e-10)
                validation=dict(pairs=len(checks),maximum_amplitude_error_au=float(max(abs(fresh-expected).ravel())))
                print('native-validation',json.dumps(validation),flush=True)
            print('acquire-missing-bare',selected,len(needed),flush=True)
            for pairs,orders in native_pair_batches(provider,states,needed,pool,a.workers,batch_size=a.native_batch_size):
                for (i,j),order in zip(pairs,orders):
                    moment=order.sum(axis=0)
                    if max(abs(moment.imag))>1e-13:raise ValueError('real-field moment convention mismatch')
                    extra[(int(i),int(j))]=order
                    values[:,i,j]=values[:,j,i]=moment.real;finite[i,j]=finite[j,i]=True
                np.savez_compressed(additional,identity=identity,pairs=np.array(list(extra),int),orders_au=np.array(list(extra.values())))
        column=columns[:,selected];amplitudes=np.stack([columns.conj().T@(v[:,column.indices]@column.data) for v in values],axis=1)
        lower=np.flatnonzero(e<e[selected]);gaps=e[selected]-e[lower]
        rates=EINSTEIN_PER_CM3_AU2*gaps[None,:]**3*np.sum(abs(amplitudes[lower].reshape(-1,2,3))**2,axis=2).T
        acquired[selected]=(lower,rates)
        target=a.output/f'source_{selected:06d}';target.mkdir(exist_ok=True)
        np.savez_compressed(target/'resolved_source.npz',source=selected,lower=lower,rates=rates,coordinate_id=identity)
        (target/'report.json').write_text(json.dumps(dict(status='passed',source=selected,complete_downward_column=True,
            acquisition='Coherent projection of complete cached complex bare properties',new_electronic_jobs=0,new_native_property_contractions=len(needed)),indent=2)+'\n')
    report=dict(status=status,states=len(e),starting_sources=len(starting),final_sources=len(acquired),
        added_sources=sorted(set(acquired)-starting),history=history,summary=cascade['summary'],
        next_frontier_candidates=missing[:20],property_cache=property_info,seconds=perf_counter()-start,
        run_starting_sources=run_starting_sources,old_source_columns_unchanged=True,new_electronic_jobs=0,
        priority=a.priority,priority_seconds=priority_seconds,target_residual=a.target_residual,workers=a.workers,native_batch_size=a.native_batch_size,
        maximum_buffered_native_pairs=16*(8*a.workers if pool is not None else 1),
        maximum_new_bare_pairs=a.maximum_new_bare_pairs,maximum_new_sources=a.maximum_new_sources,maximum_seconds=a.maximum_seconds,
        new_native_property_contractions=len(extra)-initial_extra,total_added_bare_pairs=len(extra),native_validation=validation,
        input_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (a.inputs/'reference.npz',a.inputs/'acquired_rates.npz',a.inputs/'bare_properties.npz',a.reference_export,Path(__file__))})
    np.savez_compressed(a.output/'cascade.npz',energies_cm=e,initial_population=initial,frequency_edges_cm=edges,
        photon_yields=cascade['photon_yields'],emitted_energy_histogram_cm=cascade['emitted_energy_histogram_cm'],
        frontier=cascade['frontier'],terminal=cascade['terminal'],visits=cascade['visits'])
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
    if pool is not None:pool.shutdown()


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
