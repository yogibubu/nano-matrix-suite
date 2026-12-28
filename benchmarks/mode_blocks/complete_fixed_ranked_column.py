"""Stream the absolute rates of one fixed source with ranked virtual projectors.

Each symmetry/degree-allowed unordered bare pair is visited once. Packets
store coherent actions, not a pairwise property table. The catalog, eigenbasis
and frequencies remain immutable. The result uses the finite external-wave
baseline and the qualified ranked change, not the unrestricted support guard.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import inspect
import json
import os
from pathlib import Path
import socket
from threading import local
from time import monotonic

import numpy as np
from numba import njit, prange, set_num_threads
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from diagnose_fixed_column_partners import linear_rectangle, rate, shift_action
from exact_property_selection import ExactPropertySelection
from prepare_cascade_case import load_field
from requalify_cascade import atomic, result_from_reference, save, sha
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty, _orders


@njit(nogil=True, inline='always')
def distance_if_allowed(i,j,states,q,labels,allowed):
    # The cold remainder can act only on a one-ladder-step pair.
    limit=7 if (q[i]-q[j])%2 else 4
    if abs(q[i]-q[j])>limit:
        return -1
    distance=0
    for k in range(states.shape[1]):
        distance+=abs(states[i,k]-states[j,k])
        if distance>limit:
            return -1
    if distance!=1 and len(labels) and not allowed[labels[i]^labels[j]]:
        return -1
    return distance


@njit(nogil=True)
def packet_partners(i, targets, states, q, labels, allowed, priority, is_target):
    out=np.empty(len(targets),np.int64)
    degrees=np.empty(len(targets),np.int8)
    n=0
    for j in targets:
        if is_target[i] and priority[j]>=0 and priority[j]<priority[i]:
            continue
        degree=distance_if_allowed(i,j,states,q,labels,allowed)
        if degree>=0:
            out[n],degrees[n]=j,degree
            n+=1
    return out[:n],degrees[:n]


@njit(parallel=True,nogil=True)
def inventory(sources,targets,states,q,labels,allowed,priority,is_target):
    counts=np.zeros(len(sources),np.int64)
    for k in prange(len(sources)):
        i=sources[k]
        for j in targets:
            if is_target[i] and priority[j]>=0 and priority[j]<k:
                continue
            counts[k]+=distance_if_allowed(i,j,states,q,labels,allowed)>=0
    return counts


def retained_vectors(ref,source,lower,amplitudes=None,*,absolute=False):
    """Read one eigenvector block at a time; keep the established 1e-12 cutoff."""
    size=len(ref['states'])
    if amplitudes is None:
        ket=np.zeros(size,complex)
        ket[source]=1.
        active=np.zeros(size,bool)
        active[lower]=True
    else:
        projected=amplitudes[lower].copy()
        row=np.full(size,-1,np.int64)
        row[lower]=np.arange(len(lower))
    down=np.zeros(size,bool)
    down[lower]=True
    for k in range(int(ref['block_count'])):
        ids=ref[f'indices_{k}']
        take=np.flatnonzero(down[ids]);j=np.flatnonzero(ids==source)
        if not len(take) and (amplitudes is not None or not len(j)):
            continue
        vectors=ref[f'c_{k}']
        if amplitudes is None:
            active[ids]=False
            if len(j):
                ket[ids]=np.where(abs(vectors[:,j[0]])>=1e-12,vectors[:,j[0]],0)
        for first in range(0,len(take),128):
            js=take[first:first+128]
            c=vectors[:,js]
            c[abs(c)<1e-12]=0.
            if amplitudes is None:
                active[ids]|=np.any(c!=0,axis=1)
            else:
                weights=abs(c) if absolute else c.conj()
                projected[row[ids[js]]]=weights.T@amplitudes[ids]
    return (ket,np.flatnonzero(active)) if amplitudes is None else projected


def fast_orders(provider,initial,final,degrees):
    """Keep the public cold correction on all pairs where it can contribute."""
    values=np.empty((len(initial),3,provider.components),complex)
    cold=degrees==1
    if np.any(cold):
        values[cold]=provider.moments(initial[cold],final[cold])
    if np.any(~cold):
        values[~cold],_=_orders(initial[~cold],final[~cold],provider.data,
                               provider.maximum_work,provider._field_cache())
    return values


def contract_packets(spans,sources,targets,states,screen,ket,provider,executor,
                     evaluate_orders=fast_orders,*,track_bounds=False):
    q,labels,allowed,priority,is_target=screen
    # One ket per worker keeps reusable scalar entries and occupation joins hot.
    def evaluate(i):
        js,degree=packet_partners(i,targets,states,q,labels,allowed,priority,is_target)
        values=np.empty((len(js),2,provider.components),complex)
        bounds=np.empty(len(js)) if track_bounds else None
        for k in range(0,len(js),128):
            a=js[k:k+128]
            try:
                result=evaluate_orders(provider,np.repeat(states[i:i+1],len(a),axis=0),
                                       states[a],degree[k:k+len(a)])
            except ValueError as exc:
                raise ValueError(f'Unresolved moment for bare source {i}, targets {a[0]}..{a[-1]}') from exc
            if track_bounds:
                result,bounds[k:k+len(a)]=result
            values[k:k+len(a),0]=result[:,0]
            values[k:k+len(a),1]=result.sum(1)
        if not np.all(np.isfinite(values)):
            raise ValueError('Nonfinite baseline moment')
        return i,js,values,bounds
    # Submit the next packets before waiting for the slowest rows of the
    # first. Each packet is still reduced and saved in its original order.
    futures=[[executor.submit(evaluate,i) for i in sources[start:stop]] for start,stop in spans]
    for rows in futures:
        bare=np.zeros((len(states),2,provider.components),complex)
        error=np.zeros(len(states)) if track_bounds else None
        seen=0
        screened_count=0
        for task in rows:
            i,js,v,b=task.result()
            bare[js]+=ket[i]*v
            if track_bounds:
                error[js]+=abs(ket[i])*b
                screened_count+=int(np.count_nonzero(b))
            if is_target[i]:
                mirror=(priority[js]>=0)&(js!=i)
                bare[i]+=np.einsum('i,irc->rc',ket[js[mirror]],v[mirror].conj())
                if track_bounds:
                    error[i]+=abs(ket[js[mirror]])@b[mirror]
            seen+=len(js)
        yield (bare,seen,error,screened_count) if track_bounds else (bare,seen)


def contract_packet(start,stop,sources,targets,states,screen,ket,provider,executor,
                    evaluate_orders=fast_orders):
    return next(contract_packets(((start,stop),),sources,targets,states,screen,ket,provider,
                                 executor,evaluate_orders))


def ranked_action(ket,states,first,terms,order,count):
    ext=terms['external']
    chosen=set(map(tuple,order['external_occupations'][:count]))
    if len(chosen)!=count:
        raise ValueError('Distinct ranked partners required')
    mapped={tuple(n):i for i,n in enumerate(ext)}
    selected=np.array([mapped[n] for n in sorted(chosen)])
    remap=np.full(len(ext),-1,np.int64)
    remap[selected]=np.arange(len(selected))
    q=remap[terms['cols']]
    use=q>=0
    coeff=-(terms['wave']+.5*terms['norm'])
    op=coo_matrix((coeff[use],(q[use],terms['rows'][use])),
                  shape=(count,len(states))).tocsr()
    d=linear_rectangle(states,ext[selected],first)
    return shift_action(op,d,ket),int(use.sum())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('case','model','diagnostic','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--source',type=int,
                   help='Propagate another source with the same frozen ranked operator')
    p.add_argument('--partners',type=int,default=2500)
    p.add_argument('--workers',type=int,default=96)
    p.add_argument('--packet-size',type=int,default=64)
    p.add_argument('--seconds',type=float,default=14400)
    p.add_argument('--overlap-packets',type=int,default=1,choices=range(1,5),
                   help='Bounded number of packets submitted to the same workers')
    p.add_argument('--reuse-parts',type=Path,
                   help='Original immutable checkpoint with matching physical inputs and packet grid')
    p.add_argument('--kernel-report',type=Path,
                   help='Oracle benchmark qualifying a second-order kernel for this reference')
    p.add_argument('--connected-screen-report',type=Path,
                   help='Independent Oracle validation of the high-degree cancellation screen')
    p.add_argument('--degree-three-table',type=Path)
    p.add_argument('--even-mask-table',type=Path)
    p.add_argument('--template-audit',type=Path)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if min(a.partners,a.workers,a.packet_size,a.seconds)<=0:
        raise ValueError('Positive resources and partner count required')
    t=monotonic()
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def status(phase,**kw):
        row=dict(phase=phase,elapsed_s=monotonic()-t,**kw)
        atomic(a.output/'status.json',row)
        print(json.dumps(row),flush=True)
    d=a.diagnostic
    model=a.model/'reference.npz'
    terms_path=d/'projector_terms.npz'
    order_path=d/'ranking_order.npz'
    diagnostic=d/'column_sensitivity.npz'
    qual_path=d/'qualified_688_2500.json'
    native_path=Path(inspect.getfile(NativeResonantProperty))
    fixed={str(q.resolve()):sha(q) for q in (model,a.case/'field.npz',a.case/'dipole.npz',
        terms_path,order_path,diagnostic,qual_path,d/'control_000.json',Path(__file__),native_path)}
    config=dict(files=fixed,partners=a.partners,packet_size=a.packet_size)
    trial=None if a.kernel_report is None else json.loads(a.kernel_report.read_text())
    baseline_digest=fixed[str(native_path.resolve())] if trial is None else trial['baseline_native_sha256']
    prior_parts=None
    if a.source is not None:
        config['source']=a.source
    if a.reuse_parts is not None:
        if a.reuse_parts.resolve()==a.output.resolve():
            raise ValueError('Use a separate output for a new contraction kernel')
        prior_path=a.reuse_parts/'inputs.json'
        prior=json.loads(prior_path.read_text())
        physical=set(fixed)-{str(Path(__file__).resolve()),str(native_path.resolve())}
        native_digests={baseline_digest,fixed[str(native_path.resolve())]}
        if (any(prior['files'].get(key)!=fixed[key] for key in physical)
                or not any(Path(key).name==native_path.name and value in native_digests
                           for key,value in prior['files'].items())
                or any(prior[key]!=config[key] for key in ('partners','packet_size'))
                or prior.get('source')!=config.get('source')):
            raise ValueError('Original checkpoint has different physical inputs or packet grid')
        config['reuse_inputs']=dict(path=str(prior_path.resolve()),sha256=sha(prior_path))
        prior_parts=a.reuse_parts/'parts'
    if trial is not None:
        import saturated_second_order
        from saturated_second_order import prepare, saturated_moments, workspace
        kernel_path=Path(saturated_second_order.__file__).resolve()
        fixed[str(kernel_path)]=sha(kernel_path)
        fixed[str(a.kernel_report.resolve())]=sha(a.kernel_report)
    screen_trial=None
    template_paths=(a.degree_three_table,a.even_mask_table,a.template_audit)
    use_templates=any(path is not None for path in template_paths)
    if a.connected_screen_report is not None:
        import connected_degree_seven
        import connected_high_degree_screen as connected
        paths=tuple(Path(module.__file__).resolve() for module in (connected,connected_degree_seven))
        for path in (*paths,a.connected_screen_report.resolve()):
            fixed[str(path)]=sha(path)
        screen_trial=json.loads(a.connected_screen_report.read_text())
        screen_limit=float(screen_trial.get('screen_limit_au',5e-13))
        if (trial is None or screen_trial['identity']!=trial['identity']
                or screen_trial['states']!=trial['states'] or screen_trial['partners']!=a.partners
                or screen_trial['native_sha256']!=fixed[str(native_path.resolve())]
                or screen_trial['screen_sha256']!={path.name:fixed[str(path)] for path in paths}
                or screen_trial['physics_sha256']!=trial['physics_sha256']
                or not 0<screen_limit<=1e-11
                or screen_trial['method']!='screened' or not screen_trial['speedup']>1.25):
            raise ValueError('Unqualified connected-operator screen')
    if use_templates:
        if screen_trial is None or not all(path is not None for path in template_paths):
            raise ValueError('The two moment tables and their independent audit are required')
        import degree_three_unmasked as degree_three
        import even_mask_wave_action as even_mask
        for path in (*template_paths,Path(degree_three.__file__),Path(even_mask.__file__)):
            fixed[str(path.resolve())]=sha(path)
        table_audit=json.loads(a.template_audit.read_text())
        if (table_audit['identity']!=screen_trial['identity']
                or table_audit['degree_three_sha256']!=fixed[str(a.degree_three_table.resolve())]
                or table_audit['even_mask_sha256']!=fixed[str(a.even_mask_table.resolve())]
                or sum(table_audit['mismatch_by_degree'])!=0
                or table_audit['qualified_by_degree'][3]<1000
                or table_audit['limit_au']!=screen_limit):
            raise ValueError('Unqualified degree-three and even-mask tables')
    cfg=a.output/'inputs.json'
    if cfg.exists():
        if json.loads(cfg.read_text())!=config:
            raise ValueError('Checkpoint inputs or packet grid changed')
    else:
        atomic(cfg,config)
    status('preparing-fixed-model')
    qreport=json.loads(qual_path.read_text())
    cold=json.loads((d/'control_000.json').read_text())
    ref=np.load(model); states=ref['states']; e=ref['energies_cm']; ident=str(ref['identity'])
    evaluate_orders=fast_orders
    with np.load(diagnostic) as col,np.load(order_path) as ranking:
        if (str(col['identity'])!=ident or str(ranking['model_sha256'])!=fixed[str(model.resolve())]
                or int(col['source'])!=int(ranking['source'])):
            raise ValueError('Ranked correction belongs to a different source/reference')
        control_source=int(col['source'])
        source=control_source if a.source is None else a.source
        if not 0<=source<len(e):
            raise ValueError('Source outside the immutable catalog')
        lower=np.flatnonzero(e<e[source])
        if not len(lower):
            raise ValueError('Source has no downward transitions')
        if source==control_source:
            np.testing.assert_array_equal(lower,col['lower'])
            harmonic=col['harmonic_moment_au']
    if qreport['source']!=control_source or qreport['ranked_partners']!=a.partners:
        raise ValueError('The frozen ranked correction has no matching qualification')
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    first=np.r_[d1,d1]
    prop=SonicPropertyDerivatives(first,np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),support_wave_limit=np.inf,maximum_work=10**9,
        moment_cache_bytes=0,field_cache_bytes=64*1024**2,structural_cache_bytes=64*1024**2)
    if trial is not None:
        if (trial['identity']!=ident or trial['states']!=len(states)
                or trial['partners']!=a.partners or trial['kernel_sha256']!=fixed[str(kernel_path)]
                or trial['native_sha256']!=fixed[str(native_path.resolve())]
                or trial['physics_sha256']!={path.name:fixed[str(path.resolve())]
                    for path in (model,a.case/'field.npz',a.case/'dipole.npz')}
                or trial['method'] not in ('fused','combined','saturated')
                or not trial['maximum_error_au']<=2e-12 or not trial['speedup']>1.05):
            raise ValueError('Second-order optimization is unqualified for this reference')
        if trial['method'] in ('fused','combined'):
            provider.data=provider.data._replace(fuse_wave_products=True)
    if trial is not None and trial['method'] in ('saturated','combined'):
        tables=prepare(provider.data)
        workspaces=local()

        def evaluate_orders(provider,initial,final,degrees):
            saturated=degrees==7
            if not saturated.any():
                return fast_orders(provider,initial,final,degrees)
            result=np.zeros((len(initial),3,provider.components),complex)
            if not saturated.all():
                result[~saturated]=fast_orders(provider,initial[~saturated],final[~saturated],degrees[~saturated])
            if not hasattr(workspaces,'plans'):
                workspaces.plans=workspace()
            result[saturated,2]=saturated_moments(initial[saturated],final[saturated],provider.data,
                                                  tables,workspaces.plans)
            return result
    if screen_trial is not None:
        bound_tables=connected.prepare(provider.data)
        unscreened=evaluate_orders
        if use_templates:
            with np.load(a.degree_three_table) as z:
                if (str(z['identity'])!=ident or str(z['model_sha256'])!=fixed[str(model.resolve())]
                        or str(z['field_sha256'])!=fixed[str((a.case/'field.npz').resolve())]
                        or str(z['dipole_sha256'])!=fixed[str((a.case/'dipole.npz').resolve())]):
                    raise ValueError('Degree-three table belongs to another model')
                template_lookup=degree_three.template_index(z['shifts'])
                template_values=z['coefficients']
                template_bounds=z['bounds']
            with np.load(a.even_mask_table) as z:
                if (str(z['identity'])!=ident or str(z['model_sha256'])!=fixed[str(model.resolve())]
                        or str(z['dipole_sha256'])!=fixed[str((a.case/'dipole.npz').resolve())]):
                    raise ValueError('Even-mask table belongs to another model')
                mask_keys,mask_values=z['keys'],z['moments']
            if (template_values.ndim!=2 or template_values.shape[1]!=provider.components
                    or template_bounds.shape!=(len(template_values),3)
                    or not np.all(np.isfinite(template_values))
                    or mask_keys.ndim!=1 or np.any(np.diff(mask_keys)<=0)
                    or mask_values.shape!=(len(mask_keys),provider.components)
                    or not np.all(np.isfinite(mask_values))):
                raise ValueError('Invalid stored moment tables')
            codes,order=even_mask.catalogue_codes(states,provider.data.weights)
            bound_tables=bound_tables._replace(danger=np.empty(0,np.uint64))

        def evaluate_orders(provider,initial,final,degrees):
            floor=connected.floor_bounds(initial,final,degrees,provider.data,bound_tables,screen_limit)
            result=np.zeros((len(initial),3,provider.components),complex)
            if use_templates:
                three=degrees==3
                if three.any():
                    result[three,2],floor[three]=degree_three.table_degree_three(
                        initial[three],final[three],template_lookup,template_values,template_bounds)
                affected=((degrees==3)|(degrees==5))&(floor<=screen_limit)
                if affected.any():
                    value=result[affected,2]
                    even_mask.add_mask_batch(value,initial[affected],final[affected],states,
                        provider.data.weights,codes,order,mask_keys,mask_values)
                    result[affected,2]=value
            skip=floor<=screen_limit
            if not skip.all():
                result[~skip]=unscreened(provider,initial[~skip],final[~skip],degrees[~skip])
            # Separate the analytic native-floor allowance from the measured
            # rounding agreement of the independent benchmark.
            return result,np.where(skip,floor+2e-13,0.)
    ket,targets=retained_vectors(ref,source,lower)
    sources=np.flatnonzero(ket)
    sources=sources[np.argsort(-abs(ket[sources]),kind='stable')]
    priority=np.full(len(e),-1,np.int64);priority[sources]=np.arange(len(sources))
    is_target=np.zeros(len(e),bool);is_target[targets]=True
    selection=ExactPropertySelection(states,provider)
    labels=selection.labels
    # Avoid a dense sector index if the general quotient has widely spaced bits.
    if labels is None or np.max(np.r_[labels,selection.allowed],initial=0)>=256:
        # This fallback retains all high-rank parity possibilities.
        labels=np.empty(0,np.uint64)
        allowed=np.ones(1,bool)
        if selection.labels is not None:
            raise ValueError('Compact parity table unavailable; no numerical screening applied')
        raise ValueError('This runner requires the exact compact parity quotient')
    else:
        allowed=np.zeros(1<<int(int(np.max(np.r_[labels,selection.allowed])).bit_length()),bool)
        allowed[selection.allowed]=True
    screen=states.sum(1),labels,allowed,priority,is_target
    inventory_path=a.output/'inventory.npz'
    status('counting-exact-pair-inventory',source=source,ket_support=len(sources),bra_support=len(targets))
    inventory_source=inventory_path if inventory_path.exists() or a.reuse_parts is None else a.reuse_parts/'inventory.npz'
    if inventory_source.exists():
        with np.load(inventory_source) as z:
            np.testing.assert_array_equal(z['sources'],sources)
            np.testing.assert_array_equal(z['targets'],targets)
            counts=z['counts']
        if not inventory_path.exists():
            save(inventory_path,sources=sources,targets=targets,counts=counts)
    else:
        set_num_threads(min(a.workers, __import__('numba').config.NUMBA_NUM_THREADS))
        counts=inventory(sources,targets,states,*screen)
        save(inventory_path,sources=sources,targets=targets,counts=counts)
    status('exact-pair-inventory-ready',pairs=int(counts.sum()),channels=len(lower),
           ket_support=len(sources),bra_support=len(targets))
    # Validate the distance split on fresh, distributed allowed pairs, including
    # the exact ground branch. No threshold is applied to nonzero amplitudes.
    ctrl_i=[];ctrl_j=[];ctrl_d=[]
    for k in np.unique(np.linspace(0,len(sources)-1,12,dtype=int)):
        i=sources[k]; js,dg=packet_partners(i,targets,states,*screen)
        ids=np.unique(np.r_[np.flatnonzero(dg==1)[:1],np.linspace(0,len(js)-1,min(len(js),4),dtype=int)])
        if use_templates:
            ids=np.unique(np.r_[ids,np.flatnonzero(dg==3)[:1],np.flatnonzero(dg==5)[:1]])
        ctrl_i.extend([i]*len(ids));ctrl_j.extend(js[ids]);ctrl_d.extend(dg[ids])
    checks=evaluate_orders(provider,states[ctrl_i],states[ctrl_j],np.array(ctrl_d))
    if screen_trial is not None:
        checks,check_bounds=checks
    if trial is not None and trial['method'] in ('fused','combined'):
        optimized_data=provider.data
        provider.data=optimized_data._replace(fuse_wave_products=False)
        try:
            direct=provider.moments(states[ctrl_i],states[ctrl_j])
        finally:
            provider.data=optimized_data
    else:
        direct=provider.moments(states[ctrl_i],states[ctrl_j])
    if screen_trial is not None:
        screened=check_bounds>0
        if np.any(np.max(abs(checks[screened]-direct[screened]),axis=(1,2))>check_bounds[screened]):
            raise ValueError('Connected-operator control exceeds its numerical allowance')
        np.testing.assert_allclose(checks[~screened],direct[~screened],atol=1e-12,rtol=1e-11)
    else:
        np.testing.assert_allclose(checks,direct,atol=1e-12,rtol=1e-11)
    if trial is not None:
        status('direct-kernel-control-passed',pairs=len(ctrl_i),
               maximum_error_au=float(np.max(abs(checks-direct),initial=0.)))
    part=a.output/'parts';part.mkdir(exist_ok=True)
    sums=np.zeros((len(e),2,provider.components),complex)
    sum_error=np.zeros(len(e))
    done=0
    total_screened=0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pending=None
        queued_until=0
        for start in range(0,len(sources),a.packet_size):
            stop=min(start+a.packet_size,len(sources))
            file=part/f'part_{start:06d}.npz'
            expected=int(counts[start:stop].sum())
            if not file.exists() and prior_parts is not None and start>=queued_until:
                old=prior_parts/file.name
                if old.is_file():
                    # Original packets are atomically installed and immutable.
                    os.link(old,file)
            if file.exists():
                with np.load(file) as z:
                    if (str(z['identity'])!=ident or int(z['start'])!=start or int(z['stop'])!=stop
                            or int(z['pairs'])!=expected):
                        raise ValueError('Saved action packet does not match its inventory')
                    ids,values=z['indices'],z['values']
                    if (ids.ndim!=1 or np.any(ids<0) or np.any(ids>=len(states))
                            or np.any(np.diff(ids)<=0) or not np.all(is_target[ids])
                            or values.shape!=(len(ids),2,provider.components)
                            or not np.all(np.isfinite(values))):
                        raise ValueError('Invalid saved action packet')
                    sums[ids]+=values
                    if 'component_error_au' in z:
                        error=z['component_error_au']
                        if (screen_trial is None or error.shape!=(len(ids),)
                                or np.any(error<0) or not np.all(np.isfinite(error))):
                            raise ValueError('Incompatible saved screening allowances')
                        sum_error[ids]+=error
                        screened_count=int(z['screened_pairs'])
                        if not 0<=screened_count<=expected:
                            raise ValueError('Invalid count of screened pairs')
                        total_screened+=screened_count
            else:
                if start>=queued_until and monotonic()-t>=a.seconds:
                    status('time-budget-checkpoint',pairs=done,total_pairs=int(counts.sum()),next_source=start)
                    return
                if trial is not None:
                    status('starting-new-packet',pairs=done,total_pairs=int(counts.sum()),next_source=start)
                if start>=queued_until:
                    spans=[(start,stop)]
                    for next_start in range(stop,min(len(sources),start+a.overlap_packets*a.packet_size),
                                       a.packet_size):
                        name=f'part_{next_start:06d}.npz'
                        if (part/name).exists() or (prior_parts is not None and (prior_parts/name).exists()):
                            break
                        spans.append((next_start,min(next_start+a.packet_size,len(sources))))
                    queued_until=spans[-1][1]
                    pending=contract_packets(spans,sources,targets,states,screen,ket,provider,pool,
                                             evaluate_orders,track_bounds=screen_trial is not None)
                packet=next(pending)
                bare,seen=packet[:2]
                if seen!=expected or np.any(bare[~is_target]):
                    raise ValueError('Packet coverage differs from exact inventory')
                occupied=np.any(bare!=0,axis=(1,2))
                extra={}
                if screen_trial is not None:
                    error=packet[2]
                    occupied|=error>0
                    sum_error+=error
                    extra['component_error_au']=error[occupied]
                    extra['screened_pairs']=packet[3]
                    total_screened+=packet[3]
                ids=np.flatnonzero(occupied)
                save(file,identity=ident,start=start,stop=stop,pairs=seen,indices=ids,values=bare[ids],**extra)
                sums+=bare
            done+=expected
            progress=dict(pairs=done,total_pairs=int(counts.sum()),ket_rows=stop,total_ket_rows=len(sources))
            if screen_trial is not None:
                progress['screened_pairs']=total_screened
            status('contracting-fixed-column',**progress)
    if done!=int(counts.sum()):
        raise ValueError('Cannot write incomplete rate column')
    with np.load(terms_path) as terms,np.load(order_path) as ranking:
        delta,contacts=ranked_action(ket,states,first,terms,ranking,a.partners)
    projected=retained_vectors(ref,source,lower,np.column_stack((sums[:,0],sums[:,1],delta)))
    c0,baseline,correction=np.split(projected,3,axis=1)
    if source!=control_source:
        harmonic_action=np.column_stack([
            component@ket[sources] for component in linear_rectangle(states,states[sources],first)])
        harmonic=retained_vectors(ref,source,lower,harmonic_action)
    np.testing.assert_allclose(c0,harmonic,atol=2e-11,rtol=1e-9)
    gap=e[source]-e[lower]
    rates=rate(gap,baseline+correction)
    reference_rates=rate(gap,baseline)
    if source==control_source:
        g=int(np.searchsorted(lower,cold['lower']))
        if g>=len(lower) or lower[g]!=cold['lower'] or cold['coefficient_norm_loss']!=0:
            raise ValueError('Exact cold control is missing')
        np.testing.assert_allclose(reference_rates[g],cold['baseline_s_inverse'],atol=1e-8,rtol=1e-9)
        np.testing.assert_allclose(rates[g],cold['modified_s_inverse'],atol=1e-8,rtol=1e-9)
    if not np.all(np.isfinite(rates)) or np.any(rates<0):
        raise ValueError('Invalid absolute emission rates')
    for name,digest in fixed.items():
        if sha(Path(name))!=digest:
            raise ValueError('An immutable input changed during the calculation')
    if a.reuse_parts is not None and sha(prior_path)!=config['reuse_inputs']['sha256']:
        raise ValueError('The original checkpoint inputs changed during the calculation')
    extra={}
    if screen_trial is not None:
        from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
        projected_error=retained_vectors(ref,source,lower,sum_error,absolute=True)
        radius=np.sqrt(3.)*projected_error[:,None]
        weight=EINSTEIN_PER_CM3_AU2*gap[:,None]**3
        moments=np.linalg.norm((baseline+correction).reshape(len(lower),-1,3),axis=2)
        error=weight*radius*(2*moments+radius)
        tolerance=np.maximum(1e-10,1e-6*rates)
        failed=np.any(error>tolerance,axis=1)
        if failed.any():
            atomic(a.output/'rate_refinement.json',dict(lower=lower[failed].tolist(),
                   maximum_error_s_inverse=float(error[failed].max()),certified=False))
            raise ValueError('Selected channels require exact refinement')
        extra['rate_error_allowance_s_inverse']=error.T
    totals=rates.sum(0)
    branching=np.divide(rates,totals,out=np.zeros_like(rates),where=totals>0)
    out=a.output/f'source_{source:06d}.npz'
    save(out,identity=ident,source=source,lower=lower,frequency_cm=gap,
         rates=rates.T,branching=branching.T,baseline_rates=reference_rates.T,
         baseline_amplitude_au=baseline,ranked_correction_au=correction,ranked_partners=a.partners,
         qualification=np.array('fixed-catalog finite-wave ranked intervention'),**extra)
    report=dict(complete=True,source=source,identity=ident,states=len(e),channels=len(lower),
        partners=a.partners,contacts=contacts,baseline_pairs=done,total_rates_s_inverse=rates.sum(0).tolist(),
        scope='Fixed catalog with the same frozen ranked external operator')
    if source==control_source:
        report['exact_cold_rate_s_inverse']=rates[g].tolist()
    if screen_trial is not None:
        report['screened_pairs']=total_screened
        report['screen_limit_au']=screen_limit
        report['used_moment_tables']=use_templates
        report['maximum_rate_error_allowance_s_inverse']=float(error.max())
        report['rate_allowance_absolute_floor_s_inverse']=1e-10
        report['rate_allowance_relative']=1e-6
    report['column_sha256']=sha(out)
    atomic(a.output/'verification.json',report)
    status('fixed-ranked-source-verified',**report)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
