"""Refresh changed wave operators on an immutable, deduplicated moment journal."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,io,time
import numpy as np
from extend_cached_cascade import native_pair_batches


def refresh_property_journal(provider, states, source, target, source_identity, identity,
                             *, workers=1, group_size=65536, progress=None):
    source=Path(source);target=Path(target);states=np.asarray(states)
    if source.resolve()==target.resolve():raise ValueError('Distinct source and target journals required')
    target.mkdir(parents=True,exist_ok=True)
    def journal_parts(folder):
        return sorted(p for p in folder.glob('part_*.npz') if p.stem[5:].isdigit())
    # Keep interrupted writes for inspection; only atomic final files count.
    for pending in target.glob('part_*.pending.npz'):
        pending.rename(pending.with_suffix('.incomplete'))
    files=journal_parts(source);size=len(states);counts=[];parts=[];digest=hashlib.sha256()
    from exact_property_selection import ExactPropertySelection
    selection=ExactPropertySelection(states,provider) if hasattr(provider,'data') else None
    exact_zero_pairs=0
    started=time.time()
    for path in files:
        raw=path.read_bytes();digest.update(path.name.encode());digest.update(hashlib.sha256(raw).digest())
        with np.load(io.BytesIO(raw)) as z:
            if str(z['identity'])!=source_identity:raise ValueError('Source journal identity mismatch')
            pairs=np.asarray(z['pairs'],np.int64);counts.append(len(pairs));parts.append(pairs[:,0]*size+pairs[:,1])
    keys,first=np.unique(np.concatenate(parts) if parts else np.empty(0,np.int64),return_index=True)
    del parts
    first=np.sort(first);complete=np.zeros(len(keys),bool);best=[]
    maximum_zero_order_error=0.;changed=0;number=0
    for path in journal_parts(target):
        with np.load(path) as z:
            if str(z['identity'])!=identity:raise ValueError('Target journal identity mismatch')
            pairs=np.asarray(z['pairs'],np.int64);pairkeys=pairs[:,0]*size+pairs[:,1];ix=np.searchsorted(keys,pairkeys)
            if np.any(ix>=len(keys)) or not np.array_equal(keys[ix],pairkeys):raise ValueError('Unknown refreshed pair')
            if np.any(complete[ix]) or len(np.unique(ix))!=len(ix):raise ValueError('Duplicate refreshed pairs')
            complete[ix]=True
            changed+=int(z['changed_pairs']) if 'changed_pairs' in z else 0
            maximum_zero_order_error=max(maximum_zero_order_error,float(z['zero_order_error_au'])) if 'zero_order_error_au' in z else maximum_zero_order_error
        number=max(number,int(path.stem.split('_')[-1])+1)
    done=int(complete.sum())
    def notify():
        if progress:progress(dict(phase='refreshing-resonant-moments',pairs=done,unique_pairs=len(keys),source_rows=int(sum(counts)),elapsed_s=time.time()-started))
    notify()
    def old_groups():
        offset=0;pending_pairs=[];pending_orders=[];pending_count=0
        for path,count in zip(files,counts):
            lo,hi=np.searchsorted(first,(offset,offset+count));rows=first[lo:hi]-offset;offset+=count
            if not len(rows):continue
            with np.load(path) as z:
                pairs=np.asarray(z['pairs'][rows],np.int64)
                ix=np.searchsorted(keys,pairs[:,0]*size+pairs[:,1]);keep=~complete[ix]
                if not np.any(keep):continue
                orders=z['orders'][rows[keep]]
            pending_pairs.append(pairs[keep]);pending_orders.append(orders);pending_count+=int(keep.sum())
            if pending_count>=group_size:
                yield np.concatenate(pending_pairs),np.concatenate(pending_orders)
                pending_pairs=[];pending_orders=[];pending_count=0
        if pending_count:yield np.concatenate(pending_pairs),np.concatenate(pending_orders)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for pairs,old in old_groups():
            order=np.argsort(pairs[:,0]*size+pairs[:,1]);sorted_keys=(pairs[:,0]*size+pairs[:,1])[order]
            def refreshed_groups():
                nonlocal exact_zero_pairs
                zero=selection.zeros(pairs) if selection is not None else np.zeros(len(pairs),bool)
                if np.any(old[zero]!=0):raise ValueError('Old moment contradicts exact property selection')
                zero_pairs=pairs[zero]
                for start in range(0,len(zero_pairs),4096):
                    pp=zero_pairs[start:start+4096]
                    exact_zero_pairs+=len(pp)
                    yield pp,np.zeros((len(pp),)+old.shape[1:],complex)
                yield from native_pair_batches(provider,states,pairs[~zero],pool,workers,completion_order=True,batch_size=16)
            for refreshed,values in refreshed_groups():
                original=old[order[np.searchsorted(sorted_keys,refreshed[:,0]*size+refreshed[:,1])]]
                error=float(np.max(abs(values[:,0]-original[:,0]),initial=0))
                maximum_zero_order_error=max(maximum_zero_order_error,error)
                np.testing.assert_allclose(values[:,0],original[:,0],atol=2e-13,rtol=2e-13)
                if not np.all(np.isfinite(values)):raise ValueError('Nonfinite refreshed order')
                values[:,0]=original[:,0]  # D1 and the modal gauge are unchanged.
                changed_rows=int(np.count_nonzero(np.any(values!=original,axis=(1,2))));changed+=changed_rows
                path=target/f'part_{number:08d}.npz';tmp=target/f'part_{number:08d}.pending.npz'
                np.savez_compressed(tmp,identity=identity,pairs=refreshed,orders=values,changed_pairs=changed_rows,zero_order_error_au=error);tmp.replace(path);number+=1
                ix=np.searchsorted(keys,refreshed[:,0]*size+refreshed[:,1]);complete[ix]=True;done+=len(refreshed)
                notify()
    if not np.all(complete):raise ValueError('Incomplete refreshed journal')
    # Audit every saved part, including those restored after an interruption.
    for path in journal_parts(target):
        with np.load(path) as z:
            pairs=z['pairs'];values=z['orders'];scores=np.linalg.norm(values[:,2,3:],axis=1)
            for k in np.argsort(scores)[-3:]:best.append(dict(pair=pairs[k].tolist(),mechanical_second_order_norm_au=float(scores[k]),real=values[k].real.tolist()))
            best=sorted(best,key=lambda v:v['mechanical_second_order_norm_au'],reverse=True)[:100]
    after=hashlib.sha256()
    for path in files:
        after.update(path.name.encode());after.update(hashlib.sha256(path.read_bytes()).digest())
    if after.digest()!=digest.digest():raise ValueError('Original journal changed during refresh')
    return dict(verified=True,phase='orders-migrated',exact_zero_pairs_this_run=exact_zero_pairs,pairs=len(keys),source_rows=int(sum(counts)),duplicates_removed=int(sum(counts)-len(keys)),changed_pairs_this_run=changed,changed_pairs=changed,old_journal_preserved=True,old_journal_sha256=digest.hexdigest(),orders_zero_preserved=True,maximum_zero_order_recomputed_error_au=maximum_zero_order_error,reference_identity=identity,maximum_mechanical_second_order_norm_au=best[0]['mechanical_second_order_norm_au'] if best else 0.,largest=best,elapsed_s=time.time()-started)
