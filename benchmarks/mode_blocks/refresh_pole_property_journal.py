"""Fresh affected moments when an old even-projector quotient is undefined.

At an exact pole, subtracting the old external A2 coefficient is not a
well-defined update. Recontract affected saved moments with the enlarged
partition instead. Unaffected rows and immutable source journals are preserved.
"""
from pathlib import Path
import hashlib
import numpy as np


def affected_moment_keys(states,pairs,first,journal_state_count):
    """Support of D1 dA2 + h.c. and the normalization anticommutator.

    Include both raising and lowering neighbours, and collected cold remainders.
    No numerical coupling or dipole threshold is used.
    """
    states=np.asarray(states);n=journal_state_count
    keys=[tuple(np.repeat(np.flatnonzero(s),s[s!=0])) for s in states]
    lookup={key:i for i,key in enumerate(keys)}
    active=np.flatnonzero(np.any(np.asarray(first)!=0,axis=0));affected=set()
    def add(i,j):
        if i<n and j<n:affected.add(min(i,j)*n+max(i,j))
    for a,b in np.asarray(pairs,np.int64):
        for endpoint,other in ((a,b),(b,a)):
            key=list(keys[endpoint])
            for mode in active:
                for sign in (-1,1):
                    neighbour=key.copy()
                    if sign<0:
                        if mode not in neighbour:continue
                        neighbour.remove(mode)
                    else:neighbour.append(int(mode));neighbour.sort()
                    j=lookup.get(tuple(neighbour))
                    if j is not None:add(int(other),j)
    vacuum=lookup[()]
    for i in np.unique(pairs):
        if states[i].sum()==1:add(vacuum,int(i))
    return np.asarray(sorted(affected),np.int64)


def refresh_pole_property_journal(new_provider,states,pairs,first,source,target,
                                  source_identity,identity,*,journal_state_count,progress=None,batch_size=256):
    n=journal_state_count;keys=affected_moment_keys(states,pairs,first,n)
    source=Path(source);target=Path(target)
    if source.resolve()==target.resolve():raise ValueError('Separate immutable journals required')
    target.mkdir(parents=True,exist_ok=True)
    paths=sorted(p for p in source.glob('part_*.npz') if p.stem[5:].isdigit())
    before=hashlib.sha256();after=hashlib.sha256();count=changed=fresh_count=0;maximum=0.;largest=[]
    for path in paths:
        raw=path.read_bytes();before.update(path.name.encode());before.update(hashlib.sha256(raw).digest())
        with np.load(path) as z:
            if str(z['identity'])!=source_identity:raise ValueError('Source identity mismatch')
            endpoints=np.asarray(z['pairs'],np.int64);original=z['orders'];orders=original.copy()
        if np.any(endpoints<0) or np.any(endpoints>=n):raise ValueError('Saved endpoint outside the declared journal support')
        row_keys=np.minimum(endpoints[:,0],endpoints[:,1])*n+np.maximum(endpoints[:,0],endpoints[:,1])
        selected=np.flatnonzero(np.isin(row_keys,keys))
        for start in range(0,len(selected),batch_size):
            rows=selected[start:start+batch_size];pp=endpoints[rows]
            actual=new_provider.moments(states[pp[:,0]],states[pp[:,1]])
            np.testing.assert_allclose(actual[:,:2],original[rows,:2],atol=2e-12,rtol=2e-12)
            orders[rows,2]=actual[:,2]
        fresh_count+=len(selected)
        np.testing.assert_array_equal(orders[:,:2],original[:,:2])
        if not np.all(np.isfinite(orders)):raise ValueError('Nonfinite freshly updated order')
        changed+=int(np.count_nonzero(np.any(orders[:,2]!=original[:,2],axis=1)));count+=len(endpoints)
        destination=target/path.name
        if destination.exists():
            with np.load(destination) as z:
                if str(z['identity'])!=identity:raise ValueError('Target identity mismatch')
                np.testing.assert_array_equal(z['pairs'],endpoints);np.testing.assert_array_equal(z['orders'],orders)
        else:
            tmp=destination.with_name(destination.stem+'.pending.npz')
            np.savez_compressed(tmp,identity=identity,pairs=endpoints,orders=orders);tmp.replace(destination)
        scores=np.linalg.norm(orders[:,2,3:],axis=1) if orders.shape[-1]>=6 else np.linalg.norm(orders[:,2],axis=1)
        maximum=max(maximum,float(np.max(scores,initial=0)))
        for k in np.argsort(scores)[-3:]:largest.append(dict(pair=endpoints[k].tolist(),mechanical_second_order_norm_au=float(scores[k])))
        largest=sorted(largest,key=lambda row:row['mechanical_second_order_norm_au'],reverse=True)[:30]
        if progress:progress(dict(phase='recontracting-exact-pole-affected-orders',pairs=count,fresh_pairs=fresh_count,changed_pairs=changed))
    for path in paths:
        after.update(path.name.encode());after.update(hashlib.sha256(path.read_bytes()).digest())
    if before.digest()!=after.digest():raise ValueError('Source journal changed during update')
    return dict(verified=True,kind='fresh-affected-rows-at-exact-even-poles',pairs=count,changed_pairs=changed,
        fresh_pairs=fresh_count,structurally_affected_pairs=len(keys),journal_state_count=int(n),
        old_journal_preserved=True,old_journal_sha256=before.hexdigest(),orders_zero_and_one_unchanged=True,
        reference_identity=identity,maximum_mechanical_second_order_norm_au=maximum,largest=largest)
