"""Exact journal update after adding even projectors to a fixed Fermi field."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.sparse import coo_matrix
from even_projector_update import even_projector_update


def refresh_even_property_journal(old_provider,new_provider,states,pairs,first,source,target,
                                  source_identity,identity,*,workers=1,progress=None,journal_state_count=None):
    states=np.asarray(states);pairs=np.asarray(pairs,np.int64).reshape(-1,2)
    n=len(states) if journal_state_count is None else journal_state_count
    if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or not 0<n<=len(states):
        raise ValueError('Valid journal-support prefix required')
    original_pairs=len(pairs)
    # D1 dA2 + dA2† D1 - (dN D1 + D1 dN)/2 has zero old/old
    # block for a projector with both endpoints outside the old support.
    # New-state moments remain subject to their own guarded acquisition.
    pairs=pairs[np.any(pairs<n,axis=1)]
    source=Path(source);target=Path(target)
    if source.resolve()==target.resolve():raise ValueError('Separate immutable journals required')
    target.mkdir(parents=True,exist_ok=True)
    # A finite quotient cannot be subtracted at an exact degeneracy. Recompute
    # the affected saved rows with the new partition, retaining all others.
    if len(pairs) and hasattr(old_provider,'data'):
        gaps=(states[pairs[:,1]]-states[pairs[:,0]])@old_provider.data.omega
        if np.any(abs(gaps)<=old_provider.data.tolerance):
            from refresh_pole_property_journal import refresh_pole_property_journal
            report=refresh_pole_property_journal(new_provider,states,pairs,first,source,target,
                source_identity,identity,journal_state_count=n,progress=progress)
            report.update(new_even_projectors=len(pairs),projectors_outside_journal=original_pairs-len(pairs))
            return report
    delta,coefficients=even_projector_update(old_provider,states,pairs,first,workers=workers)
    delta=tuple(d[:n,:n].tocsr() for d in delta)
    vacuum=int(np.flatnonzero(states.sum(1)==0)[0])
    # The collected pole-first cold remainder is part of the public factory.
    # Qualify its change separately rather than assuming the generic identity.
    changed=np.unique(pairs) if len(pairs) else np.empty(0,int)
    changed=changed[changed<n]
    fundamentals=changed[states[changed].sum(1)==1]
    if len(fundamentals):
        p=np.column_stack((np.full(len(fundamentals),vacuum),fundamentals))
        old=old_provider.moments(states[p[:,0]],states[p[:,1]])
        new=new_provider.moments(states[p[:,0]],states[p[:,1]])
        np.testing.assert_allclose(old[:,:2],new[:,:2],atol=2e-12,rtol=2e-12)
        generic=np.column_stack([np.asarray(d[p[:,1],p[:,0]]).ravel() for d in delta])
        residual=new[:,2]-old[:,2]-generic
        corrected=[]
        for k,d in enumerate(delta):
            extra=coo_matrix((np.r_[residual[:,k],residual[:,k].conjugate()],
                (np.r_[p[:,1],p[:,0]],np.r_[p[:,0],p[:,1]])),shape=d.shape)
            corrected.append((d+extra).tocsr())
        delta=tuple(corrected)
    # Distributed strongest changes and cold/finite controls compare against
    # fresh orders before any archived value is accepted.
    controls={(vacuum,int(i)) for i in fundamentals}
    for d in delta:
        coo=d.tocoo()
        for k in np.argsort(abs(coo.data))[-4:]:
            i,j=int(coo.col[k]),int(coo.row[k]);controls.add((min(i,j),max(i,j)))
    controls=np.asarray(sorted(controls),np.int64).reshape(-1,2)
    error=0.
    if len(controls):
        old=old_provider.moments(states[controls[:,0]],states[controls[:,1]])
        expected=new_provider.moments(states[controls[:,0]],states[controls[:,1]])
        actual=old.copy();actual[:,2]+=np.column_stack([np.asarray(d[controls[:,1],controls[:,0]]).ravel() for d in delta])
        error=float(np.max(abs(actual-expected),initial=0))
        np.testing.assert_allclose(actual,expected,atol=2e-8,rtol=2e-8)
    paths=sorted(p for p in source.glob('part_*.npz') if p.stem[5:].isdigit())
    before=hashlib.sha256();after=hashlib.sha256();count=changed_count=0;maximum=0.;largest=[]
    for path in paths:
        raw=path.read_bytes();before.update(path.name.encode());before.update(hashlib.sha256(raw).digest())
        with np.load(path) as z:
            if str(z['identity'])!=source_identity:raise ValueError('Source identity mismatch')
            endpoints=np.asarray(z['pairs'],np.int64);original=z['orders'];orders=original.copy()
        if np.any(endpoints<0) or np.any(endpoints>=n):raise ValueError('Saved endpoint outside the declared journal support')
        correction=np.column_stack([np.asarray(d[endpoints[:,1],endpoints[:,0]]).ravel() for d in delta])
        orders[:,2]+=correction
        np.testing.assert_array_equal(orders[:,:2],original[:,:2])
        if not np.all(np.isfinite(orders)):raise ValueError('Nonfinite updated order')
        destination=target/path.name
        if destination.exists():
            with np.load(destination) as z:
                assert str(z['identity'])==identity
                np.testing.assert_array_equal(z['pairs'],endpoints);np.testing.assert_array_equal(z['orders'],orders)
        else:
            tmp=destination.with_name(destination.stem+'.pending.npz')
            np.savez_compressed(tmp,identity=identity,pairs=endpoints,orders=orders);tmp.replace(destination)
        count+=len(endpoints);changed_count+=int(np.count_nonzero(np.any(correction!=0,axis=1)))
        scores=np.linalg.norm(orders[:,2,3:],axis=1) if orders.shape[-1]>=6 else np.linalg.norm(orders[:,2],axis=1)
        maximum=max(maximum,float(np.max(scores,initial=0)))
        for k in np.argsort(scores)[-3:]:largest.append(dict(pair=endpoints[k].tolist(),mechanical_second_order_norm_au=float(scores[k])))
        largest=sorted(largest,key=lambda row:row['mechanical_second_order_norm_au'],reverse=True)[:30]
        if progress:progress(dict(phase='updating-even-projector-orders',pairs=count,changed_pairs=changed_count))
    for path in paths:
        after.update(path.name.encode());after.update(hashlib.sha256(path.read_bytes()).digest())
    assert before.digest()==after.digest()
    return dict(verified=True,kind='exact-even-projector-update',pairs=count,changed_pairs=changed_count,
        journal_state_count=int(n),new_even_projectors=len(pairs),projectors_outside_journal=original_pairs-len(pairs),
        old_journal_preserved=True,old_journal_sha256=before.hexdigest(),orders_zero_and_one_unchanged=True,
        reference_identity=identity,fresh_controls=len(controls),maximum_fresh_order_error_au=error,
        maximum_mechanical_second_order_norm_au=maximum,largest=largest)
