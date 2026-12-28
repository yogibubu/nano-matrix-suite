"""Projectors confined to new states cannot alter the old moment block."""
from itertools import product
import numpy as np


def test_outside_projectors_have_zero_legacy_block():
    from even_projector_update import even_projector_corrections
    states=np.array(sorted((s for s in product(range(5),repeat=2) if sum(s)<=4),
                           key=lambda s:(sum(s),s)),np.int64)
    n=int(np.count_nonzero(states.sum(1)<=3));lookup={tuple(s):i for i,s in enumerate(states)}
    pairs=np.array([(lookup[2,0],lookup[4,0]),(lookup[0,4],lookup[2,2])])
    values=np.array([[-.4,.3,.02,.02],[.7,-.6,.01,.01]],complex)
    first=np.array([[.2,.3],[.1,.5]])
    full=even_projector_corrections(states,pairs,values,first)
    relevant=np.any(pairs<n,axis=1)
    restricted=even_projector_corrections(states,pairs[relevant],values[relevant],first)
    assert any(d[:n,:n].nnz for d in full)
    for expected,actual in zip(full,restricted):
        np.testing.assert_array_equal(expected[:n,:n].toarray(),actual[:n,:n].toarray())


def test_journal_update_controls_only_the_saved_domain(tmp_path,monkeypatch):
    import refresh_even_property_journal as module
    from even_projector_update import even_projector_corrections
    states=np.array(sorted((s for s in product(range(5),repeat=2) if sum(s)<=4),
                           key=lambda s:(sum(s),s)),np.int64)
    n=int(np.count_nonzero(states.sum(1)<=3));lookup={tuple(s):i for i,s in enumerate(states)}
    pairs=np.array([(lookup[2,0],lookup[4,0]),(lookup[0,4],lookup[2,2])])
    values=np.array([[-.4,.3,.02,.02],[.7,-.6,.01,.01]],complex)
    first=np.array([[.2,.3],[.1,.5]])
    full=even_projector_corrections(states,pairs,values,first)
    by_pair={tuple(pair):v for pair,v in zip(pairs,values)}
    def coefficients(provider,occupations,selected,derivatives,**unused):
        assert len(selected)==1
        vv=np.array([by_pair[tuple(pair)] for pair in selected])
        return even_projector_corrections(occupations,selected,vv,derivatives),vv
    monkeypatch.setattr(module,'even_projector_update',coefficients)
    class Provider:
        def __init__(self,updated):self.updated=updated
        def moments(self,left,right):
            ii=[lookup[tuple(s)] for s in left];jj=[lookup[tuple(s)] for s in right]
            assert max(ii+jj)<n
            out=np.zeros((len(ii),3,len(first)),complex)
            if self.updated:
                for k,d in enumerate(full):out[:,2,k]=np.asarray(d[jj,ii]).ravel()
            return out
    source=tmp_path/'source';source.mkdir();target=tmp_path/'target'
    endpoints=np.column_stack(np.triu_indices(n));orders=np.zeros((len(endpoints),3,len(first)),complex)
    path=source/'part_00000000.npz';np.savez_compressed(path,identity='old',pairs=endpoints,orders=orders)
    before=path.read_bytes()
    report=module.refresh_even_property_journal(Provider(False),Provider(True),states,pairs,first,
        source,target,'old','new',journal_state_count=n)
    assert report['verified'] and report['projectors_outside_journal']==1
    assert report['new_even_projectors']==1 and path.read_bytes()==before
    with np.load(target/path.name) as z:
        np.testing.assert_array_equal(z['orders'][:,:2],orders[:,:2])
        for k,d in enumerate(full):
            np.testing.assert_array_equal(z['orders'][:,2,k],np.asarray(d[endpoints[:,1],endpoints[:,0]]).ravel())
