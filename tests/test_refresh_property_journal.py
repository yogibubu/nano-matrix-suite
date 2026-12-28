import numpy as np
from refresh_property_journal import refresh_property_journal


def test_refresh_deduplicates_and_resumes_without_repeating_completed_pairs(tmp_path):
    source=tmp_path/'old';target=tmp_path/'new';source.mkdir();states=np.eye(2,dtype=int)
    for k,pairs in enumerate(([[0,0],[0,1]],[[0,1],[1,1]])):
        orders=np.zeros((2,3,6),complex);orders[:,0]=2
        np.savez_compressed(source/f'part_{k:08d}.npz',identity='old',pairs=np.array(pairs),orders=orders)
    class Provider:
        calls=0
        def moments(self,a,b):
            self.calls+=len(a);result=np.zeros((len(a),3,6),complex)
            result[:,0]=2;result[:,1]=.2;result[:,2]=.3
            return result
    provider=Provider();first=refresh_property_journal(provider,states,source,target,'old','new',workers=2,group_size=2)
    assert first['verified'] and first['pairs']==3 and first['duplicates_removed']==1
    assert provider.calls==3
    before={p.name:p.read_bytes() for p in target.glob('part_*.npz')}
    second=refresh_property_journal(provider,states,source,target,'old','new',workers=2)
    assert second['verified'] and provider.calls==3
    assert before=={p.name:p.read_bytes() for p in target.glob('part_*.npz')}


def test_refresh_pair_keys_do_not_wrap_for_large_catalogs(tmp_path):
    states=np.zeros((131072,1),np.int8);source=tmp_path/'old';source.mkdir()
    pairs=np.array([[0,32768],[32768,32768]],np.uint32)
    orders=np.zeros((2,3,6),complex);orders[:,0]=2
    np.savez_compressed(source/'part_00000000.npz',identity='old',pairs=pairs,orders=orders)
    class Provider:
        def moments(self,a,b):
            result=np.zeros((len(a),3,6),complex);result[:,0]=2
            return result
    report=refresh_property_journal(Provider(),states,source,tmp_path/'new','old','new')
    assert report['pairs']==2 and report['duplicates_removed']==0
