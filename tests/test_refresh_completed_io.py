"""A resume must not decompress source amplitudes whose target is complete."""
from pathlib import Path
import numpy as np
from refresh_property_journal import refresh_property_journal


def test_completed_source_orders_are_not_loaded_and_remaining_rows_are_preserved(tmp_path, monkeypatch):
    source=tmp_path/'source';target=tmp_path/'target';source.mkdir();target.mkdir()
    for k,pair in enumerate(([0,1],[1,2])):
        np.savez(source/f'part_{k:08d}.npz',identity='old',pairs=[pair],orders=np.zeros((1,3,6)))
    np.savez(target/'part_00000000.npz',identity='new',pairs=[[0,1]],orders=np.zeros((1,3,6)))
    original_load=np.load;seen=[]
    class CheckedFile:
        def __init__(self,path,*args,**kwargs):self.path=path;self.file=original_load(path,*args,**kwargs)
        def __enter__(self):return self
        def __exit__(self,*args):self.file.close()
        def __contains__(self,key):return key in self.file
        def __getitem__(self,key):
            if key=='orders' and isinstance(self.path,Path) and self.path.parent==source:
                seen.append(self.path.name)
                assert self.path.name!='part_00000000.npz','Completed amplitudes were decompressed'
            return self.file[key]
    monkeypatch.setattr('refresh_property_journal.np.load',CheckedFile)
    class Provider:
        def moments(self,initial,final):
            np.testing.assert_array_equal(initial,[[1]]);np.testing.assert_array_equal(final,[[2]])
            return np.zeros((len(initial),3,6),complex)
    report=refresh_property_journal(Provider(),np.arange(3)[:,None],source,target,'old','new')
    assert report['verified'] and report['pairs']==2 and report['old_journal_preserved']
    assert seen==['part_00000001.npz']
    with original_load(target/'part_00000001.npz') as z:
        np.testing.assert_array_equal(z['pairs'],[[1,2]])
