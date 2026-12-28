from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from uv_packet_workspace import UVPacketWorkspace,NativeResonantProperty


def test_new_mask_invalidates_scalar_values_without_mutating_old_data():
    D=namedtuple('D','weights mask_states mask_hashes mask_offsets mask_targets')
    old=D(np.array([7,11],np.uint64),np.zeros((0,2),int),np.zeros(0,np.uint64),np.array([0]),np.zeros((0,2),int))
    workspace=UVPacketWorkspace.__new__(UVPacketWorkspace)
    workspace.native_base=SimpleNamespace(data=old,_cold_correction='old callback')
    workspace.memo=SimpleNamespace(kinds=np.array([0,1,2]))
    result=SimpleNamespace(states=((1,0),(0,2)),blocks=(dict(indices=[0,1],hamiltonian_cm=np.array([[100.,5.],[5.,200.]])),))
    new=workspace.native_for(result,np.array([1,0]))
    assert new is not workspace.native_base and new.data is not old
    np.testing.assert_array_equal(workspace.memo.kinds,[-1,-1,-1])
    assert len(new.data.mask_states)==2 and len(old.mask_states)==0
    assert new._cold_correction is None and not new._moment_cache
    assert workspace.native_base._cold_correction=='old callback'


def test_cold_packet_always_uses_full_factory(monkeypatch):
    sentinel=object();seen=[]
    monkeypatch.setattr(NativeResonantProperty,'from_gvpt2',lambda *args,**kw:(seen.append(args),sentinel)[1])
    workspace=UVPacketWorkspace.__new__(UVPacketWorkspace);workspace.field=object();workspace.derivatives=object()
    assert workspace.native_for(object(),np.zeros(2,int)) is sentinel
    assert len(seen)==1
