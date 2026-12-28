"""Reuse immutable tensor polynomials; rebuild every translated resonance mask.

Occupation-dependent scalar caches are invalidated at every mask change.
Only structural joins and immutable field/property coefficients are shared.
Cold finite-remainder handling always uses the established full factory.
"""
from collections import OrderedDict
from copy import copy
from threading import Lock,local
import numpy as np
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions
from matrix_trinity.native_resonant_property import NativeResonantProperty


def packed_mask(result,weights):
    exclusions=_direct_polyad_exclusions(result)
    mask={n:tuple(p for p in partners if p!=n) for n,partners in exclusions.items()}
    mask={n:p for n,p in mask.items() if p}
    code=lambda n:int(np.asarray(n,np.int64).astype(np.uint64)@weights)
    states=sorted(mask,key=code);offsets=[0];targets=[]
    for n in states:targets.extend(mask[n]);offsets.append(len(targets))
    count=len(weights)
    return dict(mask_states=np.asarray(states,np.int64).reshape(-1,count),mask_hashes=np.asarray([code(n) for n in states],np.uint64),
        mask_offsets=np.asarray(offsets,np.int64),mask_targets=np.asarray(targets,np.int64).reshape(-1,count))


class UVPacketWorkspace:
    def __init__(self,field,derivatives):
        self.field=field;self.derivatives=derivatives;self.operator=GVPT2EffectiveOperator(field)
        self.native_base=None;self.memo=None;self.last_raw_orders=None

    def begin_packet(self):
        # Retain modalized tensors, canonical terms and their structural index.
        for key in ('cubic_couplings','occupation_harmonic_energies','effective_dd_elements',
                    'effective_diagonal_elements','second_order','quartic_diagonal','directed_second_order'):
            self.operator.workspace.get(key,{}).clear()

    def native_for(self,result,background):
        if not np.any(background):
            return NativeResonantProperty.from_gvpt2(result,self.field,self.derivatives,maximum_work=1000000000)
        if self.native_base is None:
            self.native_base=NativeResonantProperty.from_gvpt2(result,self.field,self.derivatives,maximum_work=1000000000)
            self.memo=self.native_base._field_cache()
            return self.native_base
        obj=copy(self.native_base)
        obj.data=self.native_base.data._replace(**packed_mask(result,self.native_base.data.weights))
        self.memo.kinds.fill(-1)  # field values contain mask-dependent denominators
        obj._local=local();obj._local.field_cache=(obj.data,self.memo)
        obj._moment_cache=OrderedDict();obj._moment_cache_lock=Lock();obj._moment_cache_size=0
        obj._cold_correction=None  # this branch is restricted to nonzero backgrounds
        obj.last_work=np.array([],np.int64)
        return obj
