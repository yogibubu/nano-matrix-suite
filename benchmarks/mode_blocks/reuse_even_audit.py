"""Reuse only verified, unchanged rows outside an even-projector update.

Primitive fields and first-order exclusions must agree. Enlarging only the even
mask cannot create a new external A2 pole on a formerly passing unchanged row.
D1 neighbours of every new even projector, all former failures, and translated
cold remainders are always checked again. Mixed-state rates are never reused.
"""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from numba import njit
from requalify_cascade import sha
from property_reference_mask import load_mask
from refresh_pole_property_journal import affected_moment_keys
from matrix_trinity.native_resonant_property import _internal


@njit(nogil=True)
def _global_odd_internal(states,pairs,data):
    for i,j in pairs:
        if not _internal(states[i],states[j]-states[i],data):return False
    return True


class EvenAuditReuse:
    def __init__(self,previous,old_model,old_archive,new_model,context,states,provider,first):
        self.previous=Path(previous);self.archive=Path(old_archive);self.last_name=None;self.part=None
        old=json.loads((self.previous/'inputs.json').read_text())
        for key in ('samples','support_wave_limit','absolute_tolerance_au','relative_tolerance'):
            if old[key]!=context[key]:raise ValueError('Different audit controls')
        if old['samples']!=0:raise ValueError('Only exhaustive audit chunks can be inherited')
        self.old_files=sorted(Path(p).name for p in old['files'] if Path(p).stem.startswith('part_') and Path(p).stem[5:].isdigit())
        self.old_indices={name:i for i,name in enumerate(self.old_files)}
        self.old_hashes={Path(p).name:d for p,d in old['files'].items() if Path(p).name in self.old_indices}
        def science(files):
            skip={'reference.npz','verify_supported_journal.py','check_property_batch.py','reuse_audit_chunks.py'}
            return Counter((Path(p).name,d) for p,d in files.items() if Path(p).name not in skip and Path(p).name not in self.old_indices
                           and not (Path(p).stem.startswith('part_') and Path(p).stem[5:].isdigit()))
        if science(old['files'])!=science(context['files']):raise ValueError('Primitive fields or native science code changed')
        old_model=Path(old_model);new_model=Path(new_model)
        expected=[d for p,d in old['files'].items() if Path(p).name=='reference.npz']
        if expected!=[sha(old_model/'reference.npz')]:raise ValueError('Previous model does not match audit')
        with np.load(old_model/'reference.npz') as before,np.load(new_model/'reference.npz') as after:
            self.old_n=len(before['states']);np.testing.assert_array_equal(states[:self.old_n],before['states'])
            for key in ('frequencies_cm','virtual_fermi_shifts','virtual_fermi_zero_cm'):
                if key not in before or key not in after:raise ValueError('Explicit first-order partition required')
                np.testing.assert_array_equal(before[key],after[key])
            self.old_identity=str(before['identity']);self.new_identity=str(after['identity'])
        self.states_for_cold=states[:self.old_n]
        old_pairs=load_mask(old_model/'reference.npz');new_pairs=load_mask(new_model/'reference.npz')
        if old_pairs is None or new_pairs is None:raise ValueError('Complete certified direct masks required')
        n=len(states);old_keys=old_pairs[:,0]*n+old_pairs[:,1];new_keys=new_pairs[:,0]*n+new_pairs[:,1]
        if not np.all(np.isin(old_keys,new_keys,assume_unique=True)):raise ValueError('Direct masks are not monotonically enlarged')
        added=new_pairs[~np.isin(new_keys,old_keys,assume_unique=True)]
        odd=(states[added[:,0]].sum(1)-states[added[:,1]].sum(1))%2!=0
        data=provider.data
        empty=data._replace(mask_states=np.empty((0,states.shape[1]),np.int64),mask_hashes=np.empty(0,np.uint64),
            mask_offsets=np.zeros(1,np.int64),mask_targets=np.empty((0,states.shape[1]),np.int64))
        if np.any(odd) and not _global_odd_internal(states,added[odd],empty):raise ValueError('First-order exclusion operator changed')
        even=added[~odd];even=even[even[:,0]<even[:,1]]
        self.affected=affected_moment_keys(states,even,first,self.old_n)
        self.cold_changed=bool(len(added) and np.any((states[added[:,0]].sum(1)==1)|(states[added[:,1]].sum(1)==1)))
        self.proof=dict(kind='unchanged-even-mask-audit-rows',old_identity=self.old_identity,new_identity=self.new_identity,
            first_order_operator_unchanged=True,masks_only_enlarged=True,new_even_projectors=len(even),
            structurally_affected_old_pairs=len(self.affected),all_unit_transitions_rechecked=self.cold_changed)

    def rows(self,name,first,pairs,orders):
        if name not in self.old_indices:return None
        path=self.previous/f'checked_{self.old_indices[name]:06d}_{first:06d}.json'
        if not path.exists():return None
        result=json.loads(path.read_text())
        if result['checked']!=len(pairs) or any(r['reason']!='resonant support required' for r in result['failures']):return None
        if np.any(pairs>=self.old_n):return None
        key=np.minimum(pairs[:,0],pairs[:,1])*self.old_n+np.maximum(pairs[:,0],pairs[:,1])
        safe=~np.isin(key,self.affected)
        bad=[min(r['pair'])*self.old_n+max(r['pair']) for r in result['failures']]
        if bad:safe&=~np.isin(key,bad)
        if self.cold_changed:safe&=abs(self.states_for_cold[pairs[:,0]]-self.states_for_cold[pairs[:,1]]).sum(1)!=1
        if not np.any(safe):return None
        if self.last_name!=name:
            source=self.archive/'bare_parts'/name
            if sha(source)!=self.old_hashes[name]:raise ValueError('Previous source journal changed')
            with np.load(source) as z:
                if str(z['identity'])!=self.old_identity:raise ValueError('Previous journal identity differs')
                self.part=(z['pairs'].copy(),z['orders'].copy())
            self.last_name=name
        pp,oo=self.part;old_pairs=pp[first:first+len(pairs)];old_orders=oo[first:first+len(pairs)]
        if old_pairs.shape!=pairs.shape or old_orders.shape!=orders.shape:return None
        safe&=np.all(old_pairs==pairs,axis=1)&np.all(old_orders==orders,axis=tuple(range(1,orders.ndim)))
        if not np.any(safe):return None
        return safe,dict(checked=int(safe.sum()),maximum_error_au=result['maximum_error_au'],failures=[],inherited_unchanged_pairs=int(safe.sum()))

    def receipt(self,name,first,pairs,orders):
        found=self.rows(name,first,pairs,orders)
        if found is None or not np.all(found[0]):return None
        return dict(found[1],inherited_unchanged=True)
