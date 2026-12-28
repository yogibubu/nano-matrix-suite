"""Only unchanged passing chunks outside new projector dependencies are reused."""
from collections import namedtuple
from types import SimpleNamespace
import json
import numpy as np
import pytest
from requalify_cascade import sha
from property_reference_mask import prepare_mask
from reuse_even_audit import EvenAuditReuse


def setup(tmp_path,contact=(4,6),first_pair=(0,1),mixed=False):
    states=np.array([[0,0],[1,0],[0,1],[2,0],[1,1],[3,0],[4,0]])
    old=tmp_path/'old';new=tmp_path/'new';archive=tmp_path/'archive';audit=tmp_path/'audit'
    for p in (old,new,archive/'bare_parts',audit):p.mkdir(parents=True)
    for folder,identity,edges in ((old,'old',[]),(new,'new',[contact])):
        np.savez(folder/'reference.npz',states=states,identity=identity,block_count=0,frequencies_cm=[1000.,3000.],
            virtual_fermi_shifts=np.empty((0,2),int),virtual_fermi_zero_cm=.01,explicit_resonance_pairs=np.array(edges,int).reshape(-1,2))
        prepare_mask(folder)
    parts=[[first_pair],[(4,5)],[(0,2)],[(0,3)]]
    if mixed:parts[0].append((4,5))
    files={str(old/'reference.npz'):sha(old/'reference.npz')}
    for k,pp in enumerate(parts):
        path=archive/f'bare_parts/part_{k:08d}.npz';np.savez(path,identity='old',pairs=pp,orders=np.zeros((len(pp),3,1)))
        files[str(path)]=sha(path)
        failures=[dict(reason='resonant support required',pair=list(pp[0]))] if k==2 else []
        (audit/f'checked_{k:06d}_000000.json').write_text(json.dumps(dict(checked=len(pp),maximum_error_au=0.,failures=failures)))
    for name in ('field.npz','dipole.npz','native_resonant_property.py'):
        path=tmp_path/name;path.write_bytes(name.encode());files[str(path)]=sha(path)
    controls=dict(samples=0,support_wave_limit=.3,absolute_tolerance_au=2e-10,relative_tolerance=2e-10)
    old_context=dict(controls,files=files);(audit/'inputs.json').write_text(json.dumps(old_context))
    current=dict(controls,files=dict(files));current['files'].pop(str(old/'reference.npz'));current['files'][str(new/'reference.npz')]=sha(new/'reference.npz')
    Data=namedtuple('MaskData','mask_states mask_hashes mask_offsets mask_targets')
    data=Data(np.empty((0,2),int),np.empty(0,np.uint64),np.array([0]),np.empty((0,2),int))
    reuse=EvenAuditReuse(audit,old,archive,new,current,states,SimpleNamespace(data=data),np.ones((1,2)))
    return reuse,states,archive,current,old,new,audit


def test_passed_unchanged_chunk_is_reused_but_affected_failed_or_changed_is_fresh(tmp_path):
    reuse,*_=setup(tmp_path);zero=np.zeros((1,3,1))
    assert reuse.receipt('part_00000000.npz',0,np.array([[0,1]]),zero)['inherited_unchanged']
    assert reuse.receipt('part_00000001.npz',0,np.array([[4,5]]),zero) is None
    assert reuse.receipt('part_00000002.npz',0,np.array([[0,2]]),zero) is None
    assert reuse.receipt('part_00000003.npz',0,np.array([[0,3]]),zero+.1) is None


def test_translated_cold_remainders_are_always_rechecked_when_fundamental_mask_changes(tmp_path):
    reuse,*_=setup(tmp_path,contact=(1,5),first_pair=(5,6))
    assert reuse.cold_changed
    assert reuse.receipt('part_00000000.npz',0,np.array([[5,6]]),np.zeros((1,3,1))) is None


def test_changed_primitive_input_cannot_inherit(tmp_path):
    reuse,states,archive,context,old,new,audit=setup(tmp_path)
    context['files'][str(tmp_path/'field.npz')]='different'
    with pytest.raises(ValueError,match='Primitive fields'):
        EvenAuditReuse(audit,old,archive,new,context,states,SimpleNamespace(data=None),np.ones((1,2)))


def test_previous_source_bytes_are_validated_before_reuse(tmp_path):
    reuse,states,archive,*_=setup(tmp_path)
    (archive/'bare_parts/part_00000000.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='journal changed'):
        reuse.receipt('part_00000000.npz',0,np.array([[0,1]]),np.zeros((1,3,1)))


def test_mixed_chunk_reuses_passing_rows_and_rechecks_only_affected_rows(tmp_path):
    reuse,*_=setup(tmp_path,mixed=True)
    safe,result=reuse.rows('part_00000000.npz',0,np.array([[0,1],[4,5]]),np.zeros((2,3,1)))
    np.testing.assert_array_equal(safe,[True,False]);assert result['checked']==1


def test_projector_locality_and_inherited_rows_match_fresh_metric_contractions(tmp_path):
    from tests.test_trinity_reduced_transition_polynomials import _case
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    rng,tensors,_,raw=_case(2,True)
    w,*force=tensors;force=[v*.01 for v in force];states=np.array(raw.states);lookup={tuple(s):i for i,s in enumerate(states)}
    change=(lookup[1,1],lookup[3,1]);old=tmp_path/'old';new=tmp_path/'new';archive=tmp_path/'archive';audit=tmp_path/'audit'
    for p in (old,new,archive/'bare_parts',audit):p.mkdir(parents=True)
    arrays=tuple(rng.normal(size=(2,)+(2,)*rank) for rank in (1,2,3))
    masks={tuple(s):frozenset((tuple(s),)) for s in states};extended=masks.copy();a,b=map(tuple,states[list(change)])
    extended[a]=frozenset((a,b));extended[b]=frozenset((a,b))
    before=NativeResonantProperty(PairReducedField(w,*force,masks),*arrays,support_wave_limit=.3,moment_cache_bytes=0)
    after=NativeResonantProperty(PairReducedField(w,*force,extended),*arrays,support_wave_limit=.3,moment_cache_bytes=0)
    pairs=np.column_stack(np.triu_indices(len(states)))
    previous=before.moments(states[pairs[:,0]],states[pairs[:,1]]);fresh=after.moments(states[pairs[:,0]],states[pairs[:,1]])
    for folder,identity,edges in ((old,'old',[]),(new,'new',[change])):
        np.savez(folder/'reference.npz',states=states,identity=identity,block_count=0,frequencies_cm=w,
            virtual_fermi_shifts=np.empty((0,2),int),virtual_fermi_zero_cm=.01,explicit_resonance_pairs=np.array(edges,int).reshape(-1,2))
        prepare_mask(folder)
    part=archive/'bare_parts/part_00000000.npz';np.savez(part,identity='old',pairs=pairs,orders=previous)
    fields=tmp_path/'field.npz';np.savez(fields,w=w,f3=force[0],f4=force[1],g1=force[2],g2=force[3])
    controls=dict(samples=0,support_wave_limit=.3,absolute_tolerance_au=2e-10,relative_tolerance=2e-10)
    context=dict(controls,files={str(old/'reference.npz'):sha(old/'reference.npz'),str(part):sha(part),str(fields):sha(fields)})
    (audit/'inputs.json').write_text(json.dumps(context));(audit/'checked_000000_000000.json').write_text(json.dumps(dict(checked=len(pairs),maximum_error_au=0.,failures=[])))
    current=dict(controls,files=dict(context['files']));current['files'].pop(str(old/'reference.npz'));current['files'][str(new/'reference.npz')]=sha(new/'reference.npz')
    reuse=EvenAuditReuse(audit,old,archive,new,current,states,after,arrays[0])
    keys=pairs[:,0]*len(states)+pairs[:,1];outside=~np.isin(keys,reuse.affected)
    np.testing.assert_allclose(previous[outside],fresh[outside],atol=2e-12,rtol=2e-12)
    assert np.max(abs(previous-fresh))>1e-12
    safe,report=reuse.rows(part.name,0,pairs,fresh)
    assert int(safe.sum())>len(pairs)//2 and int((~safe).sum())>0
    np.testing.assert_array_equal(previous[safe],fresh[safe])
