"""Admit supplied-field resonant parents beyond an immutable root catalog.

No electronic jobs or frequency/rate adjustments. Existing occupation indices
and Hamiltonian entries survive. Resource guards abort instead of truncating.
"""
import argparse,fcntl,hashlib,json,os,socket,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic,save,sha,result_from_reference
from native_dd_coupling import supplied_dd_coupling,supplied_coupling_batch
from spectator_effective_operator import SpectatorEffectiveOperator
from even_projector_update import even_resonance_numerators
from native_diagonal_remainder import threshold_sensitive_groups,diagonal_threshold_remainder
from verify_cascade_probabilities import reference_columns
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty,_field_value
from matrix_trinity.product_diagonal import ProductDiagonalPolynomial
from matrix_trinity.resonance_completion import select_property_edges,merge_reference_blocks
from matrix_trinity.resonant_support import resonance_replacements,support_candidates,lower_closed_extension,append_reference_states


def reuse_external_screening(source,destination,required_inputs):
    """Reuse immutable external scalar packets only for identical inputs."""
    source=Path(source);destination=Path(destination)
    previous=json.loads((source/'inputs.json').read_text())['files']
    audit=json.loads((source/'external_audit.json').read_text())
    if not audit.get('complete'):raise ValueError('Completed external screening required')
    for path in required_inputs:
        key=str(path.resolve())
        if previous.get(key)!=sha(path):raise ValueError('External screening input differs: '+key)
    packets=sorted((source/'external').glob('part_*.npz'))
    if not packets:raise ValueError('No external screening packets')
    destination.mkdir(parents=True,exist_ok=True)
    fixed={str(path.resolve()):sha(path) for path in (source/'inputs.json',source/'external_audit.json',*packets)}
    for path in packets:
        target=destination/path.name
        if target.exists():
            if sha(target)!=fixed[str(path.resolve())]:raise ValueError('Different external packet already exists')
        else:os.link(path,target)
    return fixed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--requests',type=Path);p.add_argument('--maximum-states',type=int,default=50000)
    p.add_argument('--maximum-harmonic-energy-cm',type=float,default=4500.)
    p.add_argument('--maximum-polyad',type=int,default=10000)
    p.add_argument('--screen-only',action='store_true',help='Audit external contacts without changing the reference or moments')
    p.add_argument('--screening-archive',type=Path,help='Reuse a complete identical-input external screening')
    a=p.parse_args();assert socket.gethostname()==a.compute_host=='oracle.sns.it'
    a.output.mkdir(parents=True,exist_ok=True);started=time.time()
    ownership=(a.output/'writer.lock').open('a')
    fcntl.flock(ownership,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def status(phase,**kw):
        d=dict(host=socket.gethostname(),phase=phase,elapsed_s=time.time()-started,**kw)
        atomic(a.output/'status.json',d);print(json.dumps(d),flush=True)
    import inspect
    inputs=[a.case/'field.npz',a.case/'dipole.npz',a.model/'reference.npz',a.model/'preparation.npz',
            Path(__file__),Path(inspect.getfile(NativeResonantProperty)),Path(inspect.getfile(support_candidates))]
    if a.requests is not None:inputs.append(a.requests)
    if a.screening_archive is not None and a.requests is not None:
        raise ValueError('External screening reuse requires a full support extension')
    fixed={'files':{str(q.resolve()):sha(q) for q in inputs},
           'maximum_states':a.maximum_states,'maximum_harmonic_energy_cm':a.maximum_harmonic_energy_cm,
           'maximum_polyad':a.maximum_polyad,'screen_only':a.screen_only}
    if a.screening_archive is not None:
        reused=reuse_external_screening(a.screening_archive,a.output/'external',
            [q for q in inputs if q!=Path(__file__)])
        fixed['files'].update(reused)
        fixed['screening_archive']=str(a.screening_archive.resolve())
    if (a.output/'inputs.json').exists():assert json.loads((a.output/'inputs.json').read_text())==fixed
    else:atomic(a.output/'inputs.json',fixed)
    if (a.output/'support_validation.json').exists():
        assert json.loads((a.output/'support_validation.json').read_text())['verified'];status('reference-ready');return
    if a.screen_only and a.requests is not None:raise ValueError('A full external audit does not accept selected requests')
    ref=np.load(a.model/'reference.npz');base=ref['states'];w=ref['frequencies_cm'];n0=len(base)
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            from dataclasses import replace
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    modal=_modalize_sonic_field(field)
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    op=SpectatorEffectiveOperator(field,workspace={'modalized':modal},resonance_policy='gdv')
    shifts=op.native.data.shifts[op.resonant_groups].astype(np.int64)
    np.testing.assert_array_equal(shifts,ref['virtual_fermi_shifts'])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,modalized=modal,
        maximum_work=1000000000,moment_cache_bytes=0,field_cache_bytes=128*1024**2,structural_cache_bytes=128*1024**2)
    patterns=resonance_replacements(w,even_window_cm=op.dd_window,cubic_shifts=shifts)
    cache_controls=0
    def evaluate(label,occupations,pairs,kinds):
        nonlocal cache_controls
        directory=a.output/label;directory.mkdir(exist_ok=True);rows=[]
        save(directory/'candidates.npz',states=occupations,pairs=pairs,kinds=np.array(kinds))
        def element(row):
            pair,kind=row;i,j=map(int,pair);left,right=occupations[i],occupations[j]
            if kind=='1-2':
                return float(_field_value(0,left,right-left,provider.data,np.zeros(1,np.int64),1000000000,provider._field_cache()).real)
            return supplied_dd_coupling(op,provider,tuple(left),tuple(right),kind)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for first in range(0,len(pairs),2048):
                packet=pairs[first:first+2048];kk=kinds[first:first+len(packet)];path=directory/f'part_{first:09d}.npz'
                if path.exists():
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z['pairs'],packet);values=z['values'];nums=z['numerators']
                    if a.screening_archive is not None and label=='external' and first==0:
                        take=np.unique(np.linspace(0,len(packet)-1,min(12,len(packet)),dtype=int))
                        actual=np.array([element((packet[k],kk[k])) for k in take])
                        np.testing.assert_allclose(actual,values[take],atol=1e-9,rtol=1e-10)
                        even_take=[k for k in take if kk[k]!='1-2']
                        if even_take:
                            fresh=even_resonance_numerators(provider,occupations,packet[even_take],workers=a.workers,executor=pool)
                            np.testing.assert_allclose(fresh,nums[even_take],atol=1e-9,rtol=1e-10)
                        cache_controls=len(take)
                else:
                    values=supplied_coupling_batch(op,provider,occupations,packet,kk,executor=pool)
                    even=np.array([kind!='1-2' for kind in kk]);nums=np.zeros((len(packet),2),complex)
                    if np.any(even):nums[even]=even_resonance_numerators(provider,occupations,packet[even],workers=a.workers,batch_size=64,executor=pool)
                    save(path,pairs=packet,values=values,numerators=nums)
                even=np.array([kind!='1-2' for kind in kk]);selected=[]
                if np.any(even):selected.extend(select_property_edges(occupations,w,np.column_stack((packet[even],values[even])),nums[even])[0].tolist())
                # Only declared GDV cubic patterns are generated, retaining
                # the Hamiltonian's actual matrix-element zero criterion.
                selected.extend([int(i),int(j),float(v)] for (i,j),v,is_even in zip(packet,values,even) if not is_even and abs(v)>=op.zero)
                rows.extend(selected);status(label,screened=min(first+len(packet),len(pairs)),candidates=len(pairs),selected=len(rows))
        return np.array(rows,float).reshape(-1,3)
    status('preparing-external-support',primary_states=n0)
    requested_pairs=[]
    if a.requests is None:
        tmp,pairs,kinds=support_candidates(base,patterns,external_only=True)
        selected=evaluate('external',tmp,pairs,kinds)
        if a.screen_only:
            save(a.output/'selected_external_edges.npz',states=tmp,edges=selected)
            rows=[];maximum=0.;even_count=cubic_count=0
            wanted={tuple(map(int,pair)) for pair in selected[:,:2]}
            for path in sorted((a.output/'external').glob('part_*.npz')):
                with np.load(path) as z:
                    for (i,j),v,numerators in zip(z['pairs'],z['values'],z['numerators']):
                        if (int(i),int(j)) not in wanted:continue
                        delta=tmp[j]-tmp[i];even=delta.sum()%2==0
                        gap=float(delta@w)
                        coefficient=float(np.max(abs(numerators))/abs(gap)) if even and gap else None
                        if even:
                            even_count+=1
                            if coefficient is not None:maximum=max(maximum,coefficient)
                        else:cubic_count+=1
                        rows.append(dict(indices=[int(i),int(j)],occupations=[tmp[i].tolist(),tmp[j].tolist()],
                            harmonic_gap_cm=gap,coupling_cm=float(v),even_second_order=bool(even),
                            directed_numerators_cm=[[float(x.real),float(x.imag)] for x in numerators],
                            maximum_wave_coefficient=coefficient))
            atomic(a.output/'external_audit.json',dict(complete=True,primary_states=n0,candidates=len(pairs),
                selected_even=even_count,selected_cubic=cubic_count,maximum_even_wave_coefficient=maximum,
                reference_unchanged=True,records=rows,
                scope='All one-step external 1:1, 1:3, 2:2 and declared cubic contacts from every saved occupation; degree-six property contacts require the separate moment guard'))
            for q,digest in fixed['files'].items():assert sha(Path(q))==digest
            status('external-audit-complete',selected_even=even_count,selected_cubic=cubic_count,maximum_even_wave_coefficient=maximum)
            return
        additions=tmp[np.unique(selected[:,:2].astype(int))] if len(selected) else np.empty((0,len(w)),int)
        states=lower_closed_extension(base,additions,maximum_states=a.maximum_states)
        index={tuple(s):i for i,s in enumerate(states)}
        edges=[[index[tuple(tmp[int(i)])],index[tuple(tmp[int(j)])],v] for i,j,v in selected]
    else:
        request=json.loads(a.requests.read_text());requested_pairs=request.get('pairs',[])
        additions=list(request['occupations'])
        for pair in requested_pairs:additions.extend(pair)
        states=lower_closed_extension(base,additions,maximum_states=a.maximum_states);edges=[]
    if np.max(states@w)>a.maximum_harmonic_energy_cm:
        raise MemoryError('Accepted support exceeds energy resource guard; no selected parent was discarded')
    # Complete all newly admitted within-support contacts. Outside neighbours
    # of auxiliary states are admitted on demand by the property support guard.
    tmp,pairs,kinds=support_candidates(states,patterns,sources=range(n0,len(states)))
    inside=np.all(pairs<len(states),axis=1);pairs=pairs[inside];kinds=tuple(k for k,keep in zip(kinds,inside) if keep)
    selected=evaluate('internal',tmp,pairs,kinds);edges.extend(selected.tolist())
    # A property-path request may involve a degree-six even projector with
    # zero Hamiltonian coupling. Its directed numerator, not an assumed
    # quartic stencil, determines whether it must become internal.
    if requested_pairs:
        lookup={tuple(s):i for i,s in enumerate(states)}
        pp=np.asarray([(lookup[tuple(left)],lookup[tuple(right)]) for left,right in requested_pairs],np.int64)
        pp=np.unique(np.sort(pp,axis=1),axis=0)
        values=[]
        for i,j in pp:
            left,right=states[i],states[j];shift=right-left
            if shift.sum()%2 or not 0<abs(shift).sum()<=6:raise ValueError('Requested second-order even contact required')
            degrees=tuple(sorted((int(np.maximum(shift,0).sum()),int(np.maximum(-shift,0).sum()))))
            kind={(1,1):'1-1',(1,3):'1-3',(2,2):'2-2'}.get(degrees)
            if kind is not None:value=complex(supplied_dd_coupling(op,provider,tuple(left),tuple(right),kind))
            else:
                direct=_field_value(1,left,shift,provider.data,np.zeros(1,np.int64),1000000000,provider._field_cache())
                value=direct+op.second_order(tuple(left),tuple(right))
            if abs(value.imag)>1e-6:raise ValueError('Non-real requested Hamiltonian element')
            values.append(float(value.real))
        numerators=even_resonance_numerators(provider,states,pp,workers=a.workers)
        accepted,decisions=select_property_edges(states,w,np.column_stack((pp,values)),numerators)
        if len(accepted)!=len(pp):raise ValueError('Requested partner does not reproduce the declared resonance criterion')
        edges.extend(accepted.tolist())
    # Build the exact quadratic diagonal from archived samples, with the
    # original amplitude-dependent numerical Fermi remainder retained.
    sensitive,threshold=threshold_sensitive_groups(op)
    def remainder(occupations):
        return diagonal_threshold_remainder(np.asarray(occupations,np.int64),sensitive,op.native.data,op.zero,op.denominator_tolerance,op.native._field_cache())
    origin=float(ref['zero_point_cm']-w.sum()/2)
    low=base.sum(1)<=2;samples={tuple(s):float(v) for s,v in zip(base[low],ref['deperturbed_cm'][low]+origin-remainder(base[low]))}
    unit=np.eye(len(w),dtype=int)
    from itertools import combinations
    for s in states[n0:]:
        active=np.flatnonzero(s)
        needed=[tuple(2*unit[i]) for i in active if s[i]>=2]+[tuple(unit[i]+unit[j]) for i,j in combinations(active,2)]
        for t in needed:
            if t not in samples:samples[t]=op.diagonal(t)-float(remainder([t])[0])
    sample_states=np.array(list(samples),int);polynomial=ProductDiagonalPolynomial.from_samples(sample_states,np.array(list(samples.values())))
    old_diagonal=np.array([polynomial.evaluate(s) for s in base])+remainder(base)-origin
    np.testing.assert_allclose(old_diagonal,ref['deperturbed_cm'],atol=1e-7,rtol=1e-12)
    new_diagonal=np.array([polynomial.evaluate(s) for s in states[n0:]])+remainder(states[n0:])-origin
    controls=np.unique(np.linspace(n0,len(states)-1,min(12,len(states)-n0),dtype=int)) if len(states)>n0 else np.empty(0,int)
    actual=np.array([op.diagonal(tuple(states[i]))-origin for i in controls])
    np.testing.assert_allclose(new_diagonal[controls-n0],actual,atol=1e-7,rtol=1e-12)
    extended=append_reference_states(ref,states,new_diagonal)
    edge_map={(int(i),int(j)):float(v) for i,j,v in edges};edges=np.array([[i,j,v] for (i,j),v in sorted(edge_map.items())],float).reshape(-1,3)
    # Guard dense block allocation before diagonalizing.
    parent=np.arange(len(states))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=int(parent[i])
        return i
    def union(i,j):
        x,y=find(i),find(j)
        if x!=y:parent[max(x,y)]=min(x,y)
    for k in range(int(ref['block_count'])):
        ix=ref[f'indices_{k}']
        for i in ix[1:]:union(int(ix[0]),int(i))
    for i,j,v in edges:
        if abs(v)>1e-12:union(int(i),int(j))
    # Retain the original solver's weak fundamental 1:1 chords inside
    # connected polyads. This does not introduce spectator-state chords.
    fundamentals=np.flatnonzero(states.sum(1)==1)
    chords=[]
    for position,i in enumerate(fundamentals):
        for j in fundamentals[position+1:]:
            if find(int(i))!=find(int(j)) or abs((states[i]-states[j])@w)>op.dd_window:continue
            if (int(i),int(j)) in edge_map:continue
            value=supplied_dd_coupling(op,provider,tuple(states[i]),tuple(states[j]),'1-1')
            if abs(value)>=op.zero:chords.append([int(i),int(j),float(value)])
    if chords:edges=np.r_[edges,np.asarray(chords,float)]
    size=np.bincount([find(i) for i in range(len(states))]);maximum=int(size.max())
    if maximum>a.maximum_polyad:raise MemoryError('Selected block exceeds resource guard; no resonance was discarded')
    status('diagonalizing-extended-support',states=len(states),largest_polyad=maximum)
    with threadpool_limits(limits=min(16,a.workers)):updated,report,_=merge_reference_blocks(extended,edges)
    old_pairs=ref['explicit_resonance_pairs'] if 'explicit_resonance_pairs' in ref else np.empty((0,2),int)
    updated['explicit_resonance_pairs']=np.unique(np.r_[old_pairs,edges[:,:2].astype(int)],axis=0)
    identity=hashlib.sha256(str(ref['identity']).encode()+states.tobytes()+edges.tobytes()).hexdigest();updated['identity']=np.array(identity)
    cols=reference_columns(updated);old_cols=reference_columns(ref);carrier=np.flatnonzero((w>=2800)&(w<=3400));lookup={tuple(s):i for i,s in enumerate(states)}
    rows=[lookup[tuple(unit[i])] for i in carrier];weights=np.sum(d1[:,carrier]**2,axis=0)
    if not len(rows):raise ValueError('Declared C-H preparation has no carriers')
    initial=np.asarray(abs(cols[rows,:]).power(2).T@weights).ravel();initial/=initial.sum()
    previous=np.asarray(abs(old_cols[rows,:]).power(2).T@weights).ravel();previous/=previous.sum()
    with np.load(a.model/'preparation.npz') as z:
        np.testing.assert_allclose(previous,z['initial_population'],atol=1e-13,rtol=1e-10);bins=z['frequency_edges_cm']
    out=a.output/'model';out.mkdir(exist_ok=True);save(out/'reference.npz',**updated)
    save(out/'preparation.npz',identity=identity,initial_population=initial,frequency_edges_cm=bins,energies_cm=updated['energies_cm'])
    save(a.output/'added_edges.npz',edges=edges,states=states)
    atomic(a.output/'support_validation.json',dict(verified=True,primary_states=n0,states=len(states),new_states=len(states)-n0,
        original_indices_preserved=True,maximum_quanta=int(states.sum(1).max()),maximum_harmonic_energy_cm=float(np.max(states@w)),
        largest_polyad=maximum,diagonal_controls=len(controls),maximum_diagonal_control_error_cm=float(np.max(abs(actual-new_diagonal[controls-n0]),initial=0)),
        mean_preparation_energy_cm=float(initial@updated['energies_cm']),reference_identity=identity,
        first_order_partition_unchanged=True,subsequent_virtual_support_guard_required=True,
        reused_screening_fresh_controls=cache_controls,**report))
    status('reference-ready',states=len(states),added_states=len(states)-n0)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
