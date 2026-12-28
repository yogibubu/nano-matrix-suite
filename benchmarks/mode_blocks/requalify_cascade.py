"""Requalify an archived finite cascade after a virtual-projector correction.

Inputs remain immutable. Outputs have a new identity and resumable journals.
Run numerical work on an explicitly verified compute host only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import fcntl
import hashlib
import json
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from verify_cascade_probabilities import reference_columns
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field, _resonance_kind
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty, _internal
from matrix_trinity.reduced_resonant_transitions import _gf2_reduce
from matrix_trinity.resonance_completion import (
    missing_one_three_candidates, missing_two_two_candidates,
    missing_one_one_candidates,
    degenerate_quartic_candidates, select_property_edges, merge_reference_blocks)
from spectator_effective_operator import SpectatorEffectiveOperator
from native_dd_coupling import supplied_dd_coupling
from even_projector_update import even_resonance_numerators
from refresh_property_journal import refresh_property_journal


def atomic(path, value):
    tmp = path.with_name(path.stem + '.pending.json')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def save(path, **values):
    tmp = path.with_name(path.stem + '.pending.npz')
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def result_from_reference(ref):
    states = ref['states']
    from property_reference_mask import cached_contacts
    contacts=cached_contacts(ref)
    if contacts is None:
        blocks=tuple(dict(indices=ref[f'indices_{k}'],hamiltonian_cm=ref[f'h_{k}']) for k in range(int(ref['block_count'])))
        contacts=ref['explicit_resonance_pairs'] if 'explicit_resonance_pairs' in ref else np.empty((0,2),np.int64)
    else:
        # The certified contact list already contains every direct nonzero
        # Hamiltonian edge and every explicit projector, including zero edges.
        blocks=()
    occupations=tuple(map(tuple,states))
    result = SimpleNamespace(states=occupations, frequencies_cm=ref['frequencies_cm'],blocks=blocks,
        direct_resonance_states=tuple((occupations[i],occupations[j]) for i,j in contacts))
    if 'virtual_fermi_shifts' in ref:
        result.virtual_fermi_shifts = ref['virtual_fermi_shifts']
        result.virtual_fermi_zero_cm = float(ref['virtual_fermi_zero_cm'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'model', 'archive', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--compute-host', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--target', type=float, default=.01)
    parser.add_argument('--modal-transport', action='store_true')
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--archive-ready', type=Path,
                        help='Wait for this transfer receipt before reading the saved journal')
    parser.add_argument('--screening-archive',type=Path,
                        help='Reuse qualified scalar DD elements and numerators from the same field and cubic partition')
    a = parser.parse_args()
    if socket.gethostname() != a.compute_host or a.compute_host not in {'oracle.sns.it'}:
        raise RuntimeError('Verified Oracle compute host required')
    if not 0 < a.target < 1 or a.workers < 1:
        raise ValueError('Positive worker count and fractional target required')
    a.output.mkdir(parents=True, exist_ok=True)
    lock = (a.output/'owner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    status = dict(host=socket.gethostname(), pid=__import__('os').getpid(), target=a.target)

    last_log = [None, 0.]
    def update(phase, **values):
        status.update(values)
        status.update(phase=phase, elapsed_s=time.time()-started)
        atomic(a.output/'status.json', status)
        if phase != last_log[0] or time.time()-last_log[1] > 60:
            print(json.dumps(status), flush=True)
            last_log[:] = [phase, time.time()]

    try:
        paths = [a.case/'field.npz', a.case/'dipole.npz', a.model/'reference.npz', a.model/'preparation.npz']
        import matrix_trinity.native_resonant_property as native_module
        import matrix_trinity.resonance_completion as completion_module
        paths += [Path(__file__),Path(native_module.__file__),Path(completion_module.__file__)]
        fixed = {str(p.resolve()): sha(p) for p in paths}
        receipt = a.output/'inputs.json'
        if receipt.exists():
            assert json.loads(receipt.read_text()) == fixed
        else:
            atomic(receipt, fixed)
        ref = np.load(a.model/'reference.npz'); states = ref['states']; freq = ref['frequencies_cm']
        field = load_field(a.case); modal = _modalize_sonic_field(field)
        with np.load(a.case/'field.npz') as z:
            if 'quartic_coverage' in z and str(z['quartic_coverage']) != field.quartic_coverage:
                from dataclasses import replace
                field=replace(field,quartic_coverage=str(z['quartic_coverage']))
        np.testing.assert_allclose(modal[0], freq, atol=1e-8, rtol=1e-10)
        with np.load(a.case/'dipole.npz') as z:
            d1, d2, d3 = (z[k] for k in ('D1', 'D2', 'D3_repeated_model'))
        preparation_d1 = d1.copy()
        if a.modal_transport:
            from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
            gamma = np.sqrt(modal[0]*CM_PER_HARTREE)/HESSIAN_EIGENVALUE_TO_CM
            t = modal[1]/gamma[None, :]
            d1 = np.einsum('ai,ij->aj', d1, t)
            d2 = np.einsum('aij,ik,jl->akl', d2, t, t, optimize=True)
            d3 = np.einsum('aijk,il,jm,kn->almn', d3, t, t, t, optimize=True)
        prop = SonicPropertyDerivatives(np.r_[d1,d1], np.r_[d2,np.zeros_like(d2)], np.r_[d3,np.zeros_like(d3)])
        operator = SpectatorEffectiveOperator(field, workspace={'modalized':modal}, resonance_policy='gdv')
        shifts = operator.native.data.shifts[operator.resonant_groups].astype(np.int64)
        original = result_from_reference(ref); partitioned = copy(original)
        partitioned.virtual_fermi_shifts = shifts; partitioned.virtual_fermi_zero_cm = operator.zero
        controls = dict(maximum_work=1000000000, moment_cache_bytes=0,
                        field_cache_bytes=128*1024**2, structural_cache_bytes=128*1024**2)
        update('preparing-partition', states=len(states), virtual_fermi_shifts=len(shifts))
        provider = NativeResonantProperty.from_gvpt2(partitioned, field, prop, modalized=modal, **controls)
        model = a.output/'model'; model.mkdir(exist_ok=True)
        if not (model/'reference.npz').exists():
            checkpoint = a.output/'candidate_pairs.npz'
            if checkpoint.exists():
                with np.load(checkpoint) as z: pairs = z['pairs']
            else:
                update('enumerating-even-candidates')
                pairs = np.unique(np.concatenate((
                    missing_one_three_candidates(states, freq, window_cm=100.,four_distinct_only=False),
                    missing_one_one_candidates(states,freq,window_cm=100.),
                    missing_two_two_candidates(states, freq, window_cm=100., four_distinct_only=False),
                    degenerate_quartic_candidates(states, freq, tolerance_cm=.1, quartic_only=False))), axis=0)
                labels = [_gf2_reduce(int.from_bytes(row.tobytes(),'little'), provider.h_symmetry_basis)
                          for row in np.packbits(states&1, axis=1, bitorder='little')]
                pairs = np.array([(i,j) for i,j in pairs if labels[i] == labels[j]
                    and not _internal(states[i], states[j]-states[i], provider.data)], np.int64).reshape(-1,2)
                save(checkpoint, pairs=pairs)
            packet_dir = a.output/'screening'; packet_dir.mkdir(exist_ok=True)
            edges = []; numerators = []
            def coupling(pair):
                i,j = pair; left,right = tuple(states[i]),tuple(states[j]); kind = _resonance_kind(left,right)
                return supplied_dd_coupling(operator, provider, left, right, kind) if kind in {'1-1','2-2','1-3'} else 0.
            cached_keys=np.empty(0,np.int64)
            if a.screening_archive is not None:
                previous=json.loads((a.screening_archive/'inputs.json').read_text())
                assert previous[str((a.case/'field.npz').resolve())]==fixed[str((a.case/'field.npz').resolve())]
                with np.load(a.screening_archive/'model/reference.npz') as z:
                    np.testing.assert_array_equal(z['states'],states)
                    np.testing.assert_allclose(z['frequencies_cm'],freq,atol=1e-12,rtol=1e-12)
                    np.testing.assert_array_equal(z['virtual_fermi_shifts'],shifts)
                    assert float(z['virtual_fermi_zero_cm'])==operator.zero
                cached_pairs=[];cached_values=[];cached_nums=[]
                for path in sorted((a.screening_archive/'screening').glob('part_*.npz')):
                    with np.load(path) as z:
                        cached_pairs.append(np.asarray(z['pairs'],np.int64));cached_values.append(z['values']);cached_nums.append(z['numerators'])
                if cached_pairs:
                    cached_pairs=np.concatenate(cached_pairs);cached_values=np.concatenate(cached_values);cached_nums=np.concatenate(cached_nums)
                    cached_keys=cached_pairs[:,0]*len(states)+cached_pairs[:,1];sorting=np.argsort(cached_keys)
                    cached_keys=cached_keys[sorting];cached_pairs=cached_pairs[sorting]
                    cached_values=cached_values[sorting];cached_nums=cached_nums[sorting]
                    if len(np.unique(cached_keys))!=len(cached_keys):raise ValueError('Repeated scalar screening entry')
                    sample=np.unique(np.linspace(0,len(cached_keys)-1,min(8,len(cached_keys)),dtype=int))
                    actual=even_resonance_numerators(provider,states,cached_pairs[sample],workers=a.workers)
                    np.testing.assert_allclose(actual,cached_nums[sample],atol=2e-9,rtol=2e-9)
                    np.testing.assert_allclose([coupling(p) for p in cached_pairs[sample]],cached_values[sample],atol=2e-9,rtol=2e-9)
                    atomic(a.output/'screening_reuse.json',dict(verified=True,entries=len(cached_keys),fresh_controls=len(sample),
                        scope='Unchanged field, occupation catalog and cubic partition; even projectors do not change these scalars'))
            with ThreadPoolExecutor(max_workers=a.workers) as screening_pool:
                for first in range(0,len(pairs),2048):
                    packet = pairs[first:first+2048]; path = packet_dir/f'part_{first:09d}.npz'
                    if path.exists():
                        with np.load(path) as z:
                            np.testing.assert_array_equal(z['pairs'],packet); values=z['values']; nums=z['numerators']
                    else:
                        keys=packet[:,0]*len(states)+packet[:,1];indices=np.searchsorted(cached_keys,keys)
                        known=indices<len(cached_keys)
                        if len(cached_keys):known[known]=cached_keys[indices[known]]==keys[known]
                        nums=np.empty((len(packet),2),complex);values=np.empty(len(packet))
                        if np.any(known):
                            nums[known]=cached_nums[indices[known]];values[known]=cached_values[indices[known]]
                        missing=packet[~known]
                        if len(missing):
                            nums[~known]=even_resonance_numerators(provider,states,missing,workers=a.workers, batch_size=64, executor=screening_pool)
                            coupling(missing[0])  # compile signatures before threads
                            values[~known]=list(screening_pool.map(coupling,missing))
                        save(path,pairs=packet,values=values,numerators=nums)
                    edges.append(np.column_stack((packet,values)));numerators.append(nums)
                    update('screening-even-candidates', screened=min(first+len(packet),len(pairs)), candidates=len(pairs))
            all_edges=np.concatenate(edges) if edges else np.empty((0,3))
            all_nums=np.concatenate(numerators) if numerators else np.empty((0,2))
            selected, decisions=select_property_edges(states,freq,all_edges,all_nums)
            save(a.output/'selected_edges.npz',edges=selected,numerators=all_nums,pairs=pairs)
            update('updating-reference', selected_even_edges=len(selected))
            with threadpool_limits(limits=min(16,a.workers)):
                updated, report, accepted=merge_reference_blocks(ref,selected)
            policy=dict(profile='vp2td-intensity-v1',search_window_cm=100.,nearby_even_window_cm=.1,
                        virtual_fermi_profile='gdv',virtual_fermi_zero_cm=operator.zero,
                        even_candidate_kinds=['1-1','1-3','2-2'],repeated_indices=True)
            identity=hashlib.sha256((str(ref['identity'])+json.dumps(policy,sort_keys=True)).encode()
                                    +selected.tobytes()+shifts.tobytes()).hexdigest()
            updated.update(identity=np.array(identity),virtual_fermi_shifts=shifts,
                           virtual_fermi_zero_cm=np.array(operator.zero))
            old_pairs=ref['explicit_resonance_pairs'] if 'explicit_resonance_pairs' in ref else np.empty((0,2),np.int64)
            updated['explicit_resonance_pairs']=np.unique(np.r_[old_pairs,selected[:,:2].astype(np.int64)],axis=0)
            # Verify and retain the same physical incoherent C-H preparation.
            old_columns=reference_columns(ref); new_columns=reference_columns(updated)
            carrier=np.flatnonzero((freq>=2800)&(freq<=3400));lookup={tuple(s):i for i,s in enumerate(states)}
            rows=[lookup[tuple(np.eye(len(freq),dtype=int)[i])] for i in carrier]
            weights=np.sum(preparation_d1[:,carrier]**2,axis=0)
            old_initial=np.asarray(abs(old_columns[rows,:]).power(2).T@weights).ravel();old_initial/=old_initial.sum()
            with np.load(a.model/'preparation.npz') as z:
                np.testing.assert_allclose(old_initial,z['initial_population'],atol=1e-13,rtol=1e-10)
                bins=z['frequency_edges_cm']
            initial=np.asarray(abs(new_columns[rows,:]).power(2).T@weights).ravel();initial/=initial.sum()
            save(model/'preparation.npz',identity=identity,initial_population=initial,frequency_edges_cm=bins,energies_cm=updated['energies_cm'])
            save(model/'reference.npz',**updated)
            atomic(a.output/'reference_validation.json',dict(verified=True,policy=policy,**report))
        if a.reference_only:
            update('reference-ready');return
        while a.archive_ready is not None and not a.archive_ready.exists():
            update('waiting-for-complete-archive-transfer')
            time.sleep(10)
        new_ref=np.load(model/'reference.npz');identity=str(new_ref['identity'])
        new_result=result_from_reference(new_ref)
        source_provider=provider
        provider=NativeResonantProperty.from_gvpt2(new_result,field,prop,modalized=modal,**controls)
        run=a.output/'cascade';run.mkdir(exist_ok=True)
        if not (a.output/'refresh_validation.json').exists():
            if (a.archive/'bare_parts').exists():
                same_fermi=('virtual_fermi_shifts' in ref and
                    np.array_equal(ref['virtual_fermi_shifts'],shifts) and
                    float(ref['virtual_fermi_zero_cm'])==operator.zero)
                if same_fermi:
                    from refresh_even_property_journal import refresh_even_property_journal
                    with np.load(a.output/'selected_edges.npz') as z:added=z['edges'][:,:2].astype(np.int64)
                    report=refresh_even_property_journal(source_provider,provider,states,added,prop.first,
                        a.archive/'bare_parts',run/'bare_parts',str(ref['identity']),identity,
                        workers=a.workers,progress=lambda data:update(data.pop('phase'),**data))
                else:
                    report=refresh_property_journal(provider,states,a.archive/'bare_parts',run/'bare_parts',
                        str(ref['identity']),identity,workers=a.workers,
                        progress=lambda data:update(data.pop('phase'),**data))
            else:
                # Older archives retain summed amplitudes rather than orders.
                # Verify their gauge with the old operator, then reevaluate
                # their existing pair inventory under the new partition.
                from extend_cached_cascade import native_pair_batches
                packed=a.archive/'bare_properties.npz'
                with np.load(packed) as z:
                    assert str(z['identity'])==str(ref['identity'])
                    pairs=np.asarray(z['pairs'],np.int64);amplitudes=z['amplitudes_au']
                before=sha(packed)
                sample=np.unique(np.r_[np.linspace(0,len(pairs)-1,min(16,len(pairs)),dtype=int),
                    np.argsort(np.linalg.norm(amplitudes,axis=1))[-16:]])
                old_provider=NativeResonantProperty.from_gvpt2(original,field,prop,modalized=modal,**controls)
                actual=old_provider.moments(states[pairs[sample,0]],states[pairs[sample,1]]).sum(1)
                np.testing.assert_allclose(actual,amplitudes[sample],atol=2e-8,rtol=2e-8)
                journal=run/'bare_parts';journal.mkdir(exist_ok=True)
                size=len(states);keys=pairs[:,0]*size+pairs[:,1]
                if len(np.unique(keys))!=len(keys):raise ValueError('Repeated packed amplitude pair')
                ordering=np.argsort(keys);sorted_keys=keys[ordering];done=np.zeros(len(keys),bool);number=0
                for path in sorted(journal.glob('part_*.npz')):
                    if '.pending' in path.name:continue
                    with np.load(path) as z:
                        assert str(z['identity'])==identity
                        k=z['pairs'].astype(np.int64);pk=k[:,0]*size+k[:,1];ix=np.searchsorted(sorted_keys,pk)
                        np.testing.assert_array_equal(sorted_keys[ix],pk);done[ordering[ix]]=True
                    number=max(number,int(path.stem.split('_')[-1])+1)
                with ThreadPoolExecutor(max_workers=a.workers) as pool:
                    for first in range(0,len(pairs),65536):
                        needed=pairs[first:first+65536][~done[first:first+65536]]
                        for packet,orders in native_pair_batches(provider,states,needed,pool,a.workers,completion_order=True):
                            if not np.all(np.isfinite(orders)):raise ValueError('Nonfinite refreshed moment')
                            save(journal/f'part_{number:08d}.npz',identity=identity,pairs=packet,orders=orders);number+=1
                        done[first:first+65536]=True
                        update('refreshing-packed-amplitudes',pairs=int(done.sum()),unique_pairs=len(pairs))
                assert sha(packed)==before
                report=dict(verified=True,pairs=len(pairs),old_archive_preserved=True,
                            old_archive_sha256=before,old_gauge_controls=len(sample),reference_identity=identity)
            atomic(a.output/'refresh_validation.json',report)
        import run_sparse_cascade as acquisition
        import verify_sparse_cascade as verification
        # Tensor parity is inferred from the actual packed operator, including
        # all supplied terms. No assumed point-group characters are used.
        labels=[_gf2_reduce(int.from_bytes(row.tobytes(),'little'),provider.h_symmetry_basis)
                for row in np.packbits(states&1,axis=1,bitorder='little')]
        labels=list(zip(labels,np.minimum(states.sum(1),2).tolist()))
        unique=sorted(set(labels));lookup={v:i for i,v in enumerate(unique)}
        sectors=np.array([lookup[v] for v in labels],np.int32)
        allowed=np.array([[(x[0]^y[0] in provider.allowed_property_cosets) or {x[1],y[1]}=={0,1}
                          for y in unique] for x in unique])
        def symmetry(*unused):
            return sectors,allowed,dict(rule='Exact parity quotient of supplied tensors',full_resonance_masks_checked=True)
        acquisition.symmetry_sectors=verification.symmetry_sectors=symmetry
        class FixedProvider:
            @staticmethod
            def from_gvpt2(*unused,**kw):return provider
        acquisition.NativeResonantProperty=FixedProvider
        from cascade_pair_inventory import SparsePairCoverage
        from cascade_degree_coverage import pt2_d3_selection
        from cascade_moment_index import SparseMomentIndex, PreparedCascadeProjection
        finite=SparsePairCoverage(sectors,allowed,pt2_d3_selection(states));index=SparseMomentIndex(len(states))
        for path in sorted((run/'bare_parts').glob('part_*.npz')):
            with np.load(path) as z:
                assert str(z['identity'])==identity
                finite.add(z['pairs']);index.add(z['pairs'],z['orders'])
        index.compact();columns=reference_columns(new_ref);energies=new_ref['energies_cm']
        projection=PreparedCascadeProjection(columns,energies);restored=0
        source_ids=[]
        for path in sorted(a.archive.glob('source_*.npz')):
            with np.load(path) as z:source_ids.append(int(z['source']))
        if (a.archive/'acquired_rates.npz').exists():
            with np.load(a.archive/'acquired_rates.npz') as z:
                assert str(z['identity'])==str(ref['identity'])
                source_ids.extend(map(int,z['sources']))
        for source in sorted(set(source_ids)):
            path=Path(f'source_{source:06d}.npz')
            target=run/path.name
            if target.exists():continue
            ids=columns[:,source].indices;targets=projection.targets(source)
            if not finite.complete(targets,ids):continue
            lower,rates=acquisition.projected_rates(source,columns,energies,{},finite,index,projection)
            save(target,identity=identity,source=source,lower=lower,rates=rates);restored+=1
        update('sources-reprojected',reprojected_sources=restored)
        del finite,index,projection
        common=['--case',str(a.case),'--model',str(model),'--output',str(run)]
        session={};stage=0;budget=150000
        while True:
            for path,digest in fixed.items():assert sha(Path(path))==digest
            update('acquiring-corrected-probabilities',stage=stage)
            sys.argv=['run_sparse_cascade.py',*common,'--workers',str(a.workers),'--maximum-new-pairs',str(budget),
                      '--target',str(a.target),'--maximum-seconds','900']
            acquisition.main(session=session)
            sys.argv=['verify_sparse_cascade.py',*common]
            verification.main()
            report=json.loads((run/'verification.json').read_text())
            q=report['unresolved_probability'];r=[v['unresolved_energy_fraction'] for v in report['summary']]
            update('verified-checkpoint',unresolved_probability=q,unresolved_energy_fraction=r)
            if max(q)<a.target and max(r)<a.target:
                sys.argv=['verify_sparse_cascade.py',*common,'--full-replay'];verification.main()
                final=json.loads((run/'verification.json').read_text())
                assert max(final['unresolved_probability'])<a.target
                assert max(v['unresolved_energy_fraction'] for v in final['summary'])<a.target
                update('complete',verified=True);break
            budget=min(budget*2,len(states)*(len(states)+1)//2);stage+=1
    except Exception as error:
        update('failed',reason=str(error));raise


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
