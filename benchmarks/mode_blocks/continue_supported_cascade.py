"""Resume guarded cascade probabilities from qualified updated moment orders.

Old columns are reprojected only when their complete new bare support is known.
Every accepted fresh moment uses the supplied field and a virtual-support guard.
"""
import argparse,fcntl,json,os,socket,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare_cascade_case import load_field
from requalify_cascade import atomic,save,sha,result_from_reference
from verify_cascade_probabilities import reference_columns
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import _gf2_reduce


def reproject_saved_columns(ref, old, archive, journal, output, sectors, allowed, coefficient_norm_tolerance=0.):
    """Restore old columns only if at least one still needs reprojection."""
    source_ids = set()
    for path in sorted(archive.glob('source_*.npz')):
        with np.load(path) as z:
            if str(z['identity']) != str(old['identity']):
                raise ValueError('Old source identity mismatch')
            source_ids.add(int(z['source']))
    pending = [source for source in sorted(source_ids)
               if not (output/f'source_{source:06d}.npz').exists()]
    if not pending:
        return 0
    from cascade_pair_inventory import SparsePairCoverage, restore_pair_coverage
    from cascade_degree_coverage import pt2_d3_selection
    from cascade_moment_index import SparseMomentIndex, PreparedCascadeProjection
    import run_sparse_cascade as acquisition
    states = ref['states']; identity = str(ref['identity'])
    finite = SparsePairCoverage(sectors, allowed, pt2_d3_selection(states))
    index = SparseMomentIndex(len(states))
    def batches():
        for path in sorted(journal.glob('part_*.npz')):
            if '.pending' in path.name:
                continue
            with np.load(path) as z:
                if str(z['identity']) != identity:
                    raise ValueError('Moment identity mismatch')
                pairs = z['pairs']; index.add(pairs, z['orders'])
                yield pairs
    restore_pair_coverage(None, finite, batches())
    index.compact(); columns = reference_columns(ref,coefficient_norm_tolerance); energies = ref['energies_cm']
    projection = PreparedCascadeProjection(columns, energies)
    restored = 0
    for source in pending:
        ids = columns[:, source].indices; targets = projection.targets(source)
        if not finite.complete(targets, ids):
            continue
        lower, rates = acquisition.projected_rates(
            source, columns, energies, {}, finite, index, projection)
        save(output/f'source_{source:06d}.npz', identity=identity,
             source=source, lower=lower, rates=rates)
        restored += 1
    return restored


def _main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','old-model','model','archive','moments','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--compute-host',required=True);p.add_argument('--workers',type=int,default=16)
    p.add_argument('--previous-audit',type=Path)
    p.add_argument('--coefficient-norm-tolerance',type=float,default=0.)
    p.add_argument('--target',type=float,default=.005)
    p.add_argument('--maximum-new-pairs',type=int,default=150000)
    p.add_argument('--maximum-stages',type=int,default=100)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    if not 0<a.target<1 or min(a.workers,a.maximum_new_pairs,a.maximum_stages)<1:
        raise ValueError('Positive resources and a fractional acquisition target required')
    a.output.mkdir(parents=True,exist_ok=True)
    lock=(a.output/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.time()
    def status(phase,**kw):
        r=dict(phase=phase,elapsed_s=time.time()-started,**kw)
        atomic(a.output/'status.json',r);print(json.dumps(r),flush=True)
    from coefficient_support_configuration import configure_support
    support_settings=configure_support(a.output,a.coefficient_norm_tolerance)
    fixed={str(q.resolve()):sha(q) for q in (support_settings,a.case/'field.npz',a.case/'dipole.npz',a.model/'reference.npz',
        a.model/'preparation.npz',a.old_model/'reference.npz',a.moments/'refresh_validation.json',Path(__file__))}
    if (a.output/'inputs.json').exists():assert json.loads((a.output/'inputs.json').read_text())==fixed
    else:atomic(a.output/'inputs.json',fixed)
    ref=np.load(a.model/'reference.npz');old=np.load(a.old_model/'reference.npz');states=ref['states'];identity=str(ref['identity'])
    np.testing.assert_array_equal(states[:len(old['states'])],old['states'])
    receipt=json.loads((a.moments/'refresh_validation.json').read_text())
    if not receipt['verified'] or receipt['reference_identity']!=identity:raise ValueError('Unqualified moment migration')
    journal=a.output/'bare_parts';journal.mkdir(exist_ok=True)
    for source in sorted((a.moments/'bare_parts').glob('part_*.npz')):
        if not source.stem[5:].isdigit():continue
        target=journal/source.name
        if target.exists():assert sha(target)==sha(source)
        else:os.link(source,target)
    # A sparse projector update can leave other saved rows unchanged even
    # when they contain a different external pole. Freshly check the entire
    # reusable journal before it can supply a propagated source column.
    import verify_supported_journal as journal_audit
    status('verifying-all-reused-moment-orders')
    previous_arguments=sys.argv
    try:
        sys.argv=['verify_supported_journal','--case',str(a.case),'--model',str(a.model),
            '--archive',str(a.moments),'--output',str(a.output/'saved_order_audit'),
            '--compute-host',a.compute_host,'--workers',str(a.workers),'--collect-support-requests']
        if a.previous_audit is not None:sys.argv+=['--previous-audit',str(a.previous_audit)]
        if (a.archive/'saved_order_audit/inputs.json').exists():
            sys.argv+=['--inherited-audit',str(a.archive/'saved_order_audit'),'--inherited-model',str(a.old_model),'--inherited-archive',str(a.archive)]
        journal_audit.main()
    except SystemExit:
        needed=a.output/'saved_order_audit/required_support.json'
        if needed.exists():
            atomic(a.output/'required_support.json',json.loads(needed.read_text()))
            status('additional-support-required',saved_partial_work_preserved=True)
        raise
    finally:
        sys.argv=previous_arguments
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            from dataclasses import replace
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    prop=SonicPropertyDerivatives(np.r_[d1,d1],np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,modalized=_modalize_sonic_field(field),
        maximum_work=1000000000,moment_cache_bytes=0,field_cache_bytes=128*1024**2,
        structural_cache_bytes=128*1024**2,support_wave_limit=.3)
    import run_sparse_cascade as acquisition
    import verify_sparse_cascade as verification
    parity=[_gf2_reduce(int.from_bytes(row.tobytes(),'little'),provider.h_symmetry_basis)
        for row in np.packbits(states&1,axis=1,bitorder='little')]
    labels=list(zip(parity,np.minimum(states.sum(1),2).tolist()))
    unique=sorted(set(labels));lookup={v:i for i,v in enumerate(unique)}
    sectors=np.array([lookup[v] for v in labels],np.int32)
    allowed=np.array([[(x[0]^y[0] in provider.allowed_property_cosets) or {x[1],y[1]}=={0,1}
        for y in unique] for x in unique])
    def symmetry(*unused):return sectors,allowed,dict(rule='Exact supplied-tensor parity quotient',full_resonance_masks_checked=True)
    acquisition.symmetry_sectors=verification.symmetry_sectors=symmetry
    class FixedProvider:
        @staticmethod
        def from_gvpt2(*unused,**kw):return provider
    acquisition.NativeResonantProperty=FixedProvider
    restored=reproject_saved_columns(ref,old,a.archive,journal,a.output,sectors,allowed,a.coefficient_norm_tolerance)
    status('saved-columns-reprojected',sources=restored)
    common=['--case',str(a.case),'--model',str(a.model),'--output',str(a.output),
        '--coefficient-norm-tolerance',str(a.coefficient_norm_tolerance)]
    session={};budget=a.maximum_new_pairs;acquisition_target=a.target
    try:
        for stage in range(a.maximum_stages):
            for q,digest in fixed.items():assert sha(Path(q))==digest
            status('acquiring-guarded-probabilities',stage=stage,pair_budget=budget)
            sys.argv=['run_sparse_cascade.py',*common,'--workers',str(a.workers),
                '--maximum-new-pairs',str(budget),'--target',str(acquisition_target),'--maximum-seconds','900',
                '--collect-support-requests','--scan-support-budget']
            acquisition.main(session=session)
            sys.argv=['verify_sparse_cascade.py',*common];verification.main()
            r=json.loads((a.output/'verification.json').read_text())
            q=r['unresolved_probability'];energy=[row['unresolved_energy_fraction'] for row in r['summary']]
            status('verified-probability-checkpoint',stage=stage,unresolved_probability=q,unresolved_energy_fraction=energy)
            if max(q)<a.target and max(energy)<a.target:
                sys.argv=['verify_sparse_cascade.py',*common,'--full-replay'];verification.main()
                replay=json.loads((a.output/'verification.json').read_text())
                if max(replay['unresolved_probability'])>=a.target or max(
                        row['unresolved_energy_fraction'] for row in replay['summary'])>=a.target:
                    raise ValueError('Full replay did not reproduce the acquisition target')
                status('finite-reference-cascade-verified',cascade_probabilities_qualified=True,
                    support_stability_qualified=False);return
            if max(q)<acquisition_target and max(energy)>=a.target:
                acquisition_target*=.5
            budget=min(budget*2,len(states)*(len(states)+1)//2)
    except ValueError as error:
        if error.args[0]=='resonant support required':
            _,n,shift,real,imag,gap=error.args
            records=getattr(error,'support_requests',[dict(occupations=[n.tolist(),(n+shift).tolist()],
                numerator_cm=[real,imag],gap_cm=gap)])
            atomic(a.output/'required_support.json',dict(occupations=[s for r in records for s in r['occupations']],
                pairs=[r['occupations'] for r in records],records=records))
            status('additional-support-required',saved_partial_work_preserved=True)
        raise
    finally:
        stored=session.get('worker_pool')
        if stored is not None:stored[1].shutdown(wait=True)
    status('stage-budget-before-qualification')
    raise SystemExit(2)


def main():
    import run_sparse_cascade as acquisition
    import verify_sparse_cascade as verification
    original=(acquisition.symmetry_sectors,verification.symmetry_sectors,acquisition.NativeResonantProperty)
    try:return _main()
    finally:
        acquisition.symmetry_sectors,verification.symmetry_sectors,acquisition.NativeResonantProperty=original


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
