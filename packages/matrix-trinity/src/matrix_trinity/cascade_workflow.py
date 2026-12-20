"""Automatic, restartable KEYMAKER acquisition of a finite radiative cascade.

Consumes acquired, common-frame molecular fields and a prepared finite GVPT2
reference. Never submits electronic jobs, changes a resonance, or replaces an
unknown transition by a statistical or harmonic rate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import platform
from time import monotonic
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from ._cascade.cascade_pair_inventory import SparsePairCoverage, CanonicalPairInventory, restore_pair_coverage
from ._cascade.cascade_degree_coverage import pt2_d3_selection
from ._cascade.cascade_frontier_only import IncrementalFrontierPropagation
from ._cascade.cascade_acquisition_budget import select_source
from ._cascade.cascade_moment_index import SparseMomentIndex, PreparedCascadeProjection
from ._cascade.cascade_journal_projection import JournalMomentProjection
from ._cascade.pair_batches import native_pair_batches
from ._cascade.propagation import propagate
from ._cascade.reference import reference_columns
from .native_resonant_property import NativeResonantProperty
from .gvpt2_spectroscopy import SonicPropertyDerivatives
from .curvilinear_vpt2 import SonicVPT2Input
from .quantum_dynamics import EINSTEIN_PER_CM3_AU2
from .reduced_resonant_transitions import _gf2_reduce

PROTOCOL_ID = 'trinity-radiative-cascade.v1'
REQUEST_SCHEMA = 'matrix.keymaker.radiative_cascade_request.v1'
RESULT_SCHEMA = 'matrix.trinity.radiative_cascade_result.v1'
_COMPUTE_HOSTS = frozenset(('oracle.sns.it', 'oracle', 'mac-studio',
    'mac-studio-di-vincenzo', 'mac-studio-di-vincenzo.local'))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path, payload):
    pending = path.with_suffix('.pending.json')
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def _npz(path, **arrays):
    pending = path.with_suffix('.pending.npz')
    np.savez_compressed(pending, **arrays)
    pending.replace(path)


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def plan_cascade_request(case, model, outdir, *, coordinate_id,
        allowed_compute_hosts=('oracle.sns.it',), probability_target=.01,
        energy_target=.01, workers=16, stage_pairs=150000, native_batch_size=4):
    """Freeze existing normalized modal inputs and editable numerical choices.

    The producer supplies a validated common coordinate identity. This function
    hashes artifacts and checks their identities at execution; it cannot infer
    a coordinate transformation from anonymous arrays.
    """
    case, model = Path(case).resolve(), Path(model).resolve()
    files = dict(field=case/'field.npz', dipole=case/'dipole.npz',
                 reference=model/'reference.npz', preparation=model/'preparation.npz')
    if not isinstance(coordinate_id, str) or not coordinate_id.strip():
        raise ValueError('Validated common coordinate identity required')
    return dict(schema=REQUEST_SCHEMA, protocol_id=PROTOCOL_ID,
        files={key:str(path) for key,path in files.items()},
        input_sha256={key:_sha(path) for key,path in files.items()},
        coordinate_id=coordinate_id, outdir=str(Path(outdir).resolve()),
        allowed_compute_hosts=list(allowed_compute_hosts),
        probability_target=probability_target, energy_target=energy_target,
        workers=workers, stage_pairs=stage_pairs, native_batch_size=native_batch_size,
        field_cache_bytes=128*1024**2, structural_cache_bytes=128*1024**2,
        memory_budget_bytes=128*1024**3, maximum_work=1000000000,
        stage_seconds=1800., maximum_seconds=None,
        statistical_policy='validate_only', sampling_validation=False,
        sampling_options=dict(control_distance=4,sampling_scheme='stratified'),automatic_choices_editable=True)


def _project(source, columns, energies, coverage, index, projection=None):
    lower = np.flatnonzero(energies < energies[source])
    sub = columns[:,lower] if projection is None else None
    targets = (np.unique(sub.indices) if projection is None else projection.targets(source))
    ids, coefficients = columns[:,source].indices, columns[:,source].data
    if not coverage.complete(targets, ids):
        raise ValueError('Incomplete source coverage; unknown amplitudes cannot become zero')
    value = index.contract(ids, coefficients)
    amplitude = (sub[targets,:].conj().T@value[targets] if projection is None
                 else projection.amplitudes(lower, value))
    rates = EINSTEIN_PER_CM3_AU2*(energies[source]-energies[lower])[None,:]**3*np.sum(
        abs(amplitude.reshape(-1,2,3))**2, axis=2).T
    return lower, rates


def run_cascade_workflow(request):
    """Run until both residuals pass for M+E and M, or save a budget checkpoint.

    Every completed column is independently replayed on restore and before
    promotion. Partial moment batches remain reusable across budget checkpoints.
    Resource and scientific failures stop with explicit status, never by
    deleting couplings, adding empirical rates, or restarting the cascade.
    """
    if isinstance(request, (str, Path)):
        path = Path(request).resolve();req = json.loads(path.read_text());base = path.parent
    else:
        req = dict(request);base = Path.cwd()
    if req.get('schema') != REQUEST_SCHEMA or req.get('protocol_id', PROTOCOL_ID) != PROTOCOL_ID:
        raise ValueError('Unsupported cascade request')
    host = platform.node().casefold()
    allowed = [str(value).casefold() for value in req.get('allowed_compute_hosts', ())]
    if host not in _COMPUTE_HOSTS or host not in allowed:
        raise RuntimeError('Cascade computation requires the explicitly selected Oracle or MAC-STUDIO host')
    for key in ('probability_target', 'energy_target'):
        value = req.get(key, .01)
        if isinstance(value, bool) or not isinstance(value, (float,int)) or not np.isfinite(value) or not 0 < value < 1:
            raise ValueError('Fractional positive probability and energy targets required')
    if not req.get('coordinate_id'):
        raise ValueError('Validated common coordinate identity required')
    if req.get('statistical_policy', 'validate_only') != 'validate_only':
        raise ValueError('Statistical substitution is not qualified in protocol v1')
    if not isinstance(req.get('sampling_validation',False),bool):
        raise ValueError('sampling_validation must be boolean')
    options=req.get('sampling_options',{})
    if not isinstance(options,dict) or set(options)-{'seed','draws_per_replica','replicas','control_fraction','tolerance','sampling_scheme','control_distance'}:
        raise ValueError('Supported sampling_options required')
    if 'control_distance' in options and 'control_fraction' in options:
        raise ValueError('Choose ladder distance or a random retained fraction')
    if 'control_distance' in options and _positive_int(options['control_distance'],'control_distance')<4:
        raise ValueError('Ladder control must retain the complete zeroth and first orders')
    if options.get('sampling_scheme','iid') not in ('iid','stratified'):
        raise ValueError('Supported independent-replica sampling scheme required')
    for name in ('draws_per_replica','replicas'):
        if name in options:_positive_int(options[name],name)
    if options.get('replicas',32)<3:raise ValueError('At least three independent sampling replicas required')
    if 'seed' in options and (isinstance(options['seed'],bool) or not isinstance(options['seed'],int) or options['seed']<0):
        raise ValueError('Nonnegative integer sampling seed required')
    for name in ('control_fraction','tolerance'):
        value=options.get(name,.7 if name=='control_fraction' else .01)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not 0<value<1:
            raise ValueError('Fractional positive sampling controls required')
    workers = _positive_int(req.get('workers',16), 'workers')
    batch_size = _positive_int(req.get('native_batch_size',4), 'native_batch_size')
    stage_pairs = _positive_int(req.get('stage_pairs',150000), 'stage_pairs')
    memory = _positive_int(req.get('memory_budget_bytes',128*1024**3), 'memory_budget_bytes')
    pair_cap=req.get('maximum_new_pairs')
    if pair_cap is not None and (isinstance(pair_cap,bool) or not isinstance(pair_cap,int) or pair_cap<0):
        raise ValueError('Nonnegative total new-pair budget required')
    maximum = req.get('maximum_seconds')
    if maximum is not None and (isinstance(maximum,bool) or not np.isfinite(maximum) or maximum<=0):
        raise ValueError('Positive total wall-time budget required')
    stage_seconds = float(req.get('stage_seconds',1800.))
    if not np.isfinite(stage_seconds) or stage_seconds <= 0:
        raise ValueError('Positive stage duration required')
    files = {key:(base/req['files'][key]).resolve() for key in ('field','dipole','reference','preparation')}
    fingerprints = {key:_sha(path) for key,path in files.items()}
    if fingerprints != req.get('input_sha256'):
        raise ValueError('Changed acquired fields, reference or preparation')
    out = (base/req['outdir']).resolve();out.mkdir(parents=True,exist_ok=True)
    # Refuse concurrent owners before inspecting or modifying any checkpoint.
    with (out/'protocol.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        with threadpool_limits(limits=1):
            return _run_locked(req, files, fingerprints, out, host, workers,
                batch_size, stage_pairs, stage_seconds, memory, maximum)


def _run_locked(req, files, fingerprints, out, host, workers, batch_size,
                stage_pairs, stage_seconds, memory, maximum):
    import resource
    started = monotonic()
    protected = dict(protocol_id=PROTOCOL_ID, input_sha256=fingerprints,
        coordinate_id=req['coordinate_id'], implementation_sha256={
            str(p.relative_to(Path(__file__).parent)):_sha(p)
            for p in [Path(__file__), *sorted((Path(__file__).parent/'_cascade').glob('*.py')),
                      Path(__file__).with_name('native_resonant_property.py'),
                      Path(__file__).with_name('reduced_resonant_transitions.py'),
                      Path(__file__).with_name('reduced_transition_polynomials.py'),
                      Path(__file__).with_name('gvpt2_spectroscopy.py')]})
    saved = out/'protocol_identity.json'
    if saved.exists():
        if json.loads(saved.read_text()) != protected:
            raise ValueError('Changed cascade implementation or physical identity; explicit qualification required')
    elif list(out.glob('source_*.npz')) or list((out/'bare_parts').glob('part_*.npz')):
        raise ValueError('Unbound legacy checkpoint; explicit import qualification required')
    else:
        _json(saved, protected)
    stage = 0;known_pairs = 0
    def status(phase, **details):
        payload = dict(schema=RESULT_SCHEMA, protocol_id=PROTOCOL_ID, host=host,
            phase=phase, complete=False, seconds=monotonic()-started, stage=stage,
            new_electronic_jobs=0, input_sha256=fingerprints, **details)
        _json(out/'status.json',payload)
        return payload
    def memory_check():
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        used = rss if platform.system()=='Darwin' else rss*1024
        if used > memory:
            raise MemoryError('Declared process memory budget exceeded; checkpoint retained')
    try:
        status('restoring')
        with np.load(files['reference']) as z:reference={key:z[key] for key in z.files}
        states,e = reference['states'], reference['energies_cm']
        identity = str(reference['identity']);columns = reference_columns(reference)
        with np.load(files['preparation']) as z:
            initial, edges = z['initial_population'], z['frequency_edges_cm']
            if 'identity' in z and str(z['identity'])!=identity:
                raise ValueError('Preparation/reference identity mismatch')
        if (states.ndim!=2 or len(states)!=len(e) or states.dtype.kind not in 'iu' or np.any(states<0)
                or len({row.tobytes() for row in states})!=len(states)
                or not np.all(np.isfinite(e)) or np.any(e<0)
                or initial.shape!=e.shape or np.any(initial<0) or not np.all(np.isfinite(initial))
                or not np.isclose(initial.sum(),1.,rtol=0,atol=1e-12)
                or edges.ndim!=1 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges)<=0)
                or len(edges)<2 or not np.isclose(e.min(),0.,atol=1e-9,rtol=0)
                or edges[0]>0 or edges[-1]<np.max(e)-np.min(e)):
            raise ValueError('Finite nonnegative reference, normalized preparation and complete spectral bins required')
        initial_energy = float(initial@e)
        if initial_energy<=0:raise ValueError('Positive initial vibrational energy required')
        if not np.allclose(np.asarray(abs(columns).power(2).sum(axis=0)).ravel(),1.,atol=1e-10,rtol=0):
            raise ValueError('Normalized assigned eigenvectors required')
        with np.load(files['field']) as f, np.load(files['dipole']) as d:
            from matrix_gf.harmonic import CM_PER_HARTREE, HESSIAN_EIGENVALUE_TO_CM
            w=f['frequencies_cm'];scale=HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
            # Missing metric derivatives cannot silently become a rectilinear field.
            field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),f['cubic_cm']/CM_PER_HARTREE,
                f['semidiagonal_quartic_cm']/CM_PER_HARTREE,np.diag(w/scale),
                f['metric_first_cm']/scale,f['metric_second_cm']/scale,0.,quartic_coverage='semidiagonal')
            d1,d2 = d['D1'],d['D2'];d3=d['D3'] if 'D3' in d else d['D3_repeated_model']
            prop=SonicPropertyDerivatives(np.concatenate((d1,d1)),
                np.concatenate((d2,np.zeros_like(d2))),np.concatenate((d3,np.zeros_like(d3))))
        result=SimpleNamespace(states=tuple(map(tuple,states)),frequencies_cm=reference['frequencies_cm'],
            direct_resonance_states=tuple((tuple(states[i]),tuple(states[j])) for i,j in reference.get('explicit_resonance_pairs',())),
            blocks=tuple(dict(indices=reference[f'indices_{k}'],hamiltonian_cm=reference[f'h_{k}']) for k in range(int(reference['block_count']))))
        status('preparing_operator')
        provider=NativeResonantProperty.from_gvpt2(result,field,prop,
            maximum_work=_positive_int(req.get('maximum_work',1000000000),'maximum_work'),
            field_cache_bytes=req.get('field_cache_bytes',128*1024**2),moment_cache_bytes=0,
            structural_cache_bytes=req.get('structural_cache_bytes',128*1024**2))
        # Tensor parity quotients are exact even for degenerate/non-Abelian modes.
        labels=[_gf2_reduce(int.from_bytes(row.tobytes(),'little'),provider.h_symmetry_basis)
                for row in np.packbits(states&1,axis=1,bitorder='little')]
        labels=list(zip(labels,np.minimum(states.sum(axis=1),2).tolist()))
        unique=sorted(set(labels));lookup={key:i for i,key in enumerate(unique)}
        sectors=np.array([lookup[key] for key in labels],np.int32)
        allowed=np.array([[((a[0]^b[0]) in provider.allowed_property_cosets) or {a[1],b[1]}=={0,1}
                            for b in unique] for a in unique])
        selection=pt2_d3_selection(states);coverage=SparsePairCoverage(sectors,allowed,selection)
        inventory=CanonicalPairInventory(columns,e,sectors,allowed,selection)
        projection=PreparedCascadeProjection(columns,e,inventory.activation)
        index=SparseMomentIndex(len(e));journal_index=JournalMomentProjection(len(e))
        journal=out/'bare_parts';journal.mkdir(exist_ok=True)
        part_paths=sorted(p for p in journal.glob('part_*.npz') if '.pending' not in p.name)
        restored_rows=[0]
        def restored():
            for path in part_paths:
                with np.load(path) as z:
                    if str(z['identity'])!=identity:raise ValueError('Changed moment identity')
                    pairs,orders=z['pairs'],z['orders'];selection.validate_moments(pairs,orders)
                    if not np.all(np.isfinite(orders)):raise ValueError('Nonfinite saved moments')
                    restored_rows[0]+=len(pairs)
                    index.add(pairs,orders);journal_index.add(pairs,orders)
                    yield pairs
        known_pairs=restore_pair_coverage(inventory,coverage,restored())
        if known_pairs!=restored_rows[0]:raise ValueError('Repeated or forbidden journal pairs')
        acquired={}
        for path in sorted(out.glob('source_*.npz')):
            if '.pending' in path.name:continue
            with np.load(path) as z:
                if str(z['identity'])!=identity:raise ValueError('Changed rate-column identity')
                source=int(z['source']);low,rates=_project(source,columns,e,coverage,index,projection)
                np.testing.assert_array_equal(low,z['lower'])
                np.testing.assert_allclose(rates,z['rates'],atol=1e-14,rtol=1e-10)
                acquired[source]=(low,rates)
        engine=IncrementalFrontierPropagation(e,initial,acquired)
        part=max((int(p.stem.split('_')[1]) for p in part_paths),default=-1)+1
        def sampling_validation():
            if not req.get('sampling_validation',False) or not acquired:return
            path=out/'sampling_validation.json'
            if path.exists():return
            from .cascade_sampling import validate_completed_source
            source=max(acquired,key=lambda j:columns.indptr[j+1]-columns.indptr[j])
            options=dict(req.get('sampling_options',{}))
            if 'control_fraction' not in options:options.setdefault('control_distance',4)
            options.setdefault('sampling_scheme','stratified')
            if 'control_distance' in options:options['control_states']=states
            report=validate_completed_source(columns,e,source,journal_index.batches,acquired[source][1],**options)
            report.update(identity=identity,implementation_sha256=_sha(Path(__file__).with_name('cascade_sampling.py')))
            _json(path,report)
        def replay():
            index.compact()
            sources=sorted(acquired)
            controls=set(sources[k] for k in np.linspace(0,len(sources)-1,min(3,len(sources)),dtype=int))
            if sources:controls.add(max(sources,key=lambda j:columns.indptr[j+1]-columns.indptr[j]))
            for source,(lower,saved_rates) in acquired.items():
                low,rates=_project(source,columns,e,coverage,index,projection)
                np.testing.assert_array_equal(low,lower)
                np.testing.assert_allclose(rates,saved_rates,atol=1e-14,rtol=1e-10)
                if source in controls:
                    _,independent=_project(source,columns,e,coverage,journal_index)
                    np.testing.assert_allclose(rates,independent,atol=1e-14,rtol=1e-10)
            return sorted(controls)
        replay();memory_check()
        initial_known=known_pairs
        stage_start=monotonic();stage_known=known_pairs;stage_sources=len(acquired)
        def checkpoint(phase):
            cascade=propagate(e,initial,acquired,edges)
            scheduled_frontier,scheduled_visits=engine.propagate()
            np.testing.assert_allclose(scheduled_frontier,cascade['frontier'],atol=1e-13,rtol=1e-10)
            np.testing.assert_allclose(scheduled_visits,cascade['visits'],atol=1e-13,rtol=1e-10)
            _npz(out/'cascade.npz',identity=identity,energies_cm=e,initial_population=initial,
                frequency_edges_cm=edges,**{key:cascade[key] for key in ('frontier','terminal','visits','photon_yields','emitted_energy_histogram_cm')})
            band_yields={name:cascade['line_flow'][:,mask].sum(axis=1).tolist()
                for name,mask in {'CH':(cascade['line_gaps_cm']>=2800)&(cascade['line_gaps_cm']<=3400),
                    'midIR_6_12_micrometre':(cascade['line_gaps_cm']>=1e4/12)&(cascade['line_gaps_cm']<=1e4/6)}.items()}
            return status(phase, sources=len(acquired), bare_pairs=known_pairs,summary=cascade['summary'],
                photon_band_yields=band_yields)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                frontier,_=engine.propagate();q=frontier.sum(axis=1);r=frontier@e/initial_energy
                if max(q)<req.get('probability_target',.01) and max(r)<req.get('energy_target',.01):
                    controls=replay();sampling_validation();report=checkpoint('verifying_completion')
                    # Only the independent full replay can certify the stop.
                    summaries=report['summary']
                    if (max(row['unresolved_first_hit_probability'] for row in summaries)>=req.get('probability_target',.01)
                            or max(row['unresolved_energy_fraction'] for row in summaries)>=req.get('energy_target',.01)):
                        engine=IncrementalFrontierPropagation(e,initial,acquired)
                        continue
                    report.update(phase='complete',complete=True,
                        verified_sources=len(acquired),independent_controls=controls,
                        coverage_scope='fixed finite reference and specified preparation',
                        photon_shape_and_cooling_time_certified=False,statistical_substitution=False)
                    _json(out/'status.json',report);return report
                if req.get('maximum_new_pairs') is not None and known_pairs-initial_known>=req['maximum_new_pairs']:
                    return checkpoint('budget_checkpoint')
                if maximum is not None and monotonic()-started>=maximum:
                    return checkpoint('budget_checkpoint')
                if known_pairs-stage_known>=stage_pairs or monotonic()-stage_start>=stage_seconds:
                    if len(acquired)!=stage_sources:replay();sampling_validation()
                    checkpoint('acquiring');stage+=1;stage_start=monotonic();stage_known=known_pairs;stage_sources=len(acquired)
                selected=select_source(np.max(frontier,axis=0),acquired,inventory.counts,stage_pairs-(known_pairs-stage_known))
                if selected is None:raise RuntimeError('Unresolved frontier has no admissible acquisition source')
                source,count=selected;targets,ids=inventory.supports(source)
                limit=min(count,stage_pairs-(known_pairs-stage_known))
                if req.get('maximum_new_pairs') is not None:limit=min(limit,req['maximum_new_pairs']-(known_pairs-initial_known))
                needed=coverage.missing_prefix(targets,ids,limit)
                if len(needed):
                    # Pole-first cold terms are warmed serially before worker use.
                    cold=(states[needed[:,0]].sum(axis=1)==0)&(states[needed[:,1]].sum(axis=1)==1)
                    if np.any(cold):provider.moments(states[needed[cold,0]],states[needed[cold,1]])
                    for pairs,orders in native_pair_batches(provider,states,needed,pool,workers,
                            completion_order=True,batch_size=batch_size,
                            stop=lambda:maximum is not None and monotonic()-started>=maximum):
                        if not np.all(np.isfinite(orders)):raise ValueError('Nonfinite native moments')
                        selection.validate_moments(pairs,orders)
                        _npz(journal/f'part_{part:08d}.npz',identity=identity,pairs=pairs,orders=orders);part+=1
                        known_pairs+=inventory.mark_known(pairs,coverage)
                        index.add(pairs,orders);journal_index.add(pairs,orders)
                        memory_check();status('acquiring',sources=len(acquired),bare_pairs=known_pairs,active_source=int(source))
                if coverage.complete(targets,ids):
                    lower,rates=_project(source,columns,e,coverage,index,projection)
                    _,independent=_project(source,columns,e,coverage,journal_index)
                    np.testing.assert_allclose(rates,independent,atol=1e-14,rtol=1e-10)
                    _npz(out/f'source_{source:06d}.npz',identity=identity,source=source,lower=lower,rates=rates)
                    acquired[source]=(lower,rates);engine.add(source,lower,rates)
    except Exception as error:
        status('failed_checkpoint_retained',reason=str(error),bare_pairs=known_pairs)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request',type=Path)
    result=run_cascade_workflow(parser.parse_args().request)
    print(json.dumps(result,indent=2))
    return 0 if result['complete'] else 2


if __name__=='__main__':
    raise SystemExit(main())
