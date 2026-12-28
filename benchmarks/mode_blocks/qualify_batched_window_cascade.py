"""Qualify all source columns below an energy ceiling and compare windows.

The initial candidate can be a previously verified support enlargement. Every
later extension is driven by explicit property requests. Original journals and
references remain immutable; recent restart generations and their partial pairs
are retained, while superseded intermediate generations are pruned.
"""
import argparse
import contextlib
import fcntl
import gc
import importlib.util
import json
import socket
import sys
import time
import traceback
import os
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
from requalify_cascade import atomic, sha


def prepare_all_source_model(candidate,output,ceiling,target):
    """Uniform positive weights force acquisition of every selected source."""
    output.mkdir(exist_ok=True)
    with np.load(candidate/'reference.npz') as z:
        e=z['energies_cm'];identity=str(z['identity'])
    if np.any(~np.isfinite(e)) or np.any(e<-1e-8):
        raise ValueError('Nonfinite or negative excitation in enlarged support')
    selected=(e<=ceiling)&(e>=0)
    if not selected.any() or target>=1/int(selected.sum()):
        raise ValueError('Target must be below the population of each source')
    initial=selected.astype(float);initial/=initial.sum()
    ref=output/'reference.npz'
    if ref.exists():
        if sha(ref)!=sha(candidate/'reference.npz'):raise ValueError('Acquisition reference changed')
    else:os.link(candidate/'reference.npz',ref)
    # This preparation is an inventory probe, not a physical initial state.
    path=output/'preparation.npz'
    if path.exists():
        with np.load(path) as z:np.testing.assert_array_equal(z['initial_population'],initial)
    else:np.savez_compressed(path,identity=identity,initial_population=initial,energies_cm=e,
        frequency_edges_cm=np.arange(0.,max(float(e.max()),ceiling)+21.,10.),
        preparation_kind='uniform all-source acquisition probe',ceiling_cm=ceiling)
    return output


def compare_windows(model,cascade,windows,ceiling,output):
    """Use only complete source columns; discard exact zero edges only."""
    from benchmark_energy_grained_cascade import compare
    qualification=json.loads((cascade/'status.json').read_text())
    audit=json.loads((cascade/'saved_order_audit/verification.json').read_text())
    if not qualification.get('cascade_probabilities_qualified') or not audit.get('verified') or not audit.get('exhaustive'):
        raise ValueError('Complete guarded acquisition and saved-order verification required')
    output.mkdir(exist_ok=True)
    with np.load(model/'reference.npz') as z:e=z['energies_cm'];identity=str(z['identity'])
    selected=np.flatnonzero(e<=ceiling);mapping=np.full(len(e),-1,int);mapping[selected]=np.arange(len(selected))
    pair_parts=[];rate_parts=[]
    for source in selected[e[selected]>1e-9]:
        path=cascade/f'source_{source:06d}.npz'
        if not path.exists():raise ValueError('Missing source below the acquisition ceiling',int(source))
        with np.load(path) as z:
            if str(z['identity'])!=identity:raise ValueError('Source belongs to another reference')
            lower=z['lower'];rates=z['rates'];keep=np.any(rates!=0,axis=0)
            lower=lower[keep];rates=rates[:,keep]
        if np.any(mapping[lower]<0):raise ValueError('Downward target outside energy ceiling')
        pair_parts.append(np.column_stack((np.full(len(lower),mapping[source]),mapping[lower])))
        rate_parts.append(rates)
    pairs=np.concatenate(pair_parts);rates=np.concatenate(rate_parts,axis=1);energy=e[selected]
    np.savez_compressed(output/'resolved_graph.npz',energies_cm=energy,pairs=pairs,rates_s_inverse=rates,
        original_indices=selected,reference_identity=identity)
    records=[]
    for center in windows:
        lo,hi=center-100.,center+100.
        if hi>ceiling:raise ValueError('Preparation window exceeds qualified source ceiling')
        initial=((energy>=lo)&(energy<hi)).astype(float)
        if not initial.any():raise ValueError('Empty preparation window',center)
        initial/=initial.sum()
        directory=output/f'window_{center:g}';directory.mkdir(exist_ok=True)
        result=compare(energy,pairs,rates,initial,[25.],directory)
        for row in result:row.update(preparation_window_cm=[lo,hi],initially_populated_states=int(np.count_nonzero(initial)))
        records.extend(result)
        atomic(directory/'report.json',dict(comparisons=result,reference_identity=identity))
    atomic(output/'report.json',dict(comparisons=records,states=len(energy),reference_identity=identity,
        all_downward_sources_complete=True,all_used_moments_guarded=True,
        field_accuracy_or_statistical_IVR_validated=False,source_ceiling_cm=ceiling))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('case', 'model', 'cascade', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--candidate-model', type=Path)
    parser.add_argument('--initial-requests', type=Path)
    parser.add_argument('--initial-audit', type=Path)
    parser.add_argument('--request-expansion', choices=('direct','patterns'), default='direct',
        help='Admit exact guarded requests; optionally screen their shifts over all catalog spectators')
    parser.add_argument('--compute-host', required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--target', type=float, default=1e-10)
    parser.add_argument('--ceiling-cm', type=float, required=True)
    parser.add_argument('--windows-cm', type=float, nargs='+', required=True)
    parser.add_argument('--maximum-harmonic-energy-cm', type=float, default=35000.)
    parser.add_argument('--maximum-rounds', type=int, default=64)
    parser.add_argument('--maximum-states', type=int, default=100000)
    parser.add_argument('--maximum-polyad', type=int, default=10000)
    parser.add_argument('--retain-generations',type=int,default=3,
        help='Retain recent rounds plus restart dependencies and qualified results')
    args = parser.parse_args()
    if socket.gethostname() != args.compute_host or args.compute_host != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if min(args.workers,args.maximum_rounds,args.maximum_states,args.maximum_polyad) < 1 or not 0 < args.target < 1:
        raise ValueError('Positive resources and a fractional target required')
    if args.retain_generations<2:raise ValueError('At least two generations must be retained')
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output/'owner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = dict(case=str(args.case.resolve()),model=str(args.model.resolve()),cascade=str(args.cascade.resolve()),
        candidate_model=str(args.candidate_model.resolve()) if args.candidate_model else None,target=args.target,
        initial_requests=str(args.initial_requests.resolve()) if args.initial_requests else None,
        initial_audit=str(args.initial_audit.resolve()) if args.initial_audit else None,
        request_expansion=args.request_expansion,
        maximum_states=args.maximum_states,maximum_polyad=args.maximum_polyad,
        retain_generations=args.retain_generations,
        ceiling_cm=args.ceiling_cm,windows_cm=args.windows_cm,maximum_harmonic_energy_cm=args.maximum_harmonic_energy_cm,
        input_sha256={str(p.resolve()):sha(p) for p in (args.case/'field.npz',args.case/'dipole.npz',
            args.model/'reference.npz',Path(__file__))})
    if (args.output/'configuration.json').exists():
        if json.loads((args.output/'configuration.json').read_text()) != config:
            raise ValueError('Configuration differs from saved work')
    else:
        atomic(args.output/'configuration.json',config)
    checkpoint = args.output/'state.json'
    state = json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(round=0,
        source_model=str(args.model),source_cascade=str(args.cascade),
        candidate_model=str(args.candidate_model) if args.candidate_model else None,
        requests=str(args.initial_requests) if args.initial_requests else None)
    previous = args.output/'status.json'
    if previous.exists() and json.loads(previous.read_text()).get('phase') == 'finite-reference-cascade-verified':
        print(previous.read_text(),flush=True)
        return
    started = time.time(); modules = {}; root = Path(__file__).parent

    def status(phase,**extra):
        record = dict(host=socket.gethostname(),phase=phase,elapsed_s=time.time()-started,**state,**extra)
        atomic(previous,record); print(json.dumps(record),flush=True)

    def run(name,arguments,log):
        if name not in modules:
            key = '_extended_qualification_'+name
            spec = importlib.util.spec_from_file_location(key,root/(name+'.py'))
            module = importlib.util.module_from_spec(spec)
            sys.modules[key] = module; spec.loader.exec_module(module); modules[name] = module
        saved = sys.argv
        with log.open('a') as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream), threadpool_limits(limits=1):
            try:
                sys.argv = [name,*map(str,arguments)]; modules[name].main(); code = 0
            except SystemExit as error:
                code = int(error.code or 0)
            except Exception:
                traceback.print_exc(); code = 1
            finally:
                sys.argv = saved
        gc.collect()
        return code

    common = ['--compute-host',args.compute_host,'--case',args.case,'--workers',args.workers]
    for number in range(state['round'],state['round']+args.maximum_rounds):
        state['round'] = number
        directory = args.output/f'round_{number:03d}'; directory.mkdir(exist_ok=True)
        from cascade_history_retention import prune_history
        removed=prune_history(args.output,args.retain_generations,
            protected=[args.model,args.cascade,args.initial_audit,args.initial_requests,
                       state['source_model'],state['source_cascade'],state['candidate_model'],state['requests']])
        if removed:status('superseded-history-pruned',removed_generations=removed)
        candidate = state['candidate_model']
        if candidate is None or state['requests'] is not None:
            extension = directory/'extension'; status('extending-required-support')
            arguments = [*common,'--model',candidate or state['source_model'],'--output',extension,
                '--maximum-states',args.maximum_states,'--maximum-polyad',args.maximum_polyad,
                '--maximum-harmonic-energy-cm',args.maximum_harmonic_energy_cm]
            if state['requests'] is not None and args.request_expansion == 'patterns':
                screening = directory/'request_patterns'
                status('batching-requested-patterns')
                code = run('expand_support_request_patterns',[*common,'--model',candidate or state['source_model'],
                    '--requests',state['requests'],'--output',screening,'--journal',state['source_cascade'],'--journal-model',state['source_model']],directory/'request_patterns.log')
                if code:
                    status('pattern-screening-failed',exit_code=code); raise SystemExit(code)
                arguments += ['--requests',screening/'required_support.json']
            elif state['requests'] is not None:
                arguments += ['--requests',state['requests']]
            code = run('extend_resonant_support',arguments,directory/'extension.log')
            if code:
                status('support-extension-failed',exit_code=code); raise SystemExit(code)
            candidate = str(extension/'model'); state['candidate_model'] = candidate
            state['requests'] = None; atomic(checkpoint,state)
        validation = Path(candidate).parent/'support_validation.json'
        if not validation.exists() or not json.loads(validation.read_text()).get('verified'):
            raise ValueError('A verified support enlargement is required')
        for reference_model in dict.fromkeys((state['source_model'],candidate)):
            status('preparing-compact-property-mask',mask_model=reference_model)
            code = run('property_reference_mask',['--model',reference_model,'--compute-host',args.compute_host],directory/'property_masks.log')
            if code:
                status('property-mask-preparation-failed',exit_code=code);raise SystemExit(code)
        moments = directory/'moments'; status('qualifying-saved-moment-update')
        if not (moments/'refresh_validation.json').exists():
            code = run('refresh_supported_reference',[*common,'--old-model',state['source_model'],
                '--new-model',candidate,'--archive',state['source_cascade'],'--output',moments],directory/'moments.log')
            if code:
                needed = moments/'required_support.json'
                if not needed.exists():
                    status('saved-moment-update-failed',exit_code=code); raise SystemExit(code)
                state.update(requests=str(needed),round=number+1); atomic(checkpoint,state)
                continue
        receipt = json.loads((moments/'refresh_validation.json').read_text())
        if not receipt.get('verified'):
            raise ValueError('Unqualified saved-order update')
        acquisition_model = prepare_all_source_model(Path(candidate),directory/'acquisition_model',args.ceiling_cm,args.target)
        cascade = directory/'cascade'; status('acquiring-guarded-probabilities')
        audit_arguments = ['--previous-audit',args.initial_audit] if number == 0 and args.initial_audit is not None else []
        code = run('continue_supported_cascade',[*common,'--old-model',state['source_model'],
            '--model',acquisition_model,'--archive',state['source_cascade'],'--moments',moments,
            '--output',cascade,'--target',args.target,*audit_arguments],directory/'cascade.log')
        if code == 0:
            report = json.loads((cascade/'status.json').read_text())
            if not report.get('cascade_probabilities_qualified'):
                raise ValueError('Missing cascade verification')
            state.update(source_model=candidate,source_cascade=str(cascade),round=number+1)
            atomic(checkpoint,state)
            compare_windows(Path(candidate),cascade,args.windows_cm,args.ceiling_cm,args.output/'window_results')
            status('finite-reference-cascade-verified',support_stability_qualified=False,all_sources_below_ceiling_complete=True)
            return
        needed = cascade/'required_support.json'
        if not needed.exists():
            status('probability-acquisition-failed',exit_code=code); raise SystemExit(code)
        state.update(source_model=candidate,source_cascade=str(cascade),requests=str(needed),round=number+1)
        atomic(checkpoint,state)
    status('resource-limit-before-qualification')
    raise SystemExit(2)


if __name__ == '__main__':
    main()
