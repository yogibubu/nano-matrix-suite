"""Separate quadrature and nested-basis changes with one sampled Hamiltonian."""
import argparse
import json
import re
import socket
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_pdvci.sampled_replicas import pool_complete_eigensystems, jackknife_matrix_observable


def run(root, directory, power, seeds, sizes, doorways, *, sampling_tolerance=.01,
        stability_tolerance=.02,basis_tolerance=.02,bias_tolerance=.01,protocol_label='',source_controls=(),
        precision_scope='all'):
    targets=dict(statistical_standard_error=sampling_tolerance,replica_prefix_change=stability_tolerance,
                 basis_change_plus_two_SE=basis_tolerance,leading_nonlinear_bias=bias_tolerance)
    if (any(not np.isfinite(v) or not 0<v<1 for v in targets.values())
            or (protocol_label and re.fullmatch('[a-z0-9-]{1,48}',protocol_label) is None)
            or precision_scope not in ('all','final')
            or (not protocol_label and (tuple(targets.values())!=(.01,.02,.02,.01) or precision_scope!='all'))):
        raise ValueError('finite relative targets and a separate label for changed criteria required')
    with np.load(directory/'prepared.npz') as p:
        configurations=p['original_configurations'];identity=str(p['identity'])
    with np.load(doorways) as p:
        amplitudes=p['amplitudes'];initial=p['initial_energies_cm'];source_identity=str(p['source_identity'])
        source_seeds=p['source_seeds'] if 'source_seeds' in p else np.arange(amplitudes.shape[1])
        if str(p['preparation_identity'])!=identity:raise ValueError('source transfer and accepting basis differ')
    if (amplitudes.shape[0]!=len(configurations) or any(size>len(configurations) for size in sizes)):
        raise ValueError('bounded nested accepting spaces required')
    reference=json.loads((root/'native-vci-qualified-14-21-23-q64-i34-sq128-ss34/result.json').read_text())
    metadata=json.loads((root/'preparation.json').read_text())
    sigma=reference['gaussian_sigma_cm'];target=initial-reference['gap_final_minus_initial_cm']
    factor=GOLDEN_RULE_FACTOR*(reference['SOC_cm']/CM_PER_HARTREE)**2/(sigma*np.sqrt(2*np.pi))
    controls=[];source_control_results=[]
    for path in source_controls:
        with np.load(path) as p:
            a,e=p['amplitudes'],p['initial_energies_cm']
            paired=p['source_seeds'] if 'source_seeds' in p else np.arange(a.shape[1])
            if (str(p['preparation_identity'])!=identity or a.shape!=amplitudes.shape or e.shape!=initial.shape
                    or not np.array_equal(paired,source_seeds)
                    or not np.all(np.isfinite(a)) or not np.all(np.isfinite(e))):
                raise ValueError('paired source controls in the identical accepting basis required')
            controls.append((str(path),a,e,str(p['source_identity'])))
    def source_rates(matrix,collect_controls=False):
        result=[]
        for size in sizes:
            energies,vectors=eigh(matrix[:size,:size],driver='evd',check_finite=False)
            distance=energies[:,None]-target[None,:]
            result.append(factor*np.sum(abs(vectors.conj().T@amplitudes[:size])**2*
                                       np.exp(-.5*(distance/sigma)**2),axis=0))
            if collect_controls and size==sizes[-1]:
                for path,a,e,identity_source in controls:
                    delta=energies[:,None]-(e-reference['gap_final_minus_initial_cm'])[None,:]
                    values=factor*np.sum(abs(vectors.conj().T@a[:size])**2*np.exp(-.5*(delta/sigma)**2),axis=0)
                    source_control_results.append(dict(doorways=path,source_identity=identity_source,
                        rates_s_1=values.tolist(),initial_energies_cm=e.tolist()))
        return np.array(result)
    def observable(matrix):return source_rates(matrix).mean(axis=1)
    systems=[];used=[];reports=[]
    for seed in seeds:
        path=directory/f'p{power}-s{seed}.npz';report_path=path.with_suffix('.json')
        if not (path.exists() and report_path.exists()):continue
        report=json.loads(report_path.read_text())
        if report['field_hashes']!=metadata['field_hashes']:raise ValueError('replica field differs')
        with np.load(path) as p:
            if not np.array_equal(p['original_configurations'],configurations):raise ValueError('replica basis differs')
            systems.append(pool_complete_eigensystems([(p['energies'],p['vectors'])],maximum_workspace_bytes=4*1024**3))
        used.append(seed);reports.append(report)
    if len(systems)<4:raise ValueError('at least four completed independent replicas required')
    if (len({r.get('samples',2**power) for r in reports})!=1 or len({r.get('control_hash') for r in reports})!=1
            or len({r.get('reference_sample_identity') for r in reports})!=1
            or len({r.get('proposal_hash') for r in reports})!=1):
        raise ValueError('equal sample counts and identical frozen controls required')
    history=[];cumulative=np.zeros((len(configurations),)*2)
    for index,system in enumerate(systems,1):
        cumulative+=system
        if index>=2 and index%2==0:
            history.append(dict(replicas=index,seeds=used[:index],rates_s_1=observable(cumulative/index).tolist()))
    result=jackknife_matrix_observable(systems,observable,maximum_workspace_bytes=4*1024**3)
    rates=result['value'];errors=result['standard_error'];bias=result['leading_bias_estimate']
    changes=[np.max(abs(np.array(b['rates_s_1'])/a['rates_s_1']-1)) for a,b in zip(history,history[1:])]
    precision_changes=(changes if precision_scope=='all' else
        [abs(b['rates_s_1'][-1]/a['rates_s_1'][-1]-1) for a,b in zip(history,history[1:])])
    safe=np.maximum(abs(rates),np.finfo(float).tiny)
    selected=slice(None) if precision_scope=='all' else slice(-1,None)
    sampling_gate=bool(len(precision_changes)>=2 and max(precision_changes[-2:])<=stability_tolerance and
                       np.max((errors/safe)[selected])<=sampling_tolerance and
                       np.max((abs(bias)/safe)[selected])<=bias_tolerance)
    omitted=result['leave_one_out'];differences=np.diff(omitted,axis=1)
    diff_errors=np.sqrt((len(systems)-1)/len(systems)*np.sum((differences-differences.mean(axis=0))**2,axis=0))
    basis_upper=(abs(np.diff(rates))+2*diff_errors)/safe[1:]
    final_source_rates=source_rates(cumulative/len(systems),collect_controls=True)
    source_sequence=np.array([item['rates_s_1'] for item in source_control_results]+[final_source_rates[-1]])
    source_changes=abs(np.diff(source_sequence,axis=0))/np.maximum(abs(source_sequence[:-1]),np.finfo(float).tiny)
    report=dict(host=socket.getfqdn(),field_hashes=metadata['field_hashes'],source_identity=source_identity,
        products=len(configurations),nested_sizes=sizes,power=power,seeds=used,
        samples_per_replica=reports[0].get('samples',2**power),replica_prefix_history=history,
        dense_eigensolver='full-spectrum LAPACK evd',
        convergence_targets=targets,protocol_label=protocol_label,statistical_error_convention='one standard error',
        precision_scope=precision_scope,last_two_precision_prefix_relative_changes=precision_changes[-2:],
        pooled_rates_s_1=rates.tolist(),accepting_jackknife_SE_s_1=errors.tolist(),
        accepting_leading_bias_estimate_s_1=bias.tolist(),pooled_source_replica_rates_s_1=final_source_rates.tolist(),
        source_basis_controls=source_control_results,paired_source_basis_relative_changes=source_changes.tolist(),
        source_basis_control_gate_passed=bool(len(source_changes)>=2 and np.max(source_changes[-2:])<=basis_tolerance),
        last_two_replica_prefix_max_relative_changes=changes[-2:],
        nested_basis_change_plus_two_SE=basis_upper.tolist(),sampling_gate_passed=sampling_gate,
        nested_basis_gate_passed=bool(len(basis_upper)>=2 and np.max(basis_upper[-2:])<=basis_tolerance),
        source_basis_converged=False,expanded_acceptor_pool_converged=False,full_molecular_rate_converged=False,
        scope='finite fixed source and accepting pool; jackknife is asymptotic, not a rigorous molecular error bound')
    output=root/'all27-convergence';output.mkdir(exist_ok=True)
    label='-'+protocol_label if protocol_label else ''
    destination=output/f'{directory.name}-p{power}-n{len(systems)}{label}.json'
    destination.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--doorways',type=Path,required=True)
    p.add_argument('--power',type=int,default=21);p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--sizes',type=int,nargs='+',default=[1699,2211,2525])
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--sampling-tolerance',type=float,default=.01)
    p.add_argument('--stability-tolerance',type=float,default=.02)
    p.add_argument('--basis-tolerance',type=float,default=.02)
    p.add_argument('--bias-tolerance',type=float,default=.01)
    p.add_argument('--protocol-label',default='')
    p.add_argument('--source-controls',type=Path,nargs='*',default=[])
    p.add_argument('--precision-scope',choices=('all','final'),default='all');args=p.parse_args()
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle compute host required')
    if (not 10<=args.power<=22 or len(set(args.seeds))!=len(args.seeds)
            or len(args.seeds)>32 or sorted(set(args.sizes))!=args.sizes or min(args.sizes)<1
            or not 1<=args.workers<=32):
        raise ValueError('bounded unique replicas and strictly nested basis sizes required')
    with threadpool_limits(args.workers):run(args.root,args.directory,args.power,args.seeds,args.sizes,args.doorways,
        sampling_tolerance=args.sampling_tolerance,stability_tolerance=args.stability_tolerance,
        basis_tolerance=args.basis_tolerance,bias_tolerance=args.bias_tolerance,protocol_label=args.protocol_label,
        source_controls=args.source_controls,precision_scope=args.precision_scope)
