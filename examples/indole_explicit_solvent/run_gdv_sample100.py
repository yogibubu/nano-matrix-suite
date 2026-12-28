#!/usr/bin/env python3
"""Run the frozen 100-frame GDV sample on a qualified compute host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
import shutil
import time

import numpy as np
from matrix_apoc.pmm import assign_pmm_roots, tda_transition_overlaps
from matrix_link.electronic_pmm import read_gdv_tda_checkpoint

EV = 27.211386245988


class AssignmentReviewRequired(ValueError):
    def __init__(self, point, state, score, matched):
        super().__init__(f'{point}: ambiguous {state} assignment, preserve all native data')
        self.details = dict(status='ASSIGNMENT_REVIEW_REQUIRED', id=point, state=state,
            matched_root=int(matched)+1, overlaps=np.asarray(score).tolist(),
            required_overlap=.70, required_margin=.05)


def qualify_state_root(point, state, scores, matched):
    overlap = float(scores[matched])
    margin = overlap-float(np.delete(scores, matched).max())
    if overlap < .70 or margin < .05:
        raise AssignmentReviewRequired(point, state, scores, matched)
    return overlap, margin


def qualify_reused_body(current, previous, charge_count):
    bodies = [[line.strip() for line in text.split('\n0 1\n', 1)[1].splitlines() if line.strip()]
              for text in [current, previous]]
    if bodies[0][:16] != bodies[1][:16] or bodies[0][16+charge_count:] != bodies[1][16+charge_count:]:
        raise ValueError('saved solute geometry or basis differs')
    charges = [np.array([list(map(float, line.split())) for line in body[16:16+charge_count]])
               for body in bodies]
    # Multiplication by the inverse conversion and division differ by a few
    # floating-point ulps; resolve only that representation difference.
    np.testing.assert_allclose(charges[0], charges[1], atol=1e-12, rtol=0)


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def execution_allocation(plan, dispatch, host):
    hosts = dispatch['hosts'] if dispatch else plan['hosts']
    assignments = dispatch['assignments'] if dispatch else {row['id']: row['host'] for row in plan['configurations']}
    workers = dispatch['workers'][host] if dispatch else 2
    if (set(assignments) != {row['id'] for row in plan['configurations']}
            or not set(assignments.values()).issubset(hosts)
            or not 1 <= workers <= 4):
        raise ValueError('execution allocation must preserve the frozen sample and worker budget')
    return hosts, assignments, workers


def native_rwf_restart_input(original):
    """Use Gaussian's stored route and retain the original resource limits."""
    lines=[]
    for key in ['NProcShared','Mem']:
        value=re.findall(rf'^%{key}=.*$',original,re.MULTILINE)
        if len(value)!=1:raise ValueError('unique original resource limits required for native restart')
        lines.append(value[0])
    return '%Rwf=restart.rwf\n%Chk=state.chk\n'+'\n'.join(lines)+'\n#p Restart\n\n'


def qualified_checkpoint_resumption(source, work, frozen_sha256):
    """Validate an OldChk continuation or an exact native RWF restart."""
    manifest=work/'resumption.json'
    if not manifest.exists():return source,None
    saved=json.loads(manifest.read_text())
    checkpoint=work/'preserved_partial.chk';resume=work/'resume.gjf'
    if (saved['frozen_input_sha256']!=frozen_sha256
            or hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=saved['checkpoint_sha256']):
        raise ValueError('preserved same-point checkpoint or frozen input changed')
    original=source.read_text()
    if saved.get('kind')=='native_rwf_restart':
        if (saved['source_launch_input_sha256']!=frozen_sha256
                or hashlib.sha256((work/'preserved_partial.rwf').read_bytes()).hexdigest()!=saved['rwf_sha256']
                or hashlib.sha256((work/'preserved_partial.log').read_bytes()).hexdigest()!=saved['source_log_sha256']):
            raise ValueError('native RWF restart must preserve its frozen source job and data')
        if resume.read_text()!=native_rwf_restart_input(original):
            raise ValueError('native restart must use the stored route and original resource limits')
    else:
        expected,count=re.subn(r'^%OldChk=.*$', '%OldChk=preserved_partial.chk',original,flags=re.MULTILINE)
        if count!=1 or resume.read_text()!=expected:
            raise ValueError('checkpoint resumption may change only the OldChk line')
    if hashlib.sha256(resume.read_bytes()).hexdigest()!=saved['resumed_input_sha256']:
        raise ValueError('preserved resumption input changed')
    return resume,saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--host', choices=['Oracle', 'MAC-STUDIO', 'NEO'], required=True)
    parser.add_argument('--expected-size', type=int, choices=[100, 51, 50], default=100,
        help='explicitly authorized campaign size; original campaign remains 100')
    parser.add_argument('--dispatch', type=Path, help='execution-only host allocation; sampling identities remain frozen')
    parser.add_argument('--backend', required=True)
    parser.add_argument('--gdv', required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--defer-assignment-review', action='store_true',
        help='preserve ambiguous native results as unqualified and finish the other frozen sample points')
    args = parser.parse_args()
    root = args.campaign.resolve()
    plan = json.loads((root/'sample_plan.json').read_text())
    dispatch = json.loads(args.dispatch.read_text()) if args.dispatch else None
    hosts, assignments, workers = execution_allocation(plan, dispatch, args.host)
    if socket.getfqdn().lower() != hosts[args.host].lower():
        raise RuntimeError('host identity differs from the authorized plan')
    if plan['sample_size'] != args.expected_size or plan['states'] != 8:
        raise ValueError('the frozen authorized sample size and eight states are required')
    execution = root/'execution.json'
    if execution.exists():
        old = json.loads(execution.read_text())
        if old.get('status') == 'RUNNING':
            try:
                os.kill(old['pid'], 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError('a coordinator is already running')
    for tag, digest in plan['reference_sha256'].items():
        if hashlib.sha256((root/'references'/f'{tag}.npz').read_bytes()).hexdigest() != digest:
            raise ValueError('preserve the qualified electronic reference')
    for tag, digest in plan['seed_sha256'].items():
        if hashlib.sha256((root/'seeds'/f'{tag}.chk').read_bytes()).hexdigest() != digest:
            raise ValueError('preserve the completed source checkpoint')
    with np.load(root/'references/VAC.npz') as data:
        vacuum = data['excitation_energies_hartree'].copy()
    jobs = [row for row in plan['configurations'] if assignments[row['id']] == args.host]
    (root/'points').mkdir(exist_ok=True)
    stopped = threading.Event()
    lock = threading.Lock()
    results = {}
    reviews = {}
    write_json(execution, dict(pid=os.getpid(), status='RUNNING', host=socket.getfqdn(),
        source_commit=args.source_commit, planned=len(jobs), threads_per_job=8, workers=workers))

    def job(row):
        if stopped.is_set():
            return
        try:
            point, tag = row['id'], row['cluster']
            work = root/'points'/point
            work.mkdir(exist_ok=True)
            result = work/'result.json'
            if result.exists():
                value = json.loads(result.read_text())
                if value['input_sha256'] != row['input_sha256'] or value['status'] != 'PASS':
                    raise ValueError('saved result does not match the frozen input')
            else:
                source = root/'inputs'/f'{point}.gjf'
                if hashlib.sha256(source.read_bytes()).hexdigest() != row['input_sha256']:
                    raise ValueError('frozen sample input changed')
                executed_source,resumption=qualified_checkpoint_resumption(source,work,row['input_sha256'])
                checkpoint, log = work/'state.chk', work/'job.log'
                reused = None
                if row.get('existing_control') and not checkpoint.exists() and not log.exists():
                    previous = Path(plan['old_sampling_directory'])/'controls'
                    old_id = row['existing_control']
                    blocks = (previous/'controls.log').read_text().split('Normal termination')[:-1]
                    completed = [block for block in blocks if f'%Chk={old_id}.chk' in block]
                    inputs = (previous/'controls_Oracle.gjf').read_text().split('--Link1--')
                    originals = [block for block in inputs if f'%Chk={old_id}.chk' in block]
                    if len(completed) != 1 or len(originals) != 1:
                        raise ValueError('unique completed source control required for reuse')
                    qualify_reused_body(source.read_text(), originals[0], row['charge_count'])
                    shutil.copyfile(previous/f'{old_id}.chk', checkpoint)
                    log.write_text(completed[0]+'Normal termination\n')
                    reused = str(previous/f'{old_id}.chk')
                done = checkpoint.exists() and log.exists() and 'Normal termination' in log.read_text()
                # Execution-only redistribution may replace the Python queue
                # while a native child finishes. Adopt it rather than restart.
                if not done and (work/'launch.json').exists():
                    launch = json.loads((work/'launch.json').read_text())
                    if launch.get('frozen_input_sha256',launch['input_sha256']) != row['input_sha256']:
                        raise ValueError('active native job differs from the frozen input')
                    if launch['input_sha256']!=hashlib.sha256(executed_source.read_bytes()).hexdigest():
                        raise ValueError('active native checkpoint-resumption input changed')
                    while True:
                        if log.exists() and 'Normal termination' in log.read_text():
                            done = checkpoint.exists()
                            break
                        try:
                            os.kill(launch['pid'], 0)
                        except ProcessLookupError:
                            break
                        command = subprocess.check_output(['ps', '-p', str(launch['pid']), '-o', 'args='], text=True)
                        if 'gdv' not in command.lower():
                            raise ValueError('saved native PID no longer identifies GDV')
                        time.sleep(10)
                fresh_restart=(resumption is not None and resumption.get('kind')=='native_rwf_restart'
                    and checkpoint.exists()and log.exists()and(work/'restart.rwf').exists()
                    and hashlib.sha256(checkpoint.read_bytes()).hexdigest()==resumption['checkpoint_sha256']
                    and hashlib.sha256(log.read_bytes()).hexdigest()==resumption['source_log_sha256']
                    and hashlib.sha256((work/'restart.rwf').read_bytes()).hexdigest()==resumption['rwf_sha256'])
                if not done and not fresh_restart and (checkpoint.exists() or (log.exists() and log.stat().st_size)):
                    raise RuntimeError('preserve partial work and resume explicitly: '+point)
                if not done:
                    scratch = work/'scratch'
                    scratch.mkdir(exist_ok=True)
                    env = dict(os.environ, GAUSS_SCRDIR=str(scratch), OMP_NUM_THREADS='8',
                               MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='2')
                    if args.host == 'MAC-STUDIO':
                        env.setdefault('GAUSS_EXEDIR', str(Path(args.gdv).parent))
                    with executed_source.open('rb') as inp, log.open('ab'if fresh_restart else'wb') as out:
                        child = subprocess.Popen([args.backend], stdin=inp, stdout=out,
                            stderr=subprocess.STDOUT, cwd=work, env=env)
                        write_json(work/'launch.json', dict(pid=child.pid, frame_index=row['frame_index'],
                            input_sha256=hashlib.sha256(executed_source.read_bytes()).hexdigest(),
                            frozen_input_sha256=row['input_sha256'],host=socket.getfqdn()))
                        code = child.wait()
                    if code or 'Normal termination' not in log.read_text():
                        raise RuntimeError('native GDV did not complete: '+point)
                data = read_gdv_tda_checkpoint(checkpoint, work/'export', gdv_executable=args.gdv)
                from matrix_gaussian.fchk import _read_fchk_blocks
                blocks = _read_fchk_blocks(work/'export/reference.fchk')
                charge_self = re.findall(r'Self energy of the charges\s*=\s*([-+0-9.DEded]+)', log.read_text())
                if not charge_self:
                    raise ValueError('native external-charge self energy is required for ground-state bookkeeping')
                self_energy = float(charge_self[-1].replace('D', 'E').replace('d', 'e'))
                with np.load(root/'references'/f'{tag}.npz') as original:
                    ref = {key: original[key] for key in original.files}
                np.testing.assert_allclose(data['coordinates_bohr'], ref['coordinates_bohr'], atol=1e-8, rtol=0)
                if len(data['amplitudes']) != 8:
                    raise ValueError('all eight converged native roots are required')
                oi, va = np.unique(ref['occupied']), np.unique(ref['virtual'])
                oi2, va2 = np.unique(data['occupied']), np.unique(data['virtual'])
                cross = ref['coefficients'].T @ data['overlap'] @ data['coefficients']
                score = abs(tda_transition_overlaps(
                    ref['amplitudes'].reshape(8, len(oi), len(va)),
                    data['amplitudes'].reshape(8, len(oi2), len(va2)),
                    cross[np.ix_(oi, oi2)], cross[np.ix_(va, va2)]))
                order = assign_pmm_roots(score)
                value = dict(status='PASS', id=point, cluster=tag, replica=row['replica'],
                    frame_index=row['frame_index'], weight=row['weight'],
                    input_sha256=row['input_sha256'], checkpoint_sha256=data['report']['native_checkpoint_sha256'],
                    source_commit=args.source_commit, host=socket.getfqdn(), states={})
                value['reused_completed_control'] = reused
                if resumption is not None:value['checkpoint_resumption']=resumption
                value['ground_state'] = dict(
                    native_scf_energy_hartree=float(blocks['SCF Energy']),
                    external_charge_self_energy_hartree=self_energy,
                    solute_in_charge_field_energy_hartree=float(blocks['SCF Energy'])-self_energy,
                    charge_self_energy_source='native GDV printed value; independently checked in reweighting analysis')
                for state, index in [('La', 0), ('Lb', 1)]:
                    matched = int(order[index])
                    overlap, margin = qualify_state_root(point, state, score[index], matched)
                    energy = float(data['excitation_energies_hartree'][matched])
                    value['states'][state] = dict(excitation_ev=energy*EV,
                        shift_ev=(energy-float(vacuum[index]))*EV,
                        fluctuation_ev=(energy-float(ref['excitation_energies_hartree'][index]))*EV,
                        matched_root=matched+1, transition_density_overlap=overlap, assignment_margin=margin)
                write_json(result, value)
            with lock:
                results[point] = value
                write_json(root/'results.json', dict(status='COMPLETE' if len(results) == len(jobs) else 'RUNNING',
                    host=args.host, completed=len(results), planned=len(jobs),
                    results=sorted(results.values(), key=lambda item:item['id'])))
                print(json.dumps(dict(id=point, status='PASS', completed=len(results),
                    states=value['states'])), flush=True)
        except AssignmentReviewRequired as exc:
            if not args.defer_assignment_review:
                stopped.set()
                raise
            report = dict(exc.details, input_sha256=row['input_sha256'],
                checkpoint_sha256=data['report']['native_checkpoint_sha256'],
                cluster=tag, source_commit=args.source_commit)
            write_json(work/'assignment_review.json', report)
            with lock:
                reviews[point] = report
            print(json.dumps(report), flush=True)
        except Exception:
            stopped.set()
            raise

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(job, jobs))
        status = 'ASSIGNMENT_REVIEW_REQUIRED' if reviews else 'COMPLETE'
        write_json(root/'results.json', dict(status=status, host=args.host,
            completed=len(results), planned=len(jobs), native_completed=len(results)+len(reviews),
            assignment_reviews=sorted(reviews),
            results=sorted(results.values(), key=lambda item:item['id'])))
        write_json(execution, dict(status=status, host=socket.getfqdn(),
            source_commit=args.source_commit, completed=len(results), planned=len(jobs),
            native_completed=len(results)+len(reviews), assignment_reviews=sorted(reviews)))
    except Exception as exc:
        write_json(execution, dict(status='STOPPED_FOR_QUALIFICATION', host=socket.getfqdn(),
            source_commit=args.source_commit, error=str(exc), completed=len(results)))
        raise


if __name__ == '__main__':
    main()
