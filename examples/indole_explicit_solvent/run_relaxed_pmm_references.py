#!/usr/bin/env python3
"""Finite KeyMaker reference-only GDV campaign; no snapshot QM acquisition.

Acquire one 24-state bank per authorized reference, then relaxed densities for
all its states. Prefixes 8/16/24 share the same eigenstate bank. Native jobs are
resumed by retaining completed outputs; partial outputs are never overwritten.
"""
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

import numpy as np
from scipy.optimize import linear_sum_assignment
from matrix_apoc.pmm import tda_transition_overlaps, assign_pmm_roots
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_gaussian.scf_checkpoint import overlap_from_complete_orbitals
from matrix_link.electronic_pmm import read_gdv_tda_checkpoint, read_gdv_relaxed_density

ALLOWED = {'VAC', 'PCM', 'C001', 'C002', 'C003', 'C004', 'C005', 'C006'}


def make_input(template, old_checkpoint, new_checkpoint, root, *, pcm=False, threads=8):
    if not 1 <= root <= 24:
        raise ValueError('the finite acquisition contains 24 states only')
    lines = [s for s in template.splitlines() if not s.lower().startswith('%oldchk=')]
    lines.insert(0, '%OldChk='+str(old_checkpoint))
    for i, line in enumerate(lines):
        if line.lower().startswith('%chk='):
            lines[i] = '%Chk='+str(new_checkpoint)
        elif line.lower().startswith('%nprocshared='):
            lines[i] = f'%NProcShared={threads}'
        elif line.startswith('#'):
            if ('IOp(3/76=0800002000)' not in line or 'Conver=10,MaxCycle=100' not in line
                    or re.search(r'\b(?:Opt|Freq|Force)\b', line, re.I)):
                raise ValueError('the qualified fixed-geometry H20 route is required')
            options = 'Read,Singlets,NStates=24,Root='+str(root)+',Conver=8'
            if pcm:
                options += ',NonEqSolv'
                line += ' SCRF=(IEFPCM,Solvent=Water)'
            line = re.sub(r'TDA=\([^)]*\)', 'TDA=('+options+')', line)
            lines[i] = line+' Guess=Read Density=Current'
    return '\n'.join(lines)+'\n\n'


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n'); temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign', type=Path)
    p.add_argument('--backend', required=True)
    p.add_argument('--gdv', required=True)
    p.add_argument('--source-commit', required=True)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args(); folder = args.campaign.resolve()
    plan = json.loads((folder/'plan.json').read_text())
    if socket.getfqdn() != plan['compute_host']:
        raise RuntimeError('compute host does not match the authorized plan')
    if set(plan['references']) != ALLOWED or plan['state_prefixes'] != [8, 16, 24]:
        raise ValueError('reference allowlist or finite state bank differs')
    if not 1 <= args.workers <= plan['concurrent_jobs']:
        raise ValueError('worker count exceeds the recorded resource budget')
    execution = folder/'execution.json'
    if execution.exists():
        previous = json.loads(execution.read_text())
        if previous.get('status') == 'RUNNING':
            try:
                os.kill(previous['pid'], 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError('the reference campaign is already running')
    basis = dict(np.load(folder/'basis/basis.npz', allow_pickle=False))
    old = dict(np.load(folder/'basis/vacuum_reference.npz', allow_pickle=False))
    slots = plan['references']
    stopped = threading.Event()
    write_json(folder/'execution.json', dict(pid=os.getpid(), host=socket.getfqdn(),
        source_commit=args.source_commit, status='RUNNING', new_snapshot_qm_jobs=0))

    def native_job(tag, root):
        if tag not in ALLOWED:
            raise ValueError('QM on additional snapshots is forbidden')
        work = folder/tag/f'root_{root:02d}'; work.mkdir(parents=True, exist_ok=True)
        template_path = folder/'templates'/f'{tag}.gjf'
        if hashlib.sha256(template_path.read_bytes()).hexdigest() != slots[tag]['template_sha256']:
            raise ValueError('the qualified fixed-geometry input changed')
        completed = work/'qualified.json'
        if completed.exists():
            certificate = json.loads(completed.read_text())
            if certificate['reference'] != tag or certificate['root'] != root or not (work/'density.npz').exists():
                raise ValueError('incomplete or mismatched completed reference artifacts')
            return certificate
        checkpoint = work/'state.chk'; log = work/'job.log'
        native_done = checkpoint.exists() and log.exists() and 'Normal termination' in log.read_text()
        if not native_done and (checkpoint.exists() or (log.exists() and log.stat().st_size)):
            raise RuntimeError(f'preserve partial work and resume explicitly: {work}')
        seed = folder/'seeds'/f'{tag}.chk' if root == 1 else folder/tag/'root_01/state.chk'
        if not seed.exists():
            raise FileNotFoundError(f'completed source checkpoint unavailable: {seed}')
        expected = (slots[tag]['seed_sha256'] if root == 1 else
                    json.loads((folder/tag/'root_01/qualified.json').read_text())['checkpoint_sha256'])
        if hashlib.sha256(seed.read_bytes()).hexdigest() != expected:
            raise ValueError('the completed source checkpoint differs from its qualified fingerprint')
        template = template_path.read_text()
        text = make_input(template, seed, checkpoint, root, pcm=tag == 'PCM', threads=plan['threads_per_job'])
        inp = work/'job.gjf'
        if native_done:
            if not inp.exists() or inp.read_text() != text:
                raise ValueError('completed native job input differs; preserve its checkpoint')
        else:
            inp.write_text(text)
        scratch = work/'scratch'; scratch.mkdir(exist_ok=True)
        env = dict(os.environ, GAUSS_SCRDIR=str(scratch),
            OMP_NUM_THREADS=str(plan['threads_per_job']),
            MKL_NUM_THREADS=str(plan['threads_per_job']))
        if not native_done:
            if stopped.is_set():
                raise RuntimeError('reference acquisition stopped before launching another job')
            with inp.open('rb') as source, log.open('wb') as output:
                child = subprocess.Popen([args.backend], stdin=source, stdout=output,
                    stderr=subprocess.STDOUT, cwd=work, env=env)
                write_json(work/'launch.json', dict(pid=child.pid, root=root, reference=tag,
                    input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest()))
                code = child.wait()
            if code or 'Normal termination' not in log.read_text():
                raise RuntimeError(f'native GDV reference did not complete: {work}')
        data = read_gdv_tda_checkpoint(checkpoint, work/'export', gdv_executable=args.gdv)
        if len(data['amplitudes']) != 24:
            raise ValueError('the reference did not supply all 24 states')
        if data['report']['selected_root'] != root or 'l1002.exe' not in log.read_text():
            raise ValueError('native selected state or analytic density-response step is missing')
        np.testing.assert_allclose(data['coordinates_bohr'], basis['coordinates_bohr'], atol=1e-7, rtol=0)
        s = overlap_from_complete_orbitals(data['coefficients'])
        np.testing.assert_allclose(s, basis['overlap_native'], atol=2e-6, rtol=0)
        state_overlap = 1.
        if root != 1:
            with np.load(folder/tag/'root_01/density.npz') as seed_data:
                base_c, base_x = seed_data['coefficients'], seed_data['amplitudes']
            oi, va = np.unique(data['occupied']), np.unique(data['virtual'])
            cross = base_c.T @ s @ data['coefficients']
            fingerprints = abs(tda_transition_overlaps(
                base_x.reshape(24,len(oi),len(va)),
                data['amplitudes'].reshape(24,len(oi),len(va)),
                cross[np.ix_(oi,oi)],cross[np.ix_(va,va)]))
            assignment = assign_pmm_roots(fingerprints)
            state_overlap = float(fingerprints[root-1,root-1])
            margin = state_overlap-float(np.delete(fingerprints[root-1],root-1).max())
            if assignment[root-1] != root-1 or state_overlap < .70 or margin < .05:
                raise ValueError('relaxed-density state no longer matches the shared 24-state bank')
        density, certificate = read_gdv_relaxed_density(work/'export/reference.faf', s, plan['electron_number'])
        # Native current-density dipoles qualify the property density independently.
        b = _read_fchk_blocks(work/'export/reference.fchk')
        if 'Dipole Moment' not in b:
            raise ValueError('native current-density dipole is missing')
        mu = np.einsum('a,ak->k', basis['atomic_numbers'], data['coordinates_bohr'])
        mu -= np.einsum('ij,kji->k', density, basis['position_native'])
        printed = np.asarray(b['Dipole Moment'])
        candidates = [mu]
        # Charge input may include a constant external-charge dipole in reporting.
        body = text.split('\n0 1\n', 1)[1].splitlines()
        k = len(data['coordinates_bohr'])
        while k < len(body) and not body[k].strip():
            k += 1
        bath = []
        if ' Charge' in text.split('\n\n', 1)[0]:
            while k < len(body) and body[k].strip():
                bath.append(list(map(float, body[k].split()))); k += 1
        if bath:
            bath = np.array(bath)
            candidates.append(mu+np.einsum('p,pk->k', bath[:, 3], bath[:, :3]/.529177210903))
        errors = [float(np.max(abs(value-printed))) for value in candidates]
        if min(errors) > 2e-6:
            raise ValueError(f'native relaxed-density dipole mismatch: {errors}')
        co = data['coefficients']
        ground = 2*co[:, :data['report']['occupied']] @ co[:, :data['report']['occupied']].T
        np.savez_compressed(work/'density.npz', relaxed_density_native=density,
            ground_density_native=ground, excitation_energies_hartree=data['excitation_energies_hartree'],
            **{name:data[name] for name in ['coefficients','amplitudes','occupied','virtual']})
        certificate.update(reference=tag, root=root, states=24,
            checkpoint_sha256=data['report']['native_checkpoint_sha256'],
            state_bank_overlap=state_overlap, geometry_and_state_identity_qualified=True,
            current_dipole_max_residual_au=min(errors), input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
        if root == 1:
            left = old['amplitudes'].reshape(8, len(np.unique(old['occupied'])), len(np.unique(old['virtual'])))
            right = data['amplitudes'].reshape(24, left.shape[1], left.shape[2])
            cross = old['coefficients'].T @ s @ co
            oi, va = np.unique(old['occupied']), np.unique(old['virtual'])
            score = abs(tda_transition_overlaps(left, right, cross[np.ix_(oi,oi)], cross[np.ix_(va,va)]))
            rows, columns = linear_sum_assignment(score[:2], maximize=True)
            targets = {'La':int(columns[0])+1, 'Lb':int(columns[1])+1}
            for row, column in zip(rows, columns):
                other = np.delete(score[row], column)
                if score[row,column] < .70 or score[row,column]-other.max() < .05:
                    raise ValueError('La/Lb identity is ambiguous in the expanded reference')
            certificate['target_roots'] = targets
        write_json(completed, certificate)
        print(json.dumps(certificate), flush=True)
        return certificate

    def job(tag, root):
        if stopped.is_set():
            raise RuntimeError('reference acquisition stopped at a qualification gate')
        try:
            return native_job(tag, root)
        except Exception:
            stopped.set()
            raise

    # The first native reference must qualify before any wider acquisition.
    try:
        bank = {'VAC':job('VAC', 1)}
        others = [tag for tag in slots if tag != 'VAC']
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            values = list(executor.map(lambda tag:job(tag,1), others))
            bank.update(zip(others, values))
            # Target densities first, then the complete nested state spaces.
            target_jobs = [(tag, r) for tag in slots
                for r in dict.fromkeys(bank[tag]['target_roots'].values()) if r != 1]
            list(executor.map(lambda item:job(*item), target_jobs))
            for count in plan['state_prefixes']:
                needed = [(tag,r) for tag in slots for r in range(1,count+1)
                          if not (folder/tag/f'root_{r:02d}/qualified.json').exists()]
                list(executor.map(lambda item:job(*item), needed))
                write_json(folder/f'states_{count}_complete.json', dict(states=count,
                    references=list(slots), status='DENSITIES_ACQUIRED_NOT_YET_SPECTRALLY_QUALIFIED'))
        write_json(folder/'execution.json', dict(status='REFERENCE_DENSITIES_COMPLETE',
            source_commit=args.source_commit, host=socket.getfqdn(), new_snapshot_qm_jobs=0))
    except Exception as exc:
        write_json(folder/'execution.json', dict(status='STOPPED_FOR_QUALIFICATION',
            error=str(exc), source_commit=args.source_commit, host=socket.getfqdn(), new_snapshot_qm_jobs=0))
        raise


if __name__ == '__main__':
    main()
