"""Frozen native Gaussian checkpoint handoffs without resetting orbitals."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys


def _sha(path):
    # Native response RWFs can be tens of gigabytes; keep hashing bounded.
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def _belongs(command,workdir):
    root=Path(workdir).resolve()
    paths=[Path(arg).resolve() for arg in shlex.split(command) if arg.startswith('/')]
    return any(path!=root and path.is_relative_to(root) for path in paths)


def _terminal(workdir,authorized_host,*,allow_incomplete=False):
    if socket.getfqdn().casefold()!=authorized_host.casefold():
        raise RuntimeError('checkpoint handoff requires the authorized compute host')
    text=(Path(workdir)/'gauin.log').read_text(errors='replace')
    if not allow_incomplete and not re.search(r'(?:Normal|Error) termination',text):
        raise RuntimeError('a producer-free snapshot requires a terminal Gaussian log')
    commands=subprocess.check_output(['ps','-axo','command='],text=True).splitlines()
    if any(re.search(r'/l\d+\.exe\b',cmd) and _belongs(cmd,workdir) for cmd in commands):
        raise RuntimeError('a native producer still owns the terminal checkpoint directory')


def _job_process(workdir,pid,authorized_host):
    if socket.getfqdn().casefold()!=authorized_host.casefold():
        raise RuntimeError('checkpoint handoff requires the authorized compute host')
    command=subprocess.check_output(['ps','-p',str(pid),'-o','command='],text=True).strip()
    state=subprocess.check_output(['ps','-p',str(pid),'-o','stat='],text=True).strip()
    # Compute hosts can expose the same files through /home and /local/home.
    # Compare resolved argument paths, retaining the exact-directory guard.
    if not _belongs(command,workdir):
        raise RuntimeError('native process does not belong to the requested Gaussian directory')
    if 'T' in state:
        raise RuntimeError('preserve a process that was already suspended')
    return command


def _iteration(workdir):
    text=(Path(workdir)/'gauin.log').read_text(errors='replace')
    values=re.findall(r'ITN=\s*(\d+)\s+MaxIt=',text)
    return int(values[-1]) if values else 0


def snapshot_native_checkpoint(workdir,pid,snapshot_directory,*,authorized_host,
        allow_incomplete_orphan=False):
    """Briefly freeze one identified process and retain its complete native files.

    PostMC/ChkSCF updates the checkpoint after each accepted orbital step.
    The producer is always resumed, including when a copy or validation fails.
    A later handoff must independently prove that this snapshot is still current.
    A missing producer requires a terminal log unless the caller explicitly
    requests preservation of an incomplete orphan. That exception never marks
    the calculation complete and still rejects a directory with a live producer.
    """
    workdir=Path(workdir).resolve();out=Path(snapshot_directory).resolve()
    if pid is None:
        _terminal(workdir,authorized_host,allow_incomplete=allow_incomplete_orphan)
        command=None
    else:
        if allow_incomplete_orphan:raise ValueError('orphan permission requires no active producer')
        command=_job_process(workdir,pid,authorized_host)
    if out.exists():raise ValueError('never overwrite a native checkpoint snapshot')
    out.mkdir(parents=True)
    if pid is not None:os.kill(pid,signal.SIGSTOP)
    try:
        for name in ('state.chk','state.rwf','gauin.gjf','gauin.log'):
            source=workdir/name
            if not source.exists():raise FileNotFoundError(source)
            args=['cp','-c'] if sys.platform=='darwin' else ['cp','--reflink=auto']
            subprocess.run(args+[str(source),str(out/name)],check=True)
        record=dict(schema='matrix.gaussian.native_checkpoint_snapshot.v1',host=socket.getfqdn(),
            source_workdir=str(workdir),active_pid=pid,source_command=command,snapshot_directory=str(out),
            allow_incomplete_orphan=allow_incomplete_orphan,
            checkpoint_path=str(out/'state.chk'),checkpoint_sha256=_sha(out/'state.chk'),
            source_input_sha256=_sha(out/'gauin.gjf'),last_completed_iteration=_iteration(out),
            frozen_files={name:_sha(out/name) for name in ('state.chk','state.rwf','gauin.gjf','gauin.log')})
    finally:
        if pid is not None:os.kill(pid,signal.SIGCONT)
    (out/'snapshot.json').write_text(json.dumps(record,indent=2)+'\n')
    return record


def stop_only_if_snapshot_is_current(record,*,successor_input,authorized_host):
    """Stop the predecessor only after validation of an unchanged current snapshot."""
    from .jobs import validate_gaussian_input_route_policy
    successor=Path(successor_input)
    validate_gaussian_input_route_policy(successor)
    root=Path(record['source_workdir']);pid=record['active_pid']
    if pid is None:_terminal(root,authorized_host,allow_incomplete=record.get('allow_incomplete_orphan',False))
    else:
        _job_process(root,pid,authorized_host)
        os.kill(pid,signal.SIGSTOP)
    try:
        valid=(_sha(root/'state.chk')==record['checkpoint_sha256']
            and _sha(root/'gauin.gjf')==record['source_input_sha256']
            and _iteration(root)==record['last_completed_iteration'])
        if valid and pid is not None:os.kill(pid,signal.SIGTERM)
    finally:
        if pid is not None:os.kill(pid,signal.SIGCONT)
    return valid


def qualify_native_restart_checkpoint(checkpoint, output, *, rwfdump_executable):
    """Inspect the exact intermediate MO record without changing the checkpoint.

    Gaussian's I8/R8 restart record contains sixteen integer header words,
    two orbital-energy vectors, then the spin-resolved AO coefficients.
    Hexadecimal dumping preserves every bit; no rounded printed MO is read.
    The saved basis and geometry remain in this same record for Guess=Restart.
    """
    import numpy as np
    checkpoint=Path(checkpoint);output=Path(output)
    before=_sha(checkpoint)
    subprocess.run([str(rwfdump_executable),'-notab',str(checkpoint),str(output),'634H'],
        check=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    text=output.read_text()
    match=re.search(r'Dump of file\s+634 length\s+(\d+) \(read left to right\):',text)
    if match is None:raise ValueError('native checkpoint lacks intermediate restart record 634')
    tokens=text[match.end():].split()
    if len(tokens)!=int(match.group(1)) or any(not re.fullmatch('[0-9A-Fa-f]{1,16}',x) for x in tokens):
        raise ValueError('incomplete native I8/R8 intermediate restart record')
    words=np.asarray([int(x,16) for x in tokens],dtype=np.uint64)
    nbas,nmo,nspin,lmol,lbas=map(int,words[:5])
    if not (nbas>=nmo>0 and nspin in (1,2) and lmol>0 and lbas>0):
        raise ValueError('invalid native intermediate basis/geometry dimensions')
    start=16+2*nmo;stop=start+nspin*nbas*nmo
    if stop+lmol+lbas>len(words):raise ValueError('truncated native intermediate orbitals')
    coefficients=words[start:stop].view(np.float64)
    if not np.all(np.isfinite(coefficients)) or not np.any(coefficients):
        raise ValueError('invalid native intermediate MO coefficients')
    if _sha(checkpoint)!=before:raise RuntimeError('restart inspection modified its checkpoint')
    return dict(record_number=634,nbasis=nbas,nmo=nmo,nspin=nspin,
        saved_molecule_words=lmol,saved_basis_words=lbas,checkpoint_sha256=before,
        intermediate_mo_sha256=hashlib.sha256(coefficients.tobytes()).hexdigest(),
        required_guess='Restart',native_basis_and_frame_preserved=True)
