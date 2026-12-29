"""Migrate one legacy response only after a fully qualified frequency is saved.

Uses the existing persistent-job process identity and atomic I/O owners. No
SCF, parameter change, result deletion or automatic recovery loop is introduced.
The caller supplies the authorized replacement command after --.
"""
from pathlib import Path
import argparse,json,os,signal,subprocess,time,zipfile
import numpy as np
from matrix_core.atomic_io import atomic_copy,atomic_json_write
from matrix_core.persistent_job import process_start
from matrix_pyscf.response_checkpoint import exclusive_response_run


def frequency_ready(directory,number):
    directory=Path(directory)
    try:
        with np.load(directory/f'solution-{number}.npz',allow_pickle=False) as data:
            residual=float(data['relative_residual']);fingerprint=str(data['reference_sha256'])
        with np.load(directory/'reference-orbitals.npz',allow_pickle=False) as data:
            expected=str(data['reference_sha256'])
        with np.load(directory/f'field-{number}.npz',allow_pickle=False) as data:
            fields=data['fields']
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):return False
    return bool(np.isfinite(residual) and 0<=residual<=1e-9 and fingerprint==expected
                and fields.shape==(3,3) and np.isfinite(fields).all())


def migrate(args,command):
    if os.uname().nodename.casefold()!=args.compute_host.casefold():raise RuntimeError('Compute-host identity mismatch')
    directory=args.directory.resolve();identity=process_start(args.pid)
    if not identity:raise RuntimeError('Legacy process is absent; refuse blind relaunch')
    current=subprocess.check_output(['ps','-ww','-p',str(args.pid),'-o','command='],text=True)
    if args.expected_command not in current:raise RuntimeError('Legacy command identity differs')
    if not command or not all(isinstance(s,str) and s for s in command):raise ValueError('Explicit replacement argument vector required')
    start=time.monotonic()
    while not frequency_ready(directory,args.frequency):
        if process_start(args.pid)!=identity:raise RuntimeError('Legacy process ended; no automatic relaunch')
        if time.monotonic()-start>args.timeout:raise TimeoutError('Legacy frequency remains incomplete; process unchanged')
        time.sleep(args.poll)
    paused=False;terminated=False
    try:
        if process_start(args.pid)!=identity:raise RuntimeError('Legacy PID identity changed')
        os.kill(args.pid,signal.SIGSTOP);paused=True
        if not frequency_ready(directory,args.frequency):raise RuntimeError('Saved frequency changed before migration')
        archive=directory/('before-runtime-control-'+str(time.time_ns()));archive.mkdir()
        for path in directory.iterdir():
            if path.is_file() and path.suffix in ('.npz','.json'):
                atomic_copy(path,archive/path.name)
        if args.old_log is not None:atomic_copy(args.old_log,archive/'previous-output.log')
        record=dict(previous_pid=args.pid,previous_process_start=identity,frequency=args.frequency,
                    preserved_directory=str(archive),replacement_command=command,new_scf=False,
                    thresholds_changed=False,method_changed=False)
        atomic_json_write(archive/'migration.json',record,allow_nan=False)
        os.kill(args.pid,signal.SIGTERM);os.kill(args.pid,signal.SIGCONT);paused=False
        for _ in range(50):
            if process_start(args.pid)!=identity:break
            status=subprocess.check_output(['ps','-p',str(args.pid),'-o','stat='],text=True).strip()
            if status.startswith('Z'):break
            time.sleep(.1)
        else:raise RuntimeError('Legacy process has not exited; refuse a second producer')
        terminated=True
        args.new_log.parent.mkdir(parents=True,exist_ok=True)
        with args.new_log.open('ab') as log:
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        record.update(replacement_pid=child.pid,replacement_process_start=process_start(child.pid))
        atomic_json_write(directory/'runtime-migration.json',record,allow_nan=False)
        return record
    finally:
        if paused and not terminated and process_start(args.pid)==identity:os.kill(args.pid,signal.SIGCONT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compute-host',required=True);parser.add_argument('--pid',type=int,required=True)
    parser.add_argument('--expected-command',required=True);parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--frequency',type=int,default=0);parser.add_argument('--old-log',type=Path)
    parser.add_argument('--new-log',type=Path,required=True);parser.add_argument('--poll',type=float,default=2)
    parser.add_argument('--timeout',type=float,default=21600);parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args();command=args.command[1:] if args.command[:1]==['--'] else args.command
    if args.poll<=0 or args.timeout<=0 or args.frequency<0:parser.error('Positive timing budgets and nonnegative frequency required')
    with exclusive_response_run(args.directory/'migration-control'):
        print(json.dumps(migrate(args,command),indent=2),flush=True)


if __name__=='__main__':main()
