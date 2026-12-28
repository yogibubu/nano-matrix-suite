"""Retain external-program interchange files before their normal cleanup."""
import argparse,hashlib,json,shutil,socket,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--pattern',nargs='+',required=True)
    p.add_argument('--log',type=Path,required=True)
    p.add_argument('--success-marker',required=True)
    p.add_argument('--expected-host',required=True)
    p.add_argument('--maximum-seconds',type=float,default=3600)
    a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    a.output.mkdir(parents=True,exist_ok=True);seen={};started=time.monotonic();status='deadline'
    while time.monotonic()-started<a.maximum_seconds:
        for pattern in a.pattern:
            for path in a.directory.glob(pattern):
                if not path.is_file():continue
                try:
                    stat=path.stat();key=(stat.st_size,stat.st_mtime_ns)
                    if key!=seen.get(path.name):
                        target=a.output/path.name;shutil.copy2(path,target);seen[path.name]=key
                except FileNotFoundError:pass
        text=a.log.read_text(errors='replace') if a.log.exists() else ''
        if a.success_marker in text:status='completed';break
        if 'ORCA finished by error termination' in text:status='external-failed';break
        time.sleep(.1)
    result=dict(host=socket.getfqdn(),status=status,files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.output.iterdir() if p.is_file()},external_program_modified=False,new_electronic_jobs=0)
    (a.output/'capture.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
