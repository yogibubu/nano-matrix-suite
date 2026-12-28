"""Run only the explicitly approved excited-state optimization/frequency input on Oracle."""
import datetime, hashlib, json, os, socket, subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('verified Oracle required')
request=json.loads((root/'request.json').read_text())
source=root/request['input_file']
route=next(line for line in source.read_text().splitlines() if line.startswith('#'))
if route!=request['approved_route'] or route not in ('#p B3LYP/6-31+G(d) TD=(Singlets,Root=1) Opt Freq','#p B3LYP/6-31+G(d) TD=(Singlets,Root=2) Opt Freq') or request['status']!='approved':raise RuntimeError('input not approved')
status=root/'execution.json'
if status.exists():raise RuntimeError('preserve existing execution/checkpoint; inspect before resuming')
meta=dict(host=socket.getfqdn(),started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),route=route,status='running',pid=os.getpid(),memory_gb=128,threads=32)
status.write_text(json.dumps(meta,indent=2)+'\n')
scratch=root/'scratch';scratch.mkdir(exist_ok=True)
gdv=Path('/home/enzo/gaussian_versions/gdv.j32/gdv')
exedir=':'.join(str(gdv/p) for p in ['bsd','local','extras','.'])
env=dict(os.environ,GAUSS_EXEDIR=exedir,GAUSS_SCRDIR=str(scratch),GDVBASIS=str(gdv/'basis'),LD_LIBRARY_PATH=exedir+':'+os.environ.get('LD_LIBRARY_PATH',''),PATH=exedir+':'+os.environ['PATH'])
with (root/'driver.log').open('wb') as out:
 result=subprocess.run([str(gdv/'gdv'),source.name],cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT)
log=source.with_suffix('.log')
text=log.read_text(errors='replace') if log.exists() else ''
meta.update(returncode=result.returncode,status='completed' if result.returncode==0 and 'Normal termination of Gaussian' in text else 'failed',finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
if meta['status']=='completed':
 with (root/'formchk.log').open('wb') as out:
  f=subprocess.run([str(gdv/'formchk'),request['checkpoint'],str(Path(request['checkpoint']).with_suffix('.fchk'))],cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT)
 meta['formchk_returncode']=f.returncode
status.write_text(json.dumps(meta,indent=2)+'\n')
