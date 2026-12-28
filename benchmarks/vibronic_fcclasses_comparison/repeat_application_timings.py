"""Interleave repeated native/FCclasses cold processes from immutable inputs."""
import argparse,hashlib,json,os,platform,shutil,socket
from pathlib import Path
from matrix_core.process_timing import time_process
import numpy as np


def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path)
 p.add_argument('--native',type=Path,required=True);p.add_argument('--fcclasses',type=Path,required=True);p.add_argument('--repeats',type=int,default=9);p.add_argument('--expected-host',required=True);p.add_argument('--cases',nargs='+',required=True);a=p.parse_args()
 if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
 if a.repeats<2:raise ValueError('At least two repetitions required')
 a.output.mkdir(parents=True,exist_ok=True)
 names=a.cases
 if len(set(names))!=len(names) or any(Path(n).name!=n or n in ('.','..') for n in names):raise ValueError('Unique case directory names required')
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 rows=[]
 for repeat in range(a.repeats):
  cases=names[repeat%len(names):]+names[:repeat%len(names)]
  if repeat%2:cases=cases[::-1]
  for name in cases:
   source=a.root/name/'physical-input'
   for program in (('native','FCclasses3') if repeat%2==0 else ('FCclasses3','native')):
    folder=a.output/name/f'{program}-{repeat+1}';folder.mkdir(parents=True,exist_ok=True);record=folder/'timing.json'
    if record.exists():rows.append(json.loads(record.read_text()));continue
    for f in ('freq1.dat','freq2.dat','dusch.dat','disp.dat','eldip.dat','fcc.inp'):shutil.copy2(source/f,folder/f)
    command=[str(a.native.resolve()),str((source/'native.dat').resolve()),str(folder.resolve()/'result')] if program=='native' else [str(a.fcclasses.resolve()),'fcc.inp']
    with (folder/'console.log').open('w') as log:
     timing=time_process(command,cwd=folder,env=env,stdout=log,timeout_seconds=180)
    row=dict(case=name,repeat=repeat+1,program=program,wall_seconds=timing.wall_seconds,load_average=os.getloadavg(),physical_input_sha256=sha(source/'native.dat') if program=='native' else sha(source/'fcc.inp'))
    if program=='native':
     d=json.loads((folder/'result-result.json').read_text());row['native_internal_seconds']=d['seconds_including_input_and_spectral_export'];row['startup_and_dispatch_seconds']=row['wall_seconds']-row['native_internal_seconds'];row['native_execution']=d
    elif 'FCclasses finished' not in (folder/'fcc.out').read_text():raise RuntimeError('Incomplete FCclasses job')
    record.write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
  print('finished repeat',repeat+1,flush=True)
 summaries={}
 for name in names:
  summaries[name]={}
  for program in ('native','FCclasses3'):
   chosen=[r for r in rows if r['case']==name and r['program']==program];values=np.array([r['wall_seconds'] for r in chosen])
   s=dict(median_seconds=float(np.median(values)),minimum_seconds=float(values.min()),maximum_seconds=float(values.max()),quartiles_seconds=np.quantile(values,[.25,.75]).tolist(),samples_seconds=values.tolist())
   if program=='native':s.update(internal_median_seconds=float(np.median([r['native_internal_seconds'] for r in chosen])),startup_dispatch_median_seconds=float(np.median([r['startup_and_dispatch_seconds'] for r in chosen])))
   summaries[name][program]=s
  summaries[name]['ratio']=summaries[name]['FCclasses3']['median_seconds']/summaries[name]['native']['median_seconds']
 report=dict(schema='sati.application_window.interleaved_timing.v1',host=socket.getfqdn(),platform=platform.platform(),threads=1,repeats=a.repeats,exclusive_host=False,prepared_inputs_unchanged=True,new_electronic_jobs=0,native_executable_sha256=sha(a.native),fcclasses_executable_sha256=sha(a.fcclasses),rows=rows,cases=summaries,blocking_wait_with_separate_watchdog=True,scope='Cold executable process from prepared physical files to complete spectral export; no Python startup is included; native internal timing is separately recorded.')
 (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
