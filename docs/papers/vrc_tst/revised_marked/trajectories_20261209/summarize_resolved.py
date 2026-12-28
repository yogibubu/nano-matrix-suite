"""Report incomplete/failed trajectory ensembles without censoring them."""
import argparse,hashlib,json,socket
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--steps',type=int,default=4096);p.add_argument('--dt',type=float,default=.125);p.add_argument('--propagation',type=Path);p.add_argument('--additional',nargs=2,action='append',default=[],metavar=('LAUNCH_FOLDER','PROPAGATION_FOLDER'));p.add_argument('--energy-tolerance',type=float,default=1e-6);p.add_argument('--plateau-tolerance',type=float,default=.05);a=p.parse_args()
assert socket.getfqdn().lower()=='mac-2.homenet.telecomitalia.it'
v=json.loads((a.folder/'launches.json').read_text());r=a.propagation or a.folder/f'propagation_dt{a.dt:g}'
rows=[];missing=[];batches=[];requested=0
for folder,propagation in [(a.folder,r)]+[(Path(x),Path(y)) for x,y in a.additional]:
 launches=json.loads((folder/'launches.json').read_text())
 if launches['identity']['potential_id']!=v['identity']['potential_id']:raise ValueError('ensemble field identity changed')
 if launches['identity']['temperature']!=v['identity']['temperature']:raise ValueError('ensemble temperature changed')
 begin=len(rows);requested+=len(launches['launches'])
 for row in launches['launches']:
  path=propagation/f"pair{row['index']}"/f'result_{a.steps}.json'
  if path.exists():
   result=json.loads(path.read_text())
   if result['identity']['potential_id']!=v['identity']['potential_id']:raise ValueError('trajectory field identity changed')
   if result['dt_fs']!=a.dt or len(result['trace'])!=a.steps:raise ValueError('trajectory duration mismatch')
   if result['identity']['launch_sha256']!=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest():raise ValueError('trajectory launch changed')
   result=dict(result,batch=str(folder));rows.append(result)
  else:missing.append(dict(batch=str(folder),index=row['index']))
 batches.append(dict(launches=str(folder),propagation=str(propagation),requested=len(launches['launches']),completed=len(rows)-begin))
out=dict(requested=requested,completed=len(rows),missing=missing,batches=batches,steps=a.steps,dt=a.dt,converged=False,potential_id=v['identity']['potential_id'],temperature_kelvin=v['identity']['temperature'])
if rows:
 traces=np.asarray([x['trace'] for x in rows],float)
 mean=traces.mean(0);error=traces.std(0,ddof=1)/np.sqrt(len(rows)) if len(rows)>1 else np.zeros(a.steps)
 tail=traces[:,-a.steps//4:].mean(1);early=traces[:,a.steps//2-a.steps//4:a.steps//2].mean(1)
 out.update(mean=mean.tolist(),standard_error=error.tolist(),last_quarter_mean=float(tail.mean()),last_quarter_standard_error=float(tail.std(ddof=1)/np.sqrt(len(rows))) if len(rows)>1 else None,earlier_window_mean=float(early.mean()),paired_window_difference=float((tail-early).mean()),paired_window_difference_SE=float((tail-early).std(ddof=1)/np.sqrt(len(rows))) if len(rows)>1 else None,maximum_energy_drift_hartree=max(x['maximum_energy_drift_hartree'] for x in rows),failed_energy_indices=[dict(batch=x['batch'],index=x['index']) for x in rows if x['maximum_energy_drift_hartree']>a.energy_tolerance],minimum_contact_angstrom=min(x['minimum_contact_angstrom'] for x in rows),duration_fs=a.steps*a.dt)
 # The stability conditions are the resident canonical_recrossing conditions:
 # two-standard-error precision, tail range, and paired change between windows.
 tail_range=float(np.ptp(mean[-a.steps//4:]));out['tail_range']=tail_range
 out['plateau_tolerance']=a.plateau_tolerance;out['energy_tolerance_hartree']=a.energy_tolerance
 out['provisional_plateau_check']=bool(len(rows)>1 and 2*out['last_quarter_standard_error']<=a.plateau_tolerance and tail_range<=a.plateau_tolerance and abs(out['paired_window_difference'])+2*out['paired_window_difference_SE']<=a.plateau_tolerance)
 out['converged']=bool(not missing and not out['failed_energy_indices'] and out['provisional_plateau_check'] and 0<=out['last_quarter_mean']<=1)
 out['duration_windows']=[]
 for lo,hi in [(0,32),(32,64),(64,128),(128,256),(256,384),(384,512),(512,768),(768,1024),(1024,1536),(1536,2048)]:
  if hi>a.dt*a.steps:continue
  pair=traces[:,round(lo/a.dt):round(hi/a.dt)].mean(1)
  out['duration_windows'].append(dict(start_fs=lo,end_fs=hi,mean=float(pair.mean()),paired_standard_error=float(pair.std(ddof=1)/np.sqrt(len(pair))) if len(pair)>1 else None))
 out['sampling_prefixes']=[]
 for n in [32,64,128,256,512,1024]:
  if n>len(rows):continue
  out['sampling_prefixes'].append(dict(pairs=n,mean=float(tail[:n].mean()),standard_error=float(tail[:n].std(ddof=1)/np.sqrt(n))))
 (r/f'summary_{a.steps}.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:x for k,x in out.items() if k not in ('mean','standard_error')},indent=2))
