"""Lightweight result transfer and six-population reduction; no electronic work."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

from average_cluster_solvent_shifts import average


def main():
    p=argparse.ArgumentParser();p.add_argument('configuration',type=Path);p.add_argument('--once',action='store_true');args=p.parse_args()
    config=json.loads(args.configuration.read_text());out=Path(config['local_output']);out.mkdir(exist_ok=True,parents=True)
    points=out/'points';points.mkdir(exist_ok=True)
    while True:
        changed=[];errors=[]
        for source in config['sources']:
            script='''import json
from pathlib import Path
root=Path(ROOT)
result={}
for point in POINTS:
 for method in METHODS:
  path=root/point/method/'result.json'
  if path.exists():
   result[point+'/'+method+'/result.json']=path.read_text()
   for name in ['request_'+method+'.json','request.json']:
    request=root/point/name
    if request.exists():
     result[point+'/request_'+method+'.json']=request.read_text();break
print(json.dumps(result))
'''.replace('ROOT',repr(source['points_directory'])).replace('POINTS',repr(source['points'])).replace('METHODS',repr(source['methods']))
            try:
                process=subprocess.run(source['ssh']+['python3 -'],input=script,text=True,capture_output=True,timeout=45,check=True)
                payload=json.loads(process.stdout)
                for name,content in payload.items():
                    point,rest=name.split('/',1);name=source.get('point_map',{}).get(point,point)+'/'+rest
                    path=points/name;path.parent.mkdir(exist_ok=True,parents=True)
                    if not path.exists() or path.read_text()!=content:
                        temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(content);temp.replace(path);changed.append(name)
            except (subprocess.SubprocessError,json.JSONDecodeError) as error:errors.append(dict(host=source['host'],error=str(error)))
        result=average(Path(config['clusters_directory']),points)
        backend_checks=[]
        for check in config.get('backend_reference_checks',[]):
            candidate=points/check['candidate_point']/check['method']/'result.json';reference=points/check['reference_point']/check['method']/'result.json'
            if not candidate.exists() or not reference.exists():
                result['status']='PENDING';backend_checks.append(dict(status='PENDING',check=check));continue
            ca=json.loads(candidate.read_text());re=json.loads(reference.read_text())
            deviation=max(abs(ca['excitation_energies_ev'][state]-re['excitation_energies_ev'][state]) for state in ['Lb','La'])
            accepted=ca['status']==re['status']=='PASS' and deviation<=check['tolerance_ev']
            if not accepted:result['status']='BACKEND_CHECK_FAILED'
            backend_checks.append(dict(status='PASS' if accepted else 'FAIL',maximum_difference_ev=deviation,check=check))
        result['backend_reference_checks']=backend_checks
        status=dict(epoch=time.time(),status=result['status'],methods={k:v['status'] for k,v in result['methods'].items()},completed_method_points=len(list(points.glob('*/MC/result.json')))+len(list(points.glob('*/TD/result.json'))),errors=errors)
        (out/'collection_status.json').write_text(json.dumps(status,indent=2)+'\n')
        if changed or errors:print(json.dumps(dict(**status,changed=changed)),flush=True)
        if result['status']=='PASS':
            (out/'population_average.json').write_text(json.dumps(result,indent=2)+'\n')
            subprocess.run([config['local_python'],str(Path(__file__).with_name('average_cluster_solvent_shifts.py')),config['clusters_directory'],str(points),str(out/'population_average.json')],check=True)
            (out/'population_average.json').write_text(json.dumps(result,indent=2)+'\n')
            if config.get('postprocess_command'):subprocess.run(config['postprocess_command'],check=True)
            print('COMPLETE: both six-cluster population means available',flush=True);return
        if args.once:return
        time.sleep(60)


if __name__=='__main__':main()
