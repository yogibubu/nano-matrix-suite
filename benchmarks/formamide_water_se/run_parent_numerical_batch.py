"""Finite numerical parent batch; all potential values are analytic, no QM."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,subprocess,sys
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT'])


def main():
 if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical calculations only')
 out=ROOT/'coupled_parent_pilot';out.mkdir(exist_ok=True)
 common=dict(IA_PILOT_METRIC_ORIGIN='frozen',IA_PILOT_SINES='3',IA_PILOT_ACTIVE_STATES='12',IA_PILOT_BATH_QUANTA='0,1,2')
 expanded=dict(IA_PILOT_NATIVE_BOUNDS='[[-2.5,2.5],[-2.5,2.5],[-2.5,2.5],[-1.5,1.5]]',IA_PILOT_CONTINUATION_DIAGNOSTIC='1')
 cases=[dict(name='frozen_source_q7',IA_PILOT_QUADRATURE='7'),
        dict(name='frozen_bounded01_H2p5_water1p5_q7',IA_PILOT_QUADRATURE='7',IA_PILOT_BATH_CONTINUATION_MARGIN='.1',**expanded),
        dict(name='frozen_bounded02_H2p5_water1p5_q7',IA_PILOT_QUADRATURE='7',IA_PILOT_BATH_CONTINUATION_MARGIN='.2',**expanded),
        dict(name='frozen_bounded01_H2p5_water1p5_q9',IA_PILOT_QUADRATURE='9',IA_PILOT_BATH_CONTINUATION_MARGIN='.1',**expanded)]
 plan=dict(schema='matrix.benchmark.parent_numerical_batch.v1',cases=cases,common=common,new_QM=0,
  purpose='Compare quadrature, domain and explicit bath continuation on the accepted unchanged source fit; not a final DeltaVib/SE result',
  execution='One numerical case at a time on Mac Studio or Oracle',physical_continuation_qualified=False)
 (out/'numerical_batch_plan.json').write_text(json.dumps(plan,indent=2)+'\n');rows=[]
 for case in cases:
  env=os.environ.copy();env.update(common);env.update({k:v for k,v in case.items() if k!='name'});env['IA_PILOT_TAG']=case['name']
  row=dict(name=case['name'],stage='running',started_utc=datetime.now(timezone.utc).isoformat(),new_QM=0);rows.append(row)
  (out/'numerical_batch_status.json').write_text(json.dumps(rows,indent=2)+'\n')
  with (ROOT/(case['name']+'.log')).open('w') as stream:
   result=subprocess.run([sys.executable,str(ROOT/'run_coupled_parent.py')],env=env,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
  row.update(stage='complete' if result.returncode==0 else 'failed',returncode=result.returncode,finished_utc=datetime.now(timezone.utc).isoformat())
  (out/'numerical_batch_status.json').write_text(json.dumps(rows,indent=2)+'\n')
  if result.returncode:raise RuntimeError('Numerical case failed: '+case['name'])

if __name__=='__main__':main()
