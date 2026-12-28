"""Exactly four authorized perturbative contractions; no variational cascade."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from full_metric_benchmark_common import require_compute_host


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    source=a.campaign/'perturbative_normal_20261121_axial'
    parents=json.loads((source/'retained_plan.json').read_text())['upper']
    if len(parents)!=4:raise ValueError('the frozen four-parent P must not change')
    driver=Path(__file__).with_name('calculate_normal_polyad_hw.py')
    identity=dict(host=host,parents=parents,new_electronic_jobs=0,maximum_molecular_cases=4,
        driver_sha256=hashlib.sha256(driver.read_bytes()).hexdigest(),
        operators={c:hashlib.sha256((source/f'operators_{c}.npz').read_bytes()).hexdigest()
                   for c in ('rectilinear','curvilinear')})
    file=a.output/'execution.json'
    if file.exists() and json.loads(file.read_text())!=identity:raise ValueError('preserve frozen execution identity')
    file.write_text(json.dumps(identity,indent=2)+'\n')
    jobs=[]
    for chart in ('rectilinear','curvilinear'):
        for rotationless in (False,True):
            stem=chart+('_vector' if rotationless else '_physical')
            cmd=[sys.executable,'-u',str(driver),'--operators',str(source/f'operators_{chart}.npz'),
                 '--upper',json.dumps(parents),'--output',str(a.output/(stem+'.json')),'--wave-checkpoint']
            if rotationless:cmd+=['--rotationless-reference']
            log=(a.output/(stem+'.log')).open('a')
            process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            jobs.append((stem,process,log));print('START',stem,process.pid,flush=True)
    codes={}
    for name,process,log in jobs:
        codes[name]=process.wait();log.close();print('FINISHED',name,codes[name],flush=True)
    (a.output/'exit_codes.json').write_text(json.dumps(codes,indent=2)+'\n')
    if any(codes.values()):raise SystemExit('A frozen case failed; no automatic retry or additional case')

if __name__=='__main__':main()
