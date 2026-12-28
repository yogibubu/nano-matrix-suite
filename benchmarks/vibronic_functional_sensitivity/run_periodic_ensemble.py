"""Freeze a training/landscape representation set and reuse the coupled DVR driver."""
import argparse,json,shutil,socket,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('selection','base_overrides','solver','root','organic','executable','output'):p.add_argument('--'+key.replace('_','-'),type=Path,required=True)
    p.add_argument('--expected-host',required=True);a=p.parse_args()
    if socket.getfqdn()!=a.expected_host:raise RuntimeError('Compute host identity mismatch')
    r=json.loads(a.selection.read_text());candidates={c['index']:c for c in r['candidates']}
    fields={int(i):v for i,v in r['fields'].items() if v['shape_eligible']}
    if not fields:raise ValueError('No training/landscape-eligible representation')
    best=min(fields,key=lambda i:candidates[i]['deletion_score'])
    soft=min(fields,key=lambda i:min(v['curvatures'][0] for v in fields[i]['minima']))
    stiff=max(fields,key=lambda i:max(sum(v['curvatures']) for v in fields[i]['minima']))
    ids=list(dict.fromkeys([best,soft,stiff]));a.output.mkdir(exist_ok=True,parents=True)
    plan=dict(indices=ids,selection='Best grouped training deletion, smallest lowest curvature, largest total curvature; duplicate selections collapsed',controls_used_for_selection=False,new_electronic_jobs=0)
    target=a.output/'plan.json'
    if target.exists() and json.loads(target.read_text())!=plan:raise ValueError('Preserve frozen ensemble plan')
    target.write_text(json.dumps(plan,indent=2)+'\n')
    for index in ids:
        folder=a.output/f'field{index}';folder.mkdir(exist_ok=True)
        for file in ('bath-bank.npz','S0-basis41.npz','S0-basis51.npz'):
            source=a.root/('direct-CAM-spectral-sensitivity-20261102' if file!='S0-basis51.npz' else 'direct-CAM-spectral-basis51-20261102')/file
            if not (folder/file).exists():shutil.copy2(source,folder/file)
        overrides=json.loads(a.base_overrides.read_text());overrides['S1']=dict(surface_cm=fields[index]['surface_cm'],operation='replace')
        path=folder/'fields.json';path.write_text(json.dumps(overrides,indent=2)+'\n')
        command=[sys.executable,str(a.solver.resolve()),str(a.root.resolve()),str(a.organic.resolve()),str(folder.resolve()),str(a.executable.resolve()),
            '--active-indices','0','1','--phases-s0-deg','37.07872','-37.07931','--phases-s1-deg','8.673265','-8.670543',
            '--basis-counts','41','51','--expected-host',a.expected_host,'--surface-overrides',str(path.resolve())]
        with (folder/'solver.log').open('a') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Completed representation',index,flush=True)


if __name__=='__main__':main()
