"""Evaluate the user-requested fixed 20/36 weights on qualified frozen states."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

EV=27.211386245981


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    base=json.loads((args.root/'result.json').read_text())
    points={};errors=[]
    for path in sorted(args.root.glob('*/*/*/result.json')):
        d=json.loads(path.read_text());assert d['converged']
        e=d['energies_hartree']
        direct=e['average20']+.16*(d['Kos']-d['Cos'])
        from_previous=e['ours20_30']+.06*(d['Kos']-d['Cos'])
        error=abs(direct-from_previous);assert error<1e-10;errors.append(error)
        points[str(path.parent.relative_to(args.root))]=dict(energy_hartree=direct,source_sha256=sha(path))
    rows=[]
    for row in base['rows']:
        prefix=row['atom']+'/'+str(row['ncas'])+'/'
        value=(points[prefix+'excited']['energy_hartree']-points[prefix+'ground']['energy_hartree'])*EV
        rows.append(dict(atom=row['atom'],ncas=row['ncas'],reference_ev=row['reference_ev'],gap_ev=value,error_ev=value-row['reference_ev']))
    common=base['statistics_common_atoms']
    stats={str(n):sum(abs(r['error_ev']) for r in rows if r['ncas']==n and r['atom'] in common)/len(common) for n in [4,8]}
    result=dict(request=dict(driver_sha256=sha(Path(__file__)),baseline_result_sha256=sha(args.root/'result.json'),
                exchange=.2,CAS_parallel=.2,CAS_antiparallel=.36,on_top_exchange=.8,on_top_parallel=.8,on_top_antiparallel=.64,
                orbital_optimization=False,parameter_fitting=False),host=platform.node(),points=points,rows=rows,MAE_ev=stats,
                statistics_common_atoms=common,max_independent_recombination_error_hartree=max(errors),
                scope='Same qualified atomic states and same five common gaps as baseline; Oplus CAS4 remains excluded. No new wavefunctions or adjusted parameters.')
    (args.root/'reweighted20_36.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(MAE_ev=stats,rows=rows)),flush=True)


if __name__=='__main__':main()
