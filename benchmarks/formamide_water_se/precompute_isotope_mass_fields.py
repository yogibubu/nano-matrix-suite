"""Replay one frozen geometry/force grid with authoritative isotope masses.

All electronic and Cartesian geometry arrays are shared. Only the nuclear
metric and transverse zero-point contraction are rebuilt for each mass set.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,json,hashlib,inspect,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import run_normal_parent_active as base
from odd_bath_fields import build_mass_fields


def initialize():
    global masses,reference
    masses=json.loads((ROOT/'isotopologues.json').read_text())['mass_sets'];reference=np.load(ROOT/'analytic_4D/native_source.npz')['reference_A']


def calculate(job):
    label,source,target=job;target=Path(target)
    if target.exists():return label,Path(source).name,'cached'
    z=np.load(source);geometry={k:z[k] for k in z.files};result=build_mass_fields(geometry,np.asarray(masses[label]),reference);result['q']=geometry['q'];temp=target.with_suffix('.tmp.npz');np.savez_compressed(temp,**result);temp.replace(target)
    return label,Path(source).name,'published'


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote mass-metric contractions only')
    initialize();root=ROOT/'eckart_physical_mean_bath';name=os.environ.get('IA_MASS_GEOMETRY','P4_q15_k3_w49_M245');source=root/'parent'/name;paths=sorted((source/'geometry_chunks').glob('*.npz'));labels=os.environ.get('IA_MASS_LABELS',','.join(k for k in masses if k!='parent')).split(',');out=root/'mass_fields'/name;out.mkdir(parents=True,exist_ok=True)
    if not paths:raise ValueError('Complete frozen geometry chunks required')
    z=np.load(paths[0]);check=build_mass_fields({k:z[k] for k in z.files},np.array(masses['parent']),reference);parent=np.load(source/'chunks'/paths[0].name);errors={k:float(abs(check[k]-parent[k]).max()) for k in check}
    if max(errors.values())>1e-9:raise ValueError('Parent mass replay differs from source fields')
    provenance=dict(source_request_sha256=hashlib.sha256((source/'request.json').read_bytes()).hexdigest(),geometry_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},kernel_sha256=hashlib.sha256(Path(inspect.getsourcefile(build_mass_fields)).read_bytes()).hexdigest(),mass_sets={k:masses[k] for k in labels},new_QM=0)
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=provenance:raise ValueError('Changed immutable isotope grid replay')
    base.save(out/'request.json',provenance);base.save(out/'parent_replay_audit.json',errors);jobs=[]
    for label in labels:
        folder=out/label/'chunks';folder.mkdir(parents=True,exist_ok=True);jobs.extend((label,str(p),str(folder/p.name)) for p in paths)
    with ProcessPoolExecutor(max_workers=int(os.environ.get('IA_MASS_WORKERS','4')),initializer=initialize) as pool:
        for i,result in enumerate(pool.map(calculate,jobs)):
            if i%20==0:print(json.dumps(dict(completed=i+1,total=len(jobs),last=result)),flush=True)
    for label in labels:
        assembled={}
        for path in paths:
            with np.load(out/label/'chunks'/path.name) as item:
                for key in item.files:assembled.setdefault(key,[]).append(item[key])
        arrays={k:np.concatenate(values) for k,values in assembled.items()};np.savez_compressed(out/label/'fields.npz',**arrays)
        print(json.dumps(dict(isotopologue=label,nodes=len(arrays['q']),new_QM=0)),flush=True)


if __name__=='__main__':main()
