"""Cache complete local-bath observables before nuclear-state contraction."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,json,hashlib,inspect,numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT));import integrate_variable_fast_rotation as local


def initialize():
    global masses
    local.initialize();masses=json.loads((ROOT/'isotopologues.json').read_text())['mass_sets']


def calculate(job):
    label,start,points,target=job;target=Path(target)
    if target.exists():return label,start,'cached'
    local.mass=np.array(masses[label]);tensor,freq,_,inertia=local.evaluate(points,with_inertia=True);temp=target.with_suffix('.tmp.npz');np.savez_compressed(temp,q=points,tensor_MHz=tensor,minimum_frequency_cm=freq,inertia_second_cm=inertia);temp.replace(target)
    return label,start,'published'


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote observable contractions only')
    initialize();grid=os.environ.get('IA_OBSERVABLE_GRID','P4_q15_k3_w49_M245_oracle_real');source=ROOT/'eckart_physical_mean_bath/parent'/grid;out=ROOT/'eckart_physical_mean_bath/observable_fields'/os.environ.get('IA_OBSERVABLE_CACHE_NAME',grid);out.mkdir(parents=True,exist_ok=True);q=np.load(source/'fields.npz')['q'];labels=os.environ.get('IA_OBSERVABLE_LABELS',','.join(masses)).split(',');references={};jobs=[];size=64
    provenance=dict(grid_request_sha256=hashlib.sha256((source/'request.json').read_bytes()).hexdigest(),model_sha256=hashlib.sha256((ROOT/os.environ.get('IA_ODD_MODEL','eckart_physical_mean_bath/d4_l0.4_r1e-06.json')).read_bytes()).hexdigest(),reference_sha256=hashlib.sha256((ROOT/'physical_mean_bath/full_minimum_reference_eckart.npz').read_bytes()).hexdigest(),mass_sets={k:masses[k] for k in labels},local_contraction_sha256=hashlib.sha256(Path(local.__file__).read_bytes()).hexdigest(),scope='Complete stable pure-fast local contraction with frozen native cubic; explicit oscillator physical inverse-inertia curvature',new_QM=0)
    provenance['kinematic_owner_sha256']={Path(inspect.getsourcefile(f)).name:hashlib.sha256(Path(inspect.getsourcefile(f)).read_bytes()).hexdigest() for f in (local.mass_eckart_cartesian_jet_vectorized,local.eckart_rotational_metric_second,local.stable_ground_rotation,local.mean_tree_bath_jets)}
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=provenance:raise ValueError('Changed immutable observable-grid request')
    local.base.save(out/'request.json',provenance)
    for label in labels:
        local.mass=np.array(masses[label]);tensor,freq,error,inertia=local.evaluate(np.zeros((1,4)),True,True)
        if error>1e-6:raise ValueError('Local ground contraction fails full modal audit')
        references[label]=(tensor[0],inertia[0],error);folder=out/label/'chunks';folder.mkdir(parents=True,exist_ok=True);jobs.extend((label,start,q[start:start+size],str(folder/f'{start:06d}.npz')) for start in range(0,len(q),size))
    workers=int(os.environ.get('IA_OBSERVABLE_WORKERS','32'))
    if not 1<=workers<=128:raise ValueError('Explicit remote worker budget required')
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        for i,result in enumerate(pool.map(calculate,jobs)):
            if i%100==0:print(json.dumps(dict(completed=i+1,total=len(jobs),last=result)),flush=True)
    for label in labels:
        arrays={}
        for start in range(0,len(q),size):
            with np.load(out/label/'chunks'/f'{start:06d}.npz') as z:
                for key in z.files:arrays.setdefault(key,[]).append(z[key])
        arrays={k:np.concatenate(v) for k,v in arrays.items()}
        if not np.allclose(arrays['q'],q,rtol=0,atol=1e-13):raise ValueError('Observable cache grid changed')
        tensor,inertia,error=references[label];np.savez_compressed(out/label/'fields.npz',**arrays,masses_amu=masses[label],reference_tensor_MHz=tensor,reference_inertia_second_cm=inertia);local.base.save(out/label/'audit.json',dict(nodes=len(q),modal_contraction_error_MHz=error,minimum_fast_frequency_cm=float(arrays['minimum_frequency_cm'].min()),new_QM=0));print(json.dumps(dict(isotopologue=label,complete=True,new_QM=0)),flush=True)


if __name__=='__main__':main()
