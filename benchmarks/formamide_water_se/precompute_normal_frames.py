"""Parallel replay of an existing immutable parent request; no new model.

This supplies exactly the same analytic chunks as run_normal_parent_active.
Atomic publication allows the sequential consumer to keep running safely.
Only remote numerical workers are used, with no electronic backend.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,inspect,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as owner


def initialize(chartfile,modelfile):
    global chart,model
    chart=owner.RetainedBathInternalTreeChart.from_dict(json.loads(Path(chartfile).read_text()))
    model=owner.PeriodicQuadraticBath.from_dict(json.loads(Path(modelfile).read_text()))


def compute(item):
    start,points,destination=item;destination=Path(destination)
    if destination.exists():return dict(start=start,status='already_present')
    X=[];Da=[];Q=[];Q1=[]
    for point in points:
        j=chart.cartesian_jet(point);D=j['tangent'].reshape(9,3,21);DD=j['second'].reshape(9,3,21,21)
        f=owner.cartesian_normal_frame(j['geometry_A'],D[:,:,4:],path_tangents=D[:,:,:4],transverse_first=DD[:,:,4:,:4])
        X.append(j['geometry_A']);Da.append(D[:,:,:4]);Q.append(f['frame']);Q1.append(f['frame_first'])
    v=model.evaluate(points)
    batch=owner.cartesian_mean_response_path(np.array(X),np.array(Da),np.array(Q),np.array(Q1),v['response'],v['response_first'])
    temp=destination.with_name(destination.name+f'.{os.getpid()}.tmp.npz');np.savez_compressed(temp,**batch);temp.replace(destination)
    return dict(start=start,status='published',nodes=len(points))


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical workers only')
    folder=ROOT/'cartesian_normal_bath/parent_active/P4_q9_k3_w17_sigma0.3';request=json.loads((folder/'request.json').read_text())
    for obj in (owner.cartesian_normal_frame,owner.cartesian_mean_response_path,owner.RetainedBathInternalTreeChart,owner.PeriodicQuadraticBath):
        path=Path(inspect.getsourcefile(obj));digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if request['owner_sha256'][path.name]!=digest:raise ValueError('Worker owner differs from immutable request')
    basis=owner.pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,4,[9]*3,3,17);q=basis['points']
    if len(q)!=request['node_count']:raise ValueError('Worker quadrature differs from request')
    chartfile=ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json';modelfile=ROOT/'cartesian_normal_bath/predictive_hermite/model.json'
    items=[(i,q[i:i+250],str(folder/'frame_chunks'/f'{i:06d}.npz')) for i in reversed(range(250,len(q),250))]
    with ProcessPoolExecutor(max_workers=8,initializer=initialize,initargs=(str(chartfile),str(modelfile))) as pool:
        for result in pool.map(compute,items,chunksize=1):print(json.dumps(result),flush=True)


if __name__=='__main__':main()
