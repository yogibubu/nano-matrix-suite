"""Algebraically audited batch execution of the same immutable grid request."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib,inspect,json,os,sys
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import precompute_normal_frames as base
from matrix_dvr.tree_jet_batch import retained_tree_cartesian_jets


def compute(item):
    start,points,destination=item;destination=Path(destination)
    if destination.exists():return dict(start=start,status='already_present')
    jets=retained_tree_cartesian_jets(base.chart,points);Q=[];Q1=[]
    for k in range(len(points)):
        D=jets['tangent'][k].reshape(9,3,21);DD=jets['second'][k].reshape(9,3,21,21)
        frame=base.owner.cartesian_normal_frame(jets['geometry_A'][k],D[:,:,4:],path_tangents=D[:,:,:4],transverse_first=DD[:,:,4:,:4])
        Q.append(frame['frame']);Q1.append(frame['frame_first'])
    v=base.model.evaluate(points)
    fields=base.owner.cartesian_mean_response_path(jets['geometry_A'],jets['tangent'][:,:,:4].reshape(-1,9,3,4),np.array(Q),np.array(Q1),v['response'],v['response_first'])
    temp=destination.with_name(destination.name+f'.{os.getpid()}.batch.tmp.npz');np.savez_compressed(temp,**fields);temp.replace(destination)
    return dict(start=start,status='published_batch',nodes=len(points))


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical workers only')
    nq=int(os.environ.get('IA_NORMAL_QUADRATURE','9'));nw=int(os.environ.get('IA_NORMAL_PERIODIC_QUADRATURE','17'))
    degree=int(os.environ.get('IA_NORMAL_DEGREE','4'));kw=int(os.environ.get('IA_NORMAL_FOURIER','3'))
    folder=ROOT/f'cartesian_normal_bath/parent_active/P{degree}_q{nq}_k{kw}_w{nw}_sigma0.3'
    chartfile=ROOT/'global_angular_chart/retained_bath_continued_margin0p1.json';modelfile=ROOT/'cartesian_normal_bath/predictive_hermite/model.json'
    base.initialize(chartfile,modelfile)
    probe=np.array([np.zeros(4),np.radians([10.,5.,-8.,-20.]),np.radians([20.,-30.,10.,80.])])
    batch=retained_tree_cartesian_jets(base.chart,probe);errors={k:0. for k in batch}
    for i,q in enumerate(probe):
        scalar=base.chart.cartesian_jet(q)
        for key in errors:errors[key]=max(errors[key],float(abs(batch[key][i]-scalar[key]).max()))
    if max(errors.values())>1e-9:raise ValueError('Batched tree replay disagrees with the original owner')
    manifest=dict(schema='matrix.benchmark.normal_frame_batch_execution.v1',scalar_batch_errors=errors,new_QM=0,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        batch_owner_sha256=hashlib.sha256(Path(inspect.getsourcefile(retained_tree_cartesian_jets)).read_bytes()).hexdigest())
    (folder/'batch_execution.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest),flush=True)
    basis=base.owner.pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,degree,[nq]*3,kw,nw);q=basis['points']
    items=[(i,q[i:i+250],str(folder/'frame_chunks'/f'{i:06d}.npz')) for i in range(0,len(q),250)]
    with ProcessPoolExecutor(max_workers=8,initializer=base.initialize,initargs=(str(chartfile),str(modelfile))) as pool:
        for result in pool.map(compute,items,chunksize=1):print(json.dumps(result),flush=True)


if __name__=='__main__':main()
