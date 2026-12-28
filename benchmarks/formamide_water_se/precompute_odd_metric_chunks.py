"""Parallel cache replay of the unchanged six-coordinate Ia metric model.

Every source and quadrature has already been frozen by run_odd_bath_parent.
The first cached chunk is recomputed and compared before publishing any
additional chunk. Atomic publication permits its sequential solver to keep
running. No electronic callback, fitting or new source is involved.
"""
from pathlib import Path
import hashlib,json,os,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(ROOT))
import run_normal_parent_active as base
from matrix_dvr.profiled_angular_quadrature import profiled_gaussian_fourier_quadrature
from odd_bath_fields import build_fields


def initialize(points,model_file=None):
    global q,chart,model,surface,mass,ref,minimum_surface
    q=points;angular=ROOT/'global_angular_chart'
    chart=base.RetainedBathInternalTreeChart.from_dict(json.loads((angular/'retained_bath_continued_margin0p1.json').read_text()))
    modelpath=Path(model_file) if model_file else ROOT/'cartesian_normal_bath/predictive_hermite/model.json'
    model=base.PeriodicQuadraticBath.from_dict(json.loads(modelpath.read_text()))
    surface=base.DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()))
    minimum_surface=None
    if os.environ.get('IA_ODD_MINIMUM_SURFACE'):
        from matrix_dvr.periodic_hermite import periodic_surface_from_dict
        minimum_surface=periodic_surface_from_dict(json.loads((ROOT/os.environ['IA_ODD_MINIMUM_SURFACE']).read_text()))
    source=np.load(ROOT/'analytic_4D/native_source.npz');mass=source['masses_amu'];ref=source['reference_A']
    if os.environ.get('IA_ODD_MASS_FILE'):mass=np.array(json.loads((ROOT/os.environ['IA_ODD_MASS_FILE']).read_text())['mass_sets'][os.environ.get('IA_ODD_ISOTOPE','parent')])


def calculate(start,stop,geometry_cache=None):
    embedding=os.environ.get('IA_ODD_EMBEDDING','linear_cartesian');order=None
    if embedding=='physical_tree':order=json.loads((ROOT/'physical_mean_bath/coordinates.json').read_text())['bath_order']
    if os.environ.get('IA_ODD_GEOMETRY_CACHE'):geometry_cache=ROOT/os.environ['IA_ODD_GEOMETRY_CACHE']/f'{start:06d}.npz'
    return build_fields(chart,model,surface,mass,ref,q[start:stop],embedding=embedding,bath_order=order,minimum_surface=minimum_surface,geometry_cache=geometry_cache)


def publish(job):
    start,stop,path=job;path=Path(path)
    if path.exists():return start,'already cached'
    result=calculate(start,stop,path.parent.parent/'geometry_chunks'/path.name);temp=path.with_name(path.name+f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(temp,**result);temp.replace(path);return start,'published'


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical work only')
    root=ROOT/os.environ.get('IA_ODD_OUTPUT','cartesian_normal_bath/odd_bath_parent');kind=os.environ.get('IA_ODD_QUADRATURE_KIND','profiled');profiles=[]
    profile=root/'volume_full_axis_profiles.npz'
    if kind=='profiled':
        z=np.load(profile);offset=0
        for axis,count in enumerate(z['axis_counts']):
            x=z['q'][offset:offset+count,axis];v=z['values'][offset:offset+count,0];v=.5*(v+v[::-1]);profiles.append((x,v-v[len(v)//2]));offset+=count
    elif kind!='gaussian':raise ValueError('Known integration rule required')
    cases=[tuple(map(int,item.split(':'))) for item in os.environ.get('IA_ODD_CASES','9:25,11:33').split(',')]
    degree=int(os.environ.get('IA_ODD_DEGREE','4'));fourier=int(os.environ.get('IA_ODD_FOURIER','3'));retained=int(os.environ.get('IA_ODD_ACTIVE_STATES','80'))
    representation=os.environ.get('IA_ODD_BASIS_REPRESENTATION','complex');suffix=os.environ.get('IA_ODD_RUN_SUFFIX','')
    if representation=='real':suffix+='_real'
    for nq,nw in cases:
        folder=root/f'P{degree}_q{nq}_k{fourier}_w{nw}_M{retained}{suffix}{"_profiled" if kind=="profiled" else ""}';request=json.loads((folder/'request.json').read_text())
        if kind=='profiled' and request['profile_sha256']!=hashlib.sha256(profile.read_bytes()).hexdigest():raise ValueError('Profile changed')
        modelpath=Path(request.get('model_file',str(ROOT/'cartesian_normal_bath/predictive_hermite/model.json')))
        if request['model_sha256']!=hashlib.sha256(modelpath.read_bytes()).hexdigest():raise ValueError('Potential changed')
        if kind=='profiled':basis=profiled_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,degree,[nq]*3,fourier,nw,profiles=profiles)
        else:basis=base.pruned_gaussian_fourier_quadrature([np.pi/2]*3,[.3]*3,degree,[nq]*3,fourier,nw,fourier_representation=representation)
        points=basis['points'];del basis
        initialize(points,str(modelpath));original=np.load(folder/'chunks/000000.npz');replayed=calculate(0,250)
        errors={k:float(abs(replayed[k]-original[k]).max()) for k in original.files}
        if max(errors.values())>1e-9:raise ValueError(f'Cache algebra differs: {errors}')
        base.save(folder/'parallel_replay_audit.json',dict(maximum_errors=errors,helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),new_QM=0,model_unchanged=True))
        jobs=[(start,min(start+250,len(points)),str(folder/'chunks'/f'{start:06d}.npz')) for start in range(0,len(points),250) if not (folder/'chunks'/f'{start:06d}.npz').exists()]
        print('REPLAY',folder.name,'chunks',len(jobs),flush=True)
        workers=int(os.environ.get('IA_ODD_WORKERS','8'))
        if not 1<=workers<=128:raise ValueError('Worker budget must be between 1 and 128')
        with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(points,str(modelpath))) as pool:
            for result in pool.map(publish,jobs):print(folder.name,*result,flush=True)


if __name__=='__main__':main()
