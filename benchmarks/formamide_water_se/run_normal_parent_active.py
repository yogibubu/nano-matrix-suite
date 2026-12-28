"""Full-domain parent diagnostic in the Cartesian normal-bundle model.

This stage computes the adiabatic active spectrum, not a final hybrid
DeltaVib: paired mixed rotation and the matching VPT2 subtraction are separate.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,inspect,json,os,sys
import numpy as np
from scipy.linalg import eigh
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_variational'));sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.cartesian_normal_bath import cartesian_normal_frame,cartesian_mean_response_path
from matrix_dvr.tree_jet_batch import retained_tree_cartesian_jets
from matrix_dvr.periodic_fields import PeriodicQuadraticBath
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_dvr.weighted_angular_galerkin import pruned_gaussian_fourier_quadrature
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.vibrational_adiabatic import transverse_zero_point_energy_grid
from matrix_trinity.active_metric_galerkin import contract_active_metric
from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
OUT=ROOT/'cartesian_normal_bath/parent_active'


def save(path,value):
    def encode(x):return x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp');temp.write_text(json.dumps(value,indent=2,default=encode)+'\n');temp.replace(path)


def state(stage,**kw):
    item=dict(stage=stage,time_UTC=datetime.now(timezone.utc).isoformat(),new_QM=0,final_DeltaVib_ready=False,**kw)
    OUT.mkdir(exist_ok=True);save(OUT/'status.json',item)
    print(json.dumps(item,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),flush=True)


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical work only')
    nq=int(os.environ.get('IA_NORMAL_QUADRATURE','9'));nw=int(os.environ.get('IA_NORMAL_PERIODIC_QUADRATURE','17'))
    degree=int(os.environ.get('IA_NORMAL_DEGREE','4'));kw=int(os.environ.get('IA_NORMAL_FOURIER','3'));sigma=.3
    folder=OUT/f'P{degree}_q{nq}_k{kw}_w{nw}_sigma{sigma}';folder.mkdir(parents=True,exist_ok=True)
    angular=ROOT/'global_angular_chart';chartpath=angular/'retained_bath_continued_margin0p1.json';modelpath=ROOT/'cartesian_normal_bath/predictive_hermite/model.json'
    chart=RetainedBathInternalTreeChart.from_dict(json.loads(chartpath.read_text()));model=PeriodicQuadraticBath.from_dict(json.loads(modelpath.read_text()))
    surface=DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()))
    source=np.load(ROOT/'analytic_4D/native_source.npz');mass=source['masses_amu'];reference=source['reference_A']
    basis=pruned_gaussian_fourier_quadrature([np.pi/2]*3,[sigma]*3,degree,[nq]*3,kw,nw);q=basis['points'];N=len(q)
    center=int(np.argmin(np.linalg.norm(q,axis=1)));frames=folder/'frame_chunks';frames.mkdir(exist_ok=True)
    owners=(cartesian_normal_frame,cartesian_mean_response_path,retained_tree_cartesian_jets,type(chart),type(model.force),type(model),contract_active_metric,mass_eckart_cartesian_jet)
    request=dict(schema='matrix.benchmark.normal_parent_active.v1',new_QM=0,protocol_id='dvr-sparse-analytic-fit.v1',
        node_count=N,basis_size=basis['values'].shape[1],physical_bounds_degrees=[[-90,90]]*3+[[-180,180]],
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owner_sha256={Path(inspect.getsourcefile(o)).name:hashlib.sha256(Path(inspect.getsourcefile(o)).read_bytes()).hexdigest() for o in owners},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (chartpath,modelpath,angular/'damped_periodic_case9.json')},
        no_BO_or_ZPE_floor=True,physical_continuation_qualified=False,final_DeltaVib_ready=False)
    if (folder/'request.json').exists() and json.loads((folder/'request.json').read_text())!=request:raise ValueError('Changed immutable normal-parent request')
    save(folder/'request.json',request)
    cache=folder/'fields.npz'
    if cache.exists():
        z=np.load(cache);fields={k:z[k] for k in z.files}
        if fields['q'].shape!=q.shape or not np.allclose(fields['q'],q,atol=1e-13,rtol=0):raise ValueError('Cached fields use different physical nodes')
    else:
        assembled={k:[] for k in ('geometry','active_first','bath_first')}
        for start in range(0,N,250):
            stop=min(start+250,N);chunk=frames/f'{start:06d}.npz'
            if chunk.exists():z=np.load(chunk);batch={k:z[k] for k in z.files}
            else:
                jets=retained_tree_cartesian_jets(chart,q[start:stop]);Q=[];Q1=[]
                for k in range(stop-start):
                    D=jets['tangent'][k].reshape(9,3,21);DD=jets['second'][k].reshape(9,3,21,21)
                    f=cartesian_normal_frame(jets['geometry_A'][k],D[:,:,4:],path_tangents=D[:,:,:4],transverse_first=DD[:,:,4:,:4])
                    Q.append(f['frame']);Q1.append(f['frame_first'])
                v=model.evaluate(q[start:stop]);batch=cartesian_mean_response_path(jets['geometry_A'],jets['tangent'][:,:,:4].reshape(-1,9,3,4),np.array(Q),np.array(Q1),v['response'],v['response_first'])
                np.savez_compressed(chunk,**batch)
            for k in assembled:assembled[k].append(batch[k])
            state('normal_mean_path',completed=stop,total=N)
        assembled={k:np.concatenate(v) for k,v in assembled.items()};v=model.evaluate(q,derivatives=False)
        state('normal_transverse_ZPE',nodes=N)
        ZPE=transverse_zero_point_energy_grid(assembled['geometry'],mass,assembled['bath_first'].reshape(N,27,17),v['hessian']/219474.6313632)
        G=[];volume=[];xyz=[]
        for i in range(N):
            c=mass_eckart_cartesian_jet(assembled['geometry'][i],reference,mass,assembled['active_first'][i])
            metric=cartesian_internal_rotation_metric(c['coordinates_angstrom'],mass,c['tangents'])
            sign,log=np.linalg.slogdet(metric['covariant_metric'])
            if sign<=0:raise ValueError('Nonpositive physical active metric')
            G.append(metric['kinetic_cm']);volume.append(.5*log);xyz.append(c['coordinates_angstrom'])
        fields=dict(q=q,G=np.array(G),log_volume=np.array(volume),ZPE_cm=ZPE.zero_point_cm,
            frequencies_cm=ZPE.frequencies_cm,geometry_A=np.array(xyz),BO_cm=surface.evaluate(q,allow_extrapolation=True)+v['energy_lowering'])
        np.savez_compressed(cache,**fields)
    weighted=orthonormalize_physical_measure(basis['values'],basis['momenta'],np.exp(fields['log_volume']-fields['log_volume'][center]))
    V=fields['BO_cm']+fields['ZPE_cm']-fields['ZPE_cm'][center]
    state('normal_active_diagonalization',nodes=N)
    operator=contract_active_metric(weighted['values'],weighted['momenta'],fields['G'],V);e,C=eigh(operator.hamiltonian_cm)
    rot=operator.rotational_tensor(e[0],C[:,0]);prob=abs(weighted['values']@C[:,0])**2;prob/=prob.sum()
    extent=np.max(abs(np.load(angular/'analytic_transport_samples.npz')['q']),axis=0)
    row=dict(ground_energy_cm=float(e[0]),gaps_cm=e[:8]-e[0],active_rotational_tensor_MHz=rot['tensor_cm']*29979.2458,
        active_rotational_eigenvalues_MHz=np.linalg.eigvalsh(rot['tensor_cm'])[::-1]*29979.2458,
        ZPE_range_cm=[float(fields['ZPE_cm'].min()),float(fields['ZPE_cm'].max())],
        BO_minimum_cm=float(fields['BO_cm'].min()),VAD_minimum_cm=float(V.min()),
        probability_outside_source_box=float(prob[np.any(abs(q)>extent+1e-12,axis=1)].sum()),
        physical_overlap_error=weighted['orthogonality_error'],final_DeltaVib_ready=False,
        paired_and_matched_counterterm_not_yet_applied=True,numerical_convergence_not_yet_claimed=True,new_QM=0)
    np.savez_compressed(folder/'states.npz',energies_cm=e,vectors=C,ground_probability=prob,physical_basis_transform=weighted['coefficient_transform'])
    save(folder/'result.json',row);state('normal_active_complete',result=row)


if __name__=='__main__':
    try:main()
    except Exception as error:state('failed',error=str(error));raise
