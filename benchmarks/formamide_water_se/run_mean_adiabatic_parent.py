"""Diagnostic four-LAM adiabatic trial; NOT a qualified Ia protocol.

Geometry mean response, mass-specific transverse ZPE, full active rotational
resolvent and a fixed-origin paired mixed correction are assembled separately.
The full electronic field remains intact. No experimental constant enters.
The 2026-10-25 trial failed the physical continuation audit: over 99.9 percent
of the ground-state probability lies outside the electronic source box. Its
results must not be used for isotope DeltaVib, a structural fit or a manuscript.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,inspect,json,os,sys,traceback
import numpy as np
from scipy.linalg import eigh
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_variational'));sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_smith.eckart_jet import mass_eckart_cartesian_jet
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.mean_internal_tree import MeanInternalTreePath
from matrix_dvr.periodic_fields import PeriodicVectorField
from matrix_dvr.periodic_continuation import ContinuedPeriodicVectorField,PeriodicEnvelopeMap
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.field_continuation import SmoothEnvelopeBath,SmoothEnvelopeMap
from matrix_dvr.bath_reparameterization import ReparameterizedBath
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_dvr.energy_continuation import LowerEnergyContinuation
from matrix_dvr.weighted_angular_galerkin import pruned_gaussian_fourier_quadrature
from matrix_dvr.physical_measure import orthonormalize_physical_measure
from matrix_dvr.full_metric import cartesian_internal_rotation_metric,KINETIC_CM_AMU_ANGSTROM2
from matrix_dvr.rotational_metric_curvature import eckart_rotational_metric_second
from matrix_dvr.vibrational_adiabatic import transverse_zero_point_energy_grid
from matrix_trinity.active_metric_galerkin import contract_active_metric
from matrix_trinity.saddle_rovibrational import alpha_from_coordinate_metric,modal_alpha_constants
from matrix_trinity.adiabatic_coriolis import dress_lam_fixed_quadratic_bath_rotation
from matrix_trinity.rectilinear_rovibrational import rectilinear_alpha_constants
from matrix_trinity.sonic_rovibrational import _ROTATIONAL_METRIC_CM
from matrix_rovib.vibin import modes_from_hessian
from matrix_rovib.isotopic_cubic import rovibrational_kinematics_from_modes
from matrix_gf.harmonic import CM_PER_HARTREE
CM=29979.2458;OUT=ROOT/'mean_adiabatic_parent'


def save(path,value):
    def encode(x):return x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value,indent=2,default=encode)+'\n');temp.replace(path)


def state(stage,**kw):
    item=dict(stage=stage,time_UTC=datetime.now(timezone.utc).isoformat(),new_QM=0,final_DeltaVib_ready=False,**kw)
    save(OUT/f'status_{os.getpid()}.json',item);print(json.dumps(item),flush=True)


def retained_tensor(result):
    mask=result['frequencies_cm']>0
    tensor=-.5*result['alpha_tensor_MHz'][mask].sum(axis=0);R=result['principal_axes']
    tensor=R@tensor@R.T
    if np.max(abs(tensor.imag))>1e-6:raise ValueError('Retained model rotational tensor remains complex')
    return tensor.real


def origin_models(path,bath,potential,reference,mass):
    source=path.reference_internal_jet();tree=path.chart.path.tree;x=tree.geometry(source['values']);raw=tree.cartesian_jet(x)
    D=raw['tangent']@source['first']
    DD=np.einsum('aij,ik,jl->akl',raw['second'],source['first'],source['first'],optimize=True)+np.einsum('ai,ijk->ajk',raw['tangent'],source['second'])
    canonical=mass_eckart_cartesian_jet(x,reference,mass,D.reshape(9,3,21),DD.reshape(9,3,21,21))
    x=canonical['coordinates_angstrom'];D=canonical['tangents'];DD=canonical['second_derivatives']
    active=cartesian_internal_rotation_metric(x,mass,D[:,:,:4],DD[:,:,:4,:4])
    r2=eckart_rotational_metric_second(x,mass,D[:,:,:4],DD[:,:,:4,:4])['rotational_second_cm']
    v=source['response_fields'];Hb=v['hessian'][0];dg=v['force_first'][0]
    Ha=potential.baseline.reference_hessian-dg.T@np.linalg.solve(Hb,dg)
    reduced=alpha_from_coordinate_metric(Ha,np.zeros((4,4,4)),active['kinetic_cm'],active['kinetic_first_cm'],r2)
    ga=active['kinetic_cm'][:4,:4];A=np.einsum('i,ias,iat->st',mass,D,D);gb=KINETIC_CM_AMU_ANGSTROM2*np.linalg.inv(A[4:,4:])
    I=np.einsum('i,ia,ia->',mass,x,x)*np.eye(3)-np.einsum('i,ia,ib->ab',mass,x,x);invI=np.linalg.inv(I)
    block=np.zeros((21,21));block[:4,:4]=ga;block[4:,4:]=gb
    cross=[]
    for j in range(21):
        cross.append(np.einsum('i,isa->as',mass,np.cross(D[:,:,j][:,None,:],D.swapaxes(1,2))+np.cross(x[:,None,:],DD[:,:,:,j].swapaxes(1,2))))
    vertex=np.stack([-block@c.T@invI for c in cross],axis=-1)
    a=vertex[:4,:,4:].transpose(0,2,1);dc=vertex[4:,:,:4].transpose(2,0,1)
    pairG=np.zeros((24,24));pairG[:21,:21]=block;pairG[21:,21:]=active['kinetic_cm'][4:,4:]
    pairH=np.zeros((21,21));pairH[:4,:4]=Ha;pairH[4:,4:]=Hb;pairG1=np.zeros((24,24,21))
    pairG1[:4,21:,4:]=a.transpose(0,2,1);pairG1[21:,:4,4:]=a.transpose(2,0,1)
    pairG1[4:21,21:,:4]=dc.transpose(1,2,0);pairG1[21:,4:21,:4]=dc.transpose(2,1,0)
    pairR2=np.zeros((3,3,21,21))
    bb=np.einsum('sba,st,tcd->bcad',a,np.linalg.inv(ga),a);bb+=bb.swapaxes(0,1)
    aa=np.einsum('sba,bc,tcd->stad',dc,np.linalg.inv(gb),dc);aa+=aa.swapaxes(0,1)
    pairR2[:,:,:4,:4]=aa.transpose(2,3,0,1);pairR2[:,:,4:,4:]=bb.transpose(2,3,0,1)
    paired=alpha_from_coordinate_metric(pairH,np.zeros((21,21,21)),pairG,pairG1,pairR2)
    parent=np.load(ROOT/'parent_cartesian_field.npz');xyz=parent['coordinates_angstrom'];F2=parent['F2']
    w,modes=modes_from_hessian(mass,F2[np.tril_indices(27)],xyz);cart=modes.reshape(21,27).T/np.sqrt(np.repeat(mass,3))[:,None]
    cubic=np.einsum('ijk,ia,jb,kc->abc',parent['F3'],cart,cart,cart,optimize=True)
    full=rectilinear_alpha_constants(xyz,mass,modes,w,cubic);scale=np.sqrt(_ROTATIONAL_METRIC_CM/abs(w))
    fulltensor=modal_alpha_constants(w,cubic*CM_PER_HARTREE*np.einsum('i,j,k->ijk',scale,scale,scale),np.zeros((21,21,21)),full.metric_zero_cm,full.metric_first_cm,full.metric_second_diagonal_cm)
    kin=rovibrational_kinematics_from_modes(xyz,mass,modes)
    common=x-np.average(x,axis=0,weights=mass);target=kin.coordinates_principal_A-np.average(kin.coordinates_principal_A,axis=0,weights=mass)
    u,_,vt=np.linalg.svd((common*mass[:,None]).T@target);sign=np.eye(3);sign[-1,-1]=np.linalg.det(u@vt);R=u@sign@vt
    full_ret=R@retained_tensor(fulltensor)@R.T;reduced_ret=retained_tensor(reduced);pair_ret=retained_tensor(paired)
    result=dict(active_kinetic=ga,bath_kinetic=gb,bath_force=Hb,coupling_a=a,coupling_c_derivative=dc,
        equilibrium_tensor_MHz=active['kinetic_cm'][4:,4:]*CM/2,full_retained_tensor_MHz=full_ret,
        reduced_retained_tensor_MHz=reduced_ret,paired_retained_tensor_MHz=pair_ret,
        remainder_tensor_MHz=full_ret-reduced_ret-pair_ret,reduced_frequencies_cm=reduced['frequencies_cm'],
        full_frequencies_cm=w,paired_frequencies_cm=paired['frequencies_cm'])
    return result


def polynomial_grid_gradient(values,axes):
    shape=tuple(len(x) for x in axes);field=np.asarray(values).reshape(shape);result=[]
    for axis,x in enumerate(axes):
        if axis==len(axes)-1:
            k=2*np.pi*np.fft.fftfreq(len(x),d=x[1]-x[0]);s=[1]*len(shape);s[axis]=len(x)
            derivative=np.fft.ifft(1j*k.reshape(s)*np.fft.fft(field,axis=axis),axis=axis).real
        else:
            delta=x[:,None]-x[None,:];mask=~np.eye(len(x),dtype=bool)
            sign=np.prod(np.where(mask,np.sign(delta),1.),axis=1);log=-np.log(np.where(mask,abs(delta),1.)).sum(axis=1)
            weights=sign*np.exp(log-log.max());D=np.zeros_like(delta)
            D[mask]=(weights[None,:]/weights[:,None]/np.where(mask,delta,1.))[mask];D[np.diag_indices(len(x))]=-D.sum(axis=1)
            derivative=np.moveaxis(np.tensordot(D,field,axes=(1,axis)),0,axis)
        result.append(derivative.ravel())
    return np.stack(result,axis=-1)


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote numerical work only')
    angular=ROOT/'global_angular_chart';src=ROOT/'analytic_4D';cfg=np.load(src/'native_source.npz');mass=cfg['masses_amu'];reference=cfg['reference_A']
    degree=int(os.environ.get('IA_MEAN_DEGREE','4'));nq=int(os.environ.get('IA_MEAN_QUADRATURE','9'));kw=int(os.environ.get('IA_MEAN_FOURIER','3'));nw=int(os.environ.get('IA_MEAN_PERIODIC_QUADRATURE','17'));sigma=float(os.environ.get('IA_MEAN_SIGMA','.3'))
    tag=f'P{degree}_q{nq}_k{kw}_w{nw}_sigma{sigma}';folder=OUT/tag;folder.mkdir(parents=True,exist_ok=True)
    chartpath=angular/'retained_bath_continued_margin0p1.json';chart=RetainedBathInternalTreeChart.from_dict(json.loads(chartpath.read_text()))
    z=np.load(angular/'analytic_transport_samples.npz');extent=np.max(abs(z['q']),axis=0)
    base=HermiteQuadraticBath.from_dict(json.loads((src/'hermite_bath_model_positions.json').read_text()))
    argument=ContinuedPeriodicVectorField(PeriodicVectorField.from_dict(json.loads((angular/'active_argument_degree10.json').read_text())),PeriodicEnvelopeMap(extent,.1))
    bath=ReparameterizedBath(SmoothEnvelopeBath(base,SmoothEnvelopeMap(base.scale,.1)),argument)
    path=MeanInternalTreePath(chart,bath);potential=DampedPeriodicHermiteSurface.from_dict(json.loads((angular/'damped_periodic_case9.json').read_text()))
    basis=pruned_gaussian_fourier_quadrature([np.pi/2]*3,[sigma]*3,degree,[nq]*3,kw,nw);q=basis['points'];N=len(q);center=int(np.argmin(np.linalg.norm(q,axis=1)))
    owners=(MeanInternalTreePath,type(chart.path.tree),RetainedBathInternalTreeChart,contract_active_metric,orthonormalize_physical_measure,
        modal_alpha_constants,mass_eckart_cartesian_jet,dress_lam_fixed_quadratic_bath_rotation,transverse_zero_point_energy_grid,LowerEnergyContinuation)
    request=dict(schema='matrix.benchmark.mean_adiabatic_parent.v1',protocol_id='dvr-sparse-analytic-fit.v1',new_QM=0,tag=tag,
        physical_bounds_degrees=[[-90,90]]*3+[[-180,180]],valence_geometry_continuation=dict(join_radian=.15,limit_radian=.05),
        scalar_energy_continuations=[dict(join_cm=-50.,lower_limit_cm=floor) for floor in (-70.,-100.)],
        formula='Retained full VPT2 - same mean-response BO VPT2 + mass-specific VAD DVR + paired mixed DVR - matched paired harmonic',
        full_electronic_modes=21,field_modes_removed=False,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owner_sha256={Path(inspect.getsourcefile(o)).name:hashlib.sha256(Path(inspect.getsourcefile(o)).read_bytes()).hexdigest() for o in owners},
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (chartpath,src/'native_source.npz',src/'hermite_bath_model_positions.json',angular/'analytic_transport_samples.npz',
                angular/'active_argument_degree10.json',angular/'damped_periodic_case9.json',ROOT/'parent_cartesian_field.npz')})
    if (folder/'request.json').exists() and json.loads((folder/'request.json').read_text())!=request:raise ValueError('Different immutable mean-response request')
    save(folder/'request.json',request);state('preparing_adiabatic_origin',tag=tag)
    models=origin_models(path,bath,potential,reference,mass);np.savez_compressed(folder/'origin_models.npz',**models)
    save(folder/'origin_models.json',models)
    cache=folder/'mean_fields.npz'
    if cache.exists():
        old=np.load(cache);fields={k:old[k] for k in old.files}
        if not np.allclose(fields['q'],q,atol=1e-13,rtol=0):raise ValueError('Cached physical nodes differ')
    else:
        state('building_analytic_mean_path',tag=tag,nodes=N);native=path.internal_first_jets(q)
        xyz=[];Da=[];Db=[];G=[];volume=[]
        for i in range(N):
            x=chart.path.tree.geometry(native['values'][i]);treejet=chart.path.tree.cartesian_jet(x,second=False)
            displacement=treejet['tangent']@np.column_stack([native['first'][i],native['bath_first'][i]])
            canonical=mass_eckart_cartesian_jet(x,reference,mass,displacement.reshape(9,3,21));x=canonical['coordinates_angstrom'];D=canonical['tangents']
            metric=cartesian_internal_rotation_metric(x,mass,D[:,:,:4]);xyz.append(x);Da.append(D[:,:,:4]);Db.append(D[:,:,4:].reshape(27,17));G.append(metric['kinetic_cm'])
            sign,logdet=np.linalg.slogdet(metric['covariant_metric'])
            if sign<=0:raise ValueError('Nonpositive mean-path volume')
            volume.append(.5*logdet)
            if i%500==0:state('mean_path_metric',tag=tag,completed=i,total=N)
        xyz=np.array(xyz);Db=np.array(Db);volume=np.array(volume)
        state('isotope_transverse_ZPE',tag=tag)
        ZPE=transverse_zero_point_energy_grid(xyz,mass,Db,native['response_fields']['hessian']/219474.6313632)
        fields=dict(q=q,G=np.array(G),log_volume=volume,raw_BO=potential.evaluate(q,allow_extrapolation=True)+native['response_fields']['energy_lowering'],
            ZPE_cm=ZPE.zero_point_cm,geometry_A=xyz,active_tangents_A=np.array(Da),transverse_tangents_A=Db,valence_continued=native['valence_continued'])
        np.savez_compressed(cache,**fields)
    density=np.exp(fields['log_volume']-fields['log_volume'][center]);weighted=orthonormalize_physical_measure(basis['values'],basis['momenta'],density)
    u,p=weighted['values'],weighted['momenta'];axes=[a['points'] for a in basis['axes']]+[np.unique(q[:,3])]
    grad=polynomial_grid_gradient(fields['log_volume'],axes);canonical_p=p-.5j*grad[:,:,None]*u[:,None,:]
    rows=[]
    for floor in (-70.,-100.):
        V=LowerEnergyContinuation(-50.,floor).evaluate(fields['raw_BO'])[0]+fields['ZPE_cm']-fields['ZPE_cm'][center]
        state('adiabatic_active_diagonalization',tag=tag,lower_limit_cm=floor)
        operator=contract_active_metric(u,p,fields['G'],V);e,C=eigh(operator.hamiltonian_cm);rot=operator.rotational_tensor(e[0],C[:,0])
        intrinsic=rot['tensor_cm']*CM;prob=abs(u@C[:,0])**2;prob/=prob.sum();variants=[]
        for retained in (80,120):
            retained=min(retained,len(e));vectors=u@C[:,:retained];momenta=canonical_p@C[:,:retained]
            paired=dress_lam_fixed_quadratic_bath_rotation(e[:retained],vectors,momenta,models['active_kinetic'],models['bath_kinetic'],models['bath_force'],models['coupling_a'],
                np.einsum('gs,sbr->gbr',np.sin(q),models['coupling_c_derivative']))
            tensor=intrinsic+paired['paired_tensor_cm']*CM+models['remainder_tensor_MHz']
            variants.append(dict(retained_states=retained,hybrid_ABC_MHz=np.linalg.eigvalsh(tensor)[::-1],hybrid_tensor_MHz=tensor,
                hybrid_DeltaVib_MHz=np.linalg.eigvalsh(tensor)[::-1]-np.linalg.eigvalsh(models['equilibrium_tensor_MHz'])[::-1],
                paired_DVR_tensor_MHz=paired['paired_tensor_cm']*CM))
        row=dict(lower_limit_cm=floor,ground_energy_cm=float(e[0]),gaps_cm=(e[:8]-e[0]),
            active_DVR_tensor_MHz=intrinsic,active_rotational_residual_cm=rot['response_residual_norm_cm'],variants=variants,
            probability_energy_continued=float(prob[fields['raw_BO']<-50].sum()),probability_valence_geometry_continued=float(prob[fields['valence_continued']].sum()),
            probability_outside_source_box=float(prob[np.any(abs(q)>extent+1e-12,axis=1)].sum()),
            physical_measure_orthogonality=weighted['orthogonality_error'],ZPE_range_cm=[float(fields['ZPE_cm'].min()),float(fields['ZPE_cm'].max())],
            final_DeltaVib_ready=False,numerical_convergence_not_yet_claimed=True,new_QM=0)
        name=f'floor{int(-floor)}';np.savez_compressed(folder/f'{name}_states.npz',energies_cm=e,vectors=C,physical_basis_transform=weighted['coefficient_transform'],ground_probability=prob)
        save(folder/f'{name}_result.json',row);rows.append(row);print('RESULT',json.dumps(row,default=lambda x:x.tolist()),flush=True)
    save(folder/'results.json',rows);state('adiabatic_parent_complete',tag=tag,results=str(folder/'results.json'))


if __name__=='__main__':
    try:main()
    except Exception as error:state('failed',error=str(error),traceback=traceback.format_exc());raise
