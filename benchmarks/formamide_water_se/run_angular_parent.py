"""Full physical-angle parent pilot with the original retained bath.

Both declared lower continuations leave all 13 source E/G/H jets unchanged.
They are sensitivity models, never new electronic information. All dense
values come from the frozen analytic models and general geometric owners.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,inspect,json,os,sys,traceback
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
    if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_variational'));sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_dvr.weighted_angular_galerkin import pruned_gaussian_fourier_quadrature
from matrix_dvr.retained_bath_chart import RetainedBathInternalTreeChart
from matrix_dvr.periodic_fields import PeriodicVectorField
from matrix_dvr.periodic_continuation import ContinuedPeriodicVectorField,PeriodicEnvelopeMap
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.field_continuation import SmoothEnvelopeBath,SmoothEnvelopeMap
from matrix_dvr.bath_reparameterization import ReparameterizedBath
from matrix_dvr.damped_periodic import DampedPeriodicHermiteSurface
from matrix_dvr.energy_continuation import LowerEnergyContinuation
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.internal_tree import EckartInternalTreeEmbedding
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart
from matrix_trinity.coupled_bath_galerkin import contract_active_quadratic_bath
OUT=ROOT/'angular_parent'


def save(path,value):
    def encode(x):return x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)
    path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,indent=2,default=encode)+'\n');temporary.replace(path)


def status(stage,**kw):
    item=dict(stage=stage,updated_UTC=datetime.now(timezone.utc).isoformat(),host=os.uname().nodename,new_QM=0,final_DeltaVib_ready=False,**kw)
    save(OUT/'status.json',item);print(json.dumps(item),flush=True)


def main():
    if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Remote scientific numerics only')
    source=ROOT/'analytic_4D';angular=ROOT/'global_angular_chart'
    degree=int(os.environ.get('IA_ANGULAR_DEGREE','4'));nq=int(os.environ.get('IA_ANGULAR_QUADRATURE','9'))
    kw=int(os.environ.get('IA_ANGULAR_FOURIER','3'));nw=int(os.environ.get('IA_ANGULAR_PERIODIC_QUADRATURE','17'))
    width=float(os.environ.get('IA_ANGULAR_ENVELOPE_WIDTH','.3'));margin=float(os.environ.get('IA_ANGULAR_CONTINUATION_MARGIN','.1'))
    tag=f'eckart_P{degree}_q{nq}_k{kw}_w{nw}_sigma{width}_margin{margin}'
    folder=OUT/tag;folder.mkdir(parents=True,exist_ok=True)
    paths=dict(geometry=angular/f'retained_bath_continued_margin{str(margin).replace(".","p")}.json',
        argument=angular/'active_argument_degree10.json',bath=source/'hermite_bath_model_positions.json',
        potential=angular/'damped_periodic_case9.json',samples=angular/'analytic_transport_samples.npz',
        parent=source/'native_source.npz')
    hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    cfg=np.load(paths['parent']);mass=cfg['masses_amu'];sample=np.load(paths['samples']);extent=np.max(abs(sample['q']),axis=0)
    chart=RetainedBathInternalTreeChart.from_dict(json.loads(paths['geometry'].read_text()))
    smith=build_eckart_constrained_gic_chart(read_gic_definition_from_xyzin(ROOT/'smith.xyzin'),cfg['reference_A'],mass)
    embedding=EckartInternalTreeEmbedding(chart.path.tree,cfg['reference_A'],mass,smith.rigid_constraint_rows)
    argument=ContinuedPeriodicVectorField(PeriodicVectorField.from_dict(json.loads(paths['argument'].read_text())),PeriodicEnvelopeMap(extent,margin))
    base=HermiteQuadraticBath.from_dict(json.loads(paths['bath'].read_text()))
    bath=ReparameterizedBath(SmoothEnvelopeBath(base,SmoothEnvelopeMap(base.scale,margin)),argument)
    potential=DampedPeriodicHermiteSurface.from_dict(json.loads(paths['potential'].read_text()))
    owners=(pruned_gaussian_fourier_quadrature,RetainedBathInternalTreeChart,EckartInternalTreeEmbedding,ReparameterizedBath,LowerEnergyContinuation,cartesian_internal_rotation_metric,contract_active_quadratic_bath)
    request=dict(schema='matrix.benchmark.angular_parent_request.v1',protocol_id='dvr-sparse-analytic-fit.v1',new_QM=0,
        total_degree=degree,hydrogen_quadrature=nq,fourier_order=kw,periodic_quadrature=nw,basis_envelope_width=width,
        physical_bounds_degrees=[[-90,90]]*3+[[-180,180]],source_hashes=hashes,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owner_hashes={Path(inspect.getsourcefile(o)).name:hashlib.sha256(Path(inspect.getsourcefile(o)).read_bytes()).hexdigest() for o in owners},
        continuation_join_cm=-50.,continuation_lower_limits_cm=[-70.,-100.],
        continuation_rationale='Below all acquired scalar-plus-response energies and below the approximately -47 cm-1 relaxed water minimum; limits are explicit sensitivity assumptions, not rigorous global bounds',
        metric_scope='Full q-dependent internal/rotation metric, frozen in retained bath displacement; mixed kinetic blocks and original bath coordinates retained',
        matched_VPT2_not_yet_subtracted=True,final_DeltaVib_ready=False)
    if (folder/'request.json').exists():
        old=json.loads((folder/'request.json').read_text())
        if {k:v for k,v in old.items() if k!='driver_sha256'}!={k:v for k,v in request.items() if k!='driver_sha256'}:
            raise ValueError('Existing angular cache belongs to a different immutable numerical request')
        if old['driver_sha256']!=request['driver_sha256']:
            save(folder/f'request_driver_{old["driver_sha256"]}.json',old)
    save(folder/'request.json',request);status('constructing_full_domain_weighted_basis',tag=tag)
    origin=chart.internal_jet(np.zeros(4))
    zero=embedding.cartesian_jet(chart.path.reference_values,origin['first'],origin['second'])
    reference_metric=cartesian_internal_rotation_metric(zero['geometry_A'],mass,zero['tangent'].reshape(9,3,21))
    reference_cross=float(np.max(abs(reference_metric['kinetic_cm'][:21,21:])))
    if reference_cross>1e-8:raise ValueError('Reference internal/rotation metric is not in the SMITH Eckart frame')
    save(folder/'reference_frame_audit.json',dict(reference_internal_rotation_cross_cm=reference_cross,
        equilibrium_ABC_MHz=np.linalg.eigvalsh(.5*reference_metric['kinetic_cm'][21:,21:])[::-1]*29979.2458,
        first_constraint_error=zero['constraint_first_error'],second_constraint_error=zero['constraint_second_error']))
    basis=pruned_gaussian_fourier_quadrature([np.pi/2]*3,[width]*3,degree,[nq]*3,kw,nw)
    q=basis['points'];N=len(q);center=int(np.argmin(np.linalg.norm(q,axis=1)))
    if np.linalg.norm(q[center])>1e-10:raise ValueError('Origin missing from quadrature')
    status('basis_ready',tag=tag,quadrature_nodes=N,primitive_states=basis['values'].shape[1],orthogonality_error=basis['orthogonality_error'])
    cache=folder/'fields.npz'
    if cache.exists():
        z=np.load(cache)
        if not np.allclose(z['q'],q,atol=1e-13,rtol=0):raise ValueError('Different cached quadrature')
        fields={key:z[key] for key in ('rawV','Hb','G','connection','ar','br','rr','G0','H0')}
    else:
        values=bath.evaluate(q,allow_extrapolation=True);rawV=potential.evaluate(q,allow_extrapolation=True)+values['energy_lowering']
        internal=chart.internal_jets(q);a=chart.path.active_indices;b=chart.path.bath_indices
        natural=np.tile(chart.path.reference_values,(N,1));natural[:,a]+=q;natural[:,b]+=chart.path.path_field.evaluate(q)
        G=[];connection=[];ar=[];br=[];rr=[]
        for k,theta in enumerate(q):
            T=internal['first'][k];Q=internal['second'][k]
            realized=embedding.cartesian_jet(natural[k],T,Q)
            x,D,DD=realized['geometry_A'],realized['tangent'],realized['second']
            original=cartesian_internal_rotation_metric(x,mass,D.reshape(9,3,21),DD.reshape(9,3,21,21))
            Ti=np.eye(24);Ti[4:21,:4]=-values['response_first'][k]
            current=Ti@original['kinetic_cm']@Ti.T
            first=np.einsum('ai,ijb,kj->akb',Ti,original['kinetic_first_cm'][:,:,4:21],Ti)
            G.append(current);connection.append(original['log_volume_gradient'][:4])
            ar.append(first[:4,21:,:].transpose(0,2,1));br.append(first[4:21,21:,:].transpose(0,2,1));rr.append(first[21:,21:,:].transpose(2,0,1))
            if k%100==0:status('building_full_domain_mass_metric',tag=tag,completed=k,total=N)
        fields=dict(rawV=rawV,Hb=values['hessian'],G=np.array(G),connection=np.array(connection),ar=np.array(ar),br=np.array(br),rr=np.array(rr))
        fields.update(G0=fields['G'][center,4:21,4:21],H0=fields['Hb'][center])
        np.savez_compressed(cache,q=q,**fields)
    # Known electronic points and all of their local jets must be untouched.
    srcvalues=bath.evaluate(cfg['theta'],allow_extrapolation=True)
    scalar_source=potential.evaluate(cfg['theta'],allow_extrapolation=True)+srcvalues['energy_lowering']
    if scalar_source.min()<=request['continuation_join_cm']:raise ValueError('Continuation would change an acquired source point')
    u,p=basis['values'],basis['momenta'];rows=[]
    for floor in request['continuation_lower_limits_cm']:
        continuation=LowerEnergyContinuation(request['continuation_join_cm'],floor)
        V=continuation.evaluate(fields['rawV'])[0]
        common=dict(log_volume_gradient=fields['connection'],maximum_bytes=32*1024**3,assembly='auto')
        status('contracting_angular_parent_active_basis',tag=tag,lower_limit_cm=floor)
        initial=contract_active_quadratic_bath(u,p,fields['G'],V,fields['Hb'],fields['G0'],fields['H0'],maximum_total_quanta=0,**common)
        active=initial.solve(min(32,u.shape[1]-1));retained=int(os.environ.get('IA_ANGULAR_RETAINED_STATES','20'))
        C=active['vectors'][:,:retained];uc=u@C;pc=p@C
        for cutoff in (0,1,2):
            status('contracting_angular_parent_bath',tag=tag,lower_limit_cm=floor,bath_total_quanta=cutoff)
            model=contract_active_quadratic_bath(uc,pc,fields['G'],V,fields['Hb'],fields['G0'],fields['H0'],maximum_total_quanta=cutoff,
                active_rotation_bath_gradient_cm=fields['ar'],bath_rotation_bath_gradient_cm=fields['br'],rotation_bath_gradient_cm=fields['rr'],complete_rotational_metric=True,**common)
            state=model.solve(6);name=f'floor{int(-floor)}_Q{cutoff}'
            np.savez_compressed(folder/f'{name}_states.npz',**state,active_expansion=C)
            row=dict(lower_limit_cm=floor,bath_total_quanta=cutoff,dimension=model.hamiltonian_cm.shape[0],energies_cm=state['energies_cm'],
                gaps_cm=state['energies_cm']-state['energies_cm'][0],eigen_residual_norm_cm=state['eigen_residual_norm_cm'],
                source_energy_continuation_change_cm=float(np.max(abs(continuation.evaluate(scalar_source)[0]-scalar_source))),
                raw_minimum_on_quadrature_cm=float(fields['rawV'].min()),continued_minimum_on_quadrature_cm=float(V.min()),
                physical_bounds_degrees=request['physical_bounds_degrees'],spectral_convergence_qualified=False,final_DeltaVib_ready=False,new_QM=0)
            psi=uc@state['vectors'][:,0].reshape(retained,model.bath_dimension);prob=np.sum(abs(psi)**2,axis=1);prob/=prob.sum()
            row['quadrature_probability_outside_angular_source_box']=float(prob[np.any(abs(q)>extent+1e-12,axis=1)].sum())
            row['quadrature_probability_where_energy_continued']=float(prob[fields['rawV']<request['continuation_join_cm']].sum())
            try:
                rot=model.rotational_tensor(state['energies_cm'][0],state['vectors'][:,0])
                row['effective_ABC_MHz']=np.linalg.eigvalsh(rot['tensor_cm'])[::-1]*29979.2458
                row['rotational_response_residual_cm']=rot['response_residual_norm_cm']
            except (ValueError,RuntimeError) as exc:row['rotational_contraction_error']=str(exc)
            save(folder/f'{name}_result.json',row);rows.append(row);print('RESULT',json.dumps(row,default=lambda x:x.tolist()),flush=True)
    save(folder/'results.json',rows);status('angular_parent_batch_complete',tag=tag,results=str(folder/'results.json'))


if __name__=='__main__':
    try:main()
    except Exception as exc:status('failed',error=str(exc),traceback=traceback.format_exc());raise
