"""Four active coordinates times a quadratic 17-mode bath; remote parent pilot."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,inspect,json,os,sys,traceback
import numpy as np
ROOT=Path(os.environ['IA_CAMPAIGN_ROOT']);runtime=Path(os.environ['MATRIX_RUNTIME'])
for p in (runtime/'packages').glob('*/src'):sys.path.insert(0,str(p))
for p in (ROOT/'runtime_native_curvature').glob('*'):
 if p.is_dir():sys.path.insert(0,str(p))
sys.path.insert(0,str(ROOT/'runtime_variational'));sys.path.insert(0,str(ROOT/'runtime_periodic'))
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative
from matrix_chem.primitive_coordinates import dihedral
from matrix_dvr.hermite_bath import HermiteQuadraticBath
from matrix_dvr.periodic_hermite import PeriodicHermiteSurface
from matrix_dvr.sine_galerkin import sine_product_quadrature
from matrix_dvr.full_metric import cartesian_internal_rotation_metric
from matrix_dvr.field_continuation import SmoothEnvelopeMap,SmoothEnvelopeBath
from matrix_trinity.coupled_bath_galerkin import contract_active_quadratic_bath
OUT=ROOT/'coupled_parent_pilot'


def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True)
 def encode(x):return x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,default=encode)+'\n');temp.replace(path)

def status(stage,**fields):
 value=dict(stage=stage,host=os.uname().nodename,updated_utc=datetime.now(timezone.utc).isoformat(),new_QM=0,final_DeltaVib_ready=False,**fields);save(OUT/'status.json',value);print(json.dumps(value),flush=True)


def main():
 if os.uname().nodename not in ('Mac.homenet.telecomitalia.it','oracle.sns.it'):raise RuntimeError('Scientific numerical work must run remotely')
 source=ROOT/'analytic_4D';bathpath=source/'hermite_bath_model_positions.json'
 accepted=json.loads((source/'hermite_bath_comparison_positions.json').read_text())
 if not accepted['accepted_for_transverse_stage']:raise ValueError('Bath response was not accepted')
 bath=HermiteQuadraticBath.from_dict(json.loads(bathpath.read_text()))
 potential=PeriodicHermiteSurface.from_dict(json.loads((source/'periodic_potential.json').read_text()))
 cfg=np.load(ROOT/'chart.npz');ref=cfg['reference_A'];mass=cfg['masses_amu'];S=cfg['sonic_displacement_per_q']@np.load(source/'bath_source_polynomial.npz')['coordinate_rechart']
 definition=read_gic_definition_from_xyzin(ROOT/'smith.xyzin');chart=build_eckart_constrained_gic_chart(definition,ref,mass,tolerance=1e-12,max_iterations=120)
 primitive=int(os.environ.get('IA_PILOT_SINES','3'));quadrature=int(os.environ.get('IA_PILOT_QUADRATURE','5'));fraction=float(os.environ.get('IA_PILOT_WALL_FRACTION','.8'))
 if not 0<fraction<=1:raise ValueError('The default pilot wall fraction must stay inside the native envelope')
 bounds=np.asarray(json.loads(os.environ['IA_PILOT_NATIVE_BOUNDS']) if os.environ.get('IA_PILOT_NATIVE_BOUNDS') else np.column_stack([-fraction*bath.scale,fraction*bath.scale]),float)
 continuation=bool(np.any(abs(bounds)>bath.scale[:,None]+1e-12))
 if continuation and os.environ.get('IA_PILOT_CONTINUATION_DIAGNOSTIC')!='1':raise ValueError('Beyond-source walls require an explicit finite continuation diagnostic')
 field_margin=os.environ.get('IA_PILOT_BATH_CONTINUATION_MARGIN')
 if field_margin:
  if not continuation:raise ValueError('Bounded field continuation is for an explicit outside-source diagnostic')
  bath=SmoothEnvelopeBath(bath,SmoothEnvelopeMap(bath.scale,float(field_margin)))
 basis=sine_product_quadrature(bounds,(primitive,)*4,(quadrature,)*4)
 metric_origin=os.environ.get('IA_PILOT_METRIC_ORIGIN','frozen')
 if metric_origin not in ('frozen','mean'):raise ValueError('Declared frozen or mean metric origin required')
 q=basis['points'];N=len(q);tag=os.environ.get('IA_PILOT_TAG',f'{metric_origin}_q{quadrature}_s{primitive}_wall{fraction}');folder=OUT/tag;folder.mkdir(parents=True,exist_ok=True)
 request=dict(protocol_id='dvr-sparse-analytic-fit.v1',parent_only=True,quadrature=quadrature,sine_counts=primitive,physical_walls_native=bounds,bath_response_tolerance=.0233,bath_model_sha256=hashlib.sha256(bathpath.read_bytes()).hexdigest(),potential_sha256=hashlib.sha256((source/'periodic_potential.json').read_bytes()).hexdigest(),new_QM=0,scope='Pilot full q-dependent metric frozen in residual bath displacement about its analytic mean center. Quadratic transverse electronic field; exact analytic native metric and volume gradient at that center. No full VPT2 subtraction or final SE observable.',kinetic_form='Analytic sine derivatives in a positive weak Galerkin form with fixed physical Dirichlet walls; quadrature overlap is transformed with the same basis map for values and derivatives.')
 request['analytic_continuation_diagnostic']=continuation;request['domain_extension_qualified']=False;request['metric_origin']=metric_origin
 request['bounded_bath_continuation']=bath.mapping.to_dict() if field_margin else None
 if metric_origin=='frozen':
  request['scope']='Full q-dependent native metric frozen at the original transverse origin. The change b=b*(q)+c recenters the same quadratic electronic bath and transforms all kinetic blocks with its Jacobian; det(J)=1 leaves the frozen-origin volume density unchanged. Reported zero-J levels require domain, quadrature and bath convergence; rotational vertices are preliminary and not contracted to final constants.'
 prior=folder/'request.json'
 if prior.exists():
  old=json.loads(prior.read_text())
  if old.get('metric_origin','mean')!=metric_origin:raise ValueError('Existing cache uses another transverse metric origin')
  if old.get('bounded_bath_continuation')!=request['bounded_bath_continuation']:raise ValueError('Existing cache uses another bath continuation policy')
  for key in ('bath_model_sha256','potential_sha256','physical_walls_native','quadrature','sine_counts'):
   equal=np.allclose(old[key],request[key],atol=1e-13,rtol=0) if key=='physical_walls_native' else old[key]==request[key]
   if not equal:raise ValueError('Existing pilot cache belongs to another '+key)
 request['driver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 request['owner_sha256']={str(Path(inspect.getsourcefile(owner)).name):hashlib.sha256(Path(inspect.getsourcefile(owner)).read_bytes()).hexdigest() for owner in (sine_product_quadrature,cartesian_internal_rotation_metric,contract_active_quadratic_bath,HermiteQuadraticBath,PeriodicHermiteSurface,SmoothEnvelopeMap)}
 save(prior,request);cache=folder/'fields.npz'
 if cache.exists():
  z=np.load(cache)
  if z['q'].shape!=q.shape or not np.allclose(z['q'],q,atol=1e-13,rtol=0):raise ValueError('Cached quadrature nodes differ from the request')
  V=z['V'];Hb=z['Hb'];G=z['G'];connection=z['connection'];ar=z['ar'];br=z['br'];rr=z['rr'];G0=z['G0'];H0=z['H0']
 else:
  values=bath.evaluate(q,allow_extrapolation=continuation);Hb=values['hessian'];V=[];G=[];connection=[];ar=[];br=[];rr=[]
  atoms=np.load(source/'native_source.npz')['theta_atom_indices'];theta0=np.array([dihedral(*[int(i)-1 for i in a],ref) for a in atoms])
  def metric(x,D,DD,db):
   original=cartesian_internal_rotation_metric(x,mass,D.reshape(9,3,21),DD.reshape(9,3,21,21))
   T=np.eye(24);T[4:21,:4]=db;Ti=np.eye(24);Ti[4:21,:4]=-db
   current=Ti@original['kinetic_cm']@Ti.T
   first=np.einsum('ai,ijb,kj->akb',Ti,original['kinetic_first_cm'][:,:,4:21],Ti)
   conn=original['log_volume_gradient'][:4]
   if metric_origin=='mean':conn=conn+original['log_volume_gradient'][4:]@db
   return current,conn,first
  for k,qq in enumerate(q):
   frozen=chart.geometry_at_displacement_angstrom(S@np.r_[qq,np.zeros(17)])
   theta=np.array([dihedral(*[int(i)-1 for i in a],frozen) for a in atoms])-theta0;theta=np.arctan2(np.sin(theta),np.cos(theta))
   electronic=float(potential.evaluate(theta[None],allow_extrapolation=continuation)[0]);full=np.r_[qq,values['response'][k]]
   try:x=frozen if metric_origin=='frozen' else chart.geometry_at_displacement_angstrom(S@full)
   except (ValueError,np.linalg.LinAlgError) as error:raise ValueError(f'Native chart at transverse mean failed for node {k}, q={qq.tolist()}') from error
   B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows);aug=np.vstack([B,chart.rigid_constraint_rows]);D=np.linalg.solve(aug,np.vstack([S,np.zeros((6,21))]))
   bp=build_sparse_gic_b_matrix_derivative(definition,coordinates_angstrom=x)
   if bp.numerical_fallback_primitives:raise ValueError('Analytic metric curvature required')
   rhs=-np.einsum('iab,aj,bk->ijk',bp.to_dense(),D,D,optimize=True);DD=np.linalg.solve(aug,np.vstack([rhs.reshape(21,441),np.zeros((6,441))])).reshape(27,21,21)
   g,conn,dgb=metric(x,D,DD,values['response_first'][k]);G.append(g);connection.append(conn);ar.append(dgb[:4,21:,:].transpose(0,2,1));br.append(dgb[4:21,21:,:].transpose(0,2,1));rr.append(dgb[21:,21:,:].transpose(2,0,1));V.append(electronic+values['energy_lowering'][k])
   if k%25==0:status('building_parent_4D_native_metric',completed=k,total=N,quadrature=quadrature,sine_counts=primitive)
  G=np.array(G);connection=np.array(connection);ar=np.array(ar);br=np.array(br);rr=np.array(rr);V=np.array(V)
  center=np.argmin(np.linalg.norm(q,axis=1))
  if np.linalg.norm(q[center])>1e-10:raise ValueError('Pilot quadrature must contain the planar origin')
  G0=G[center,4:21,4:21];H0=Hb[center]
  np.savez_compressed(cache,q=q,V=V,Hb=Hb,G=G,connection=connection,ar=ar,br=br,rr=rr,G0=G0,H0=H0)
 u=basis['values'];pu=basis['momenta'];status('contracting_parent_4D_active_basis',quadrature=quadrature,primitive_states=u.shape[1])
 common=dict(log_volume_gradient=connection,maximum_bytes=4*1024**3,assembly='auto')
 initial=contract_active_quadratic_bath(u,pu,G,V,Hb,G0,H0,maximum_total_quanta=0,**common)
 active=initial.solve(min(24,u.shape[1]-1));C=active['vectors'];retained=int(os.environ.get('IA_PILOT_ACTIVE_STATES','12'));retained=min(retained,C.shape[1]);uc=u@C[:,:retained];pc=pu@C[:,:retained]
 results=[]
 for cutoff in tuple(int(n) for n in os.environ.get('IA_PILOT_BATH_QUANTA','0,1,2').split(',')):
  status('contracting_parent_4D_plus_17_mode_bath',bath_total_quanta=cutoff,retained_active=retained)
  model=contract_active_quadratic_bath(uc,pc,G,V,Hb,G0,H0,maximum_total_quanta=cutoff,active_rotation_bath_gradient_cm=ar,bath_rotation_bath_gradient_cm=br,rotation_bath_gradient_cm=rr,complete_rotational_metric=True,**common)
  status('diagonalizing_parent_coupled_4D',bath_total_quanta=cutoff,dimension=model.hamiltonian_cm.shape[0])
  states=model.solve(5);np.savez_compressed(folder/f'Q{cutoff}_states.npz',**states)
  row=dict(bath_total_quanta=cutoff,dimension=model.hamiltonian_cm.shape[0],energies_cm=states['energies_cm'],gaps_cm=states['energies_cm']-states['energies_cm'][0],eigen_residual_norm_cm=states['eigen_residual_norm_cm'],hermiticity_error_cm=model.hermiticity_error_cm,new_QM=0,final_DeltaVib_ready=False)
  psi=uc@states['vectors'][:,0].reshape(retained,model.bath_dimension);prob=np.sum(abs(psi)**2,axis=1);prob/=sum(prob)
  row['ground_outer_15percent_probability_per_axis']=[float(sum(prob[abs(q[:,i])>.85*max(abs(bounds[i]))])) for i in range(4)]
  row['ground_probability_outside_bath_source_box']=float(sum(prob[np.any(abs(q)>bath.scale+1e-12,axis=1)]))
  row['potential_minimum_cm']=float(min(V));row['analytic_continuation_diagnostic']=continuation
  save(folder/f'Q{cutoff}_result.json',row);results.append(row);print('LEVELS',json.dumps(row,default=lambda a:a.tolist()),flush=True)
 save(folder/'results.json',results);status('parent_coupled_pilot_complete',results=str(folder/'results.json'),new_SE_fit_ready=False)

if __name__=='__main__':
 try:main()
 except Exception as error:status('failed',error=str(error),traceback=traceback.format_exc());raise
