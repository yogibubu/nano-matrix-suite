"""Native three-H LOCK DVR diagnostic on a validated analytic BO surface.

Full variable metric, all rotation couplings, and dipole surface. No electronic
calls. Frozen nine-mode in-plane bath: this diagnostic is not a final DeltaVib.
"""
from pathlib import Path
from datetime import datetime,timezone
import json,os,traceback
import hashlib
import numpy as np
from fit_three_hydrogen_surface import ROOT,BASE,OUT,save,design
from refine_three_hydrogen_surface import energy
from coordinate_grids import confined_dvr_grid
from matrix_smith import read_gic_definition_from_xyzin,build_eckart_constrained_gic_chart,build_gic_b_matrix
from matrix_dvr.lam_metric import lam_rotation_surface_from_metric_tensors
from matrix_rovib.lam_rotation import write_lam_rotation_surface,write_lam_rotation_result,solve_lam_rotation,LAM_KINETIC_CONVENTION
DVR=BASE/os.environ.get('FAM_DVR_OUT','DVR_3D_fixed_walls');ROT=505379.0090099937;CM_MHZ=29979.2458

def status(stage,**kw):
 r=dict(stage=stage,updated_utc=datetime.now(timezone.utc).isoformat(),host=os.uname().nodename,**kw);save(DVR/'status.json',r);print(json.dumps(r),flush=True)
def main():
 if 'oracle' not in os.uname().nodename and os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Numerical DVR runs only remotely')
 if LAM_KINETIC_CONVENTION!='matrix.lock.primitive_kinetic_flux.v3':raise RuntimeError('Corrected canonical kinetic runtime required')
 modelpath=Path(os.environ.get('FAM_DVR_MODEL_PATH',str(OUT/'selected_potential.json')))
 model=json.loads(modelpath.read_text())
 if not model['qualified_for_DVR']:raise RuntimeError('Analytic potential did not pass the heldout/positivity/anchor gates')
 box=np.asarray(json.loads(os.environ['FAM_DVR_DIAGNOSTIC_BOX']) if os.environ.get('FAM_DVR_DIAGNOSTIC_BOX') else model['DVR_box_q'],float)
 extent=np.array(model['sample_extent_q'])
 if box.shape!=(3,2) or not np.all(np.isfinite(box)) or np.any(box[:,0]>=box[:,1]):raise ValueError('Finite ordered three-coordinate diagnostic box required')
 continuation=bool(np.any(abs(box)>extent[:,None]+1e-12))
 if continuation and os.environ.get('FAM_DVR_ALLOW_ANALYTIC_CONTINUATION_DIAGNOSTIC')!='1':raise ValueError('Beyond-sample domain requires an explicit analytic-continuation diagnostic request')
 if continuation and not os.environ.get('FAM_DVR_DIAGNOSTIC_BOX'):raise ValueError('An explicit finite continuation box is required')
 from scipy.spatial import ConvexHull
 sampled=np.load(BASE/'native_modal_source_3D.npz')['q'];hull=ConvexHull(np.concatenate([sampled,-sampled]));support=hull.equations
 cfg=np.load(BASE/'chart_3D.npz');ref=cfg['reference_A'];m=cfg['masses_amu'];S=cfg['sonic_displacement_per_q'];definition=read_gic_definition_from_xyzin(ROOT/'DVR_NH2/smith.xyzin');chart=build_eckart_constrained_gic_chart(definition,ref,m,max_iterations=80,tolerance=1e-12)
 dm=json.loads((OUT/'dipole_model.json').read_text());frame=np.array(dm['frame_columns_in_chart']);results=[]
 grid_shapes=json.loads(os.environ['FAM_DVR_GRID_SHAPES']) if os.environ.get('FAM_DVR_GRID_SHAPES') else [(int(v),)*3 for v in os.environ.get('FAM_DVR_GRIDS','25,33').split(',')]
 for requested_shape in grid_shapes:
  if len(requested_shape)!=3 or any(isinstance(n,bool) or int(n)!=n or n<5 for n in requested_shape):raise ValueError('Three integer grid dimensions >=5 required')
  shape=tuple(map(int,requested_shape));size=shape[0] if len(set(shape))==1 else 'x'.join(map(str,shape))
  axes=tuple(confined_dvr_grid(lo,hi,n) for (lo,hi),n in zip(box,shape));q=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3);cache=DVR/f'grid{size}_native_geometry.npz'
  outside=np.any(q@support[:,:3].T+support[:,3]>1e-10,axis=1)
  beyond=np.any(abs(q)>extent[None,:]+1e-12,axis=1)
  v=energy(model,q).reshape(shape)
  if not np.all(np.isfinite(v)) or v.min() < -1e-3:raise RuntimeError('Analytic potential fails positivity on the diagnostic domain')
  save(DVR/f'grid{size}_domain_request.json',dict(physical_walls_q=box.tolist(),grid_shape=shape,mesh_spacing_q=[float(a[1]-a[0]) for a in axes],sampled_axis_extents_q=extent.tolist(),analytic_continuation_requested=continuation,domain_extension_qualified=False,potential_minimum_cm=float(v.min()),source_points=95,new_QM_jobs=0,potential_model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
  if cache.exists():
   c=np.load(cache)
   if c['q'].shape!=q.shape or not np.allclose(c['q'],q,atol=1e-13,rtol=0):raise RuntimeError('Cached geometry belongs to a different physical domain')
   xyz=c['geometry_A'];tangent=c['tangents_A_per_q']
  else:
   geometries=[];derivatives=[]
   for k,p in enumerate(q):
    x=chart.geometry_at_displacement_angstrom(S@p);B=np.asarray(build_gic_b_matrix(definition,coordinates_angstrom=x).rows);D=np.linalg.solve(np.vstack([B,chart.rigid_constraint_rows]),np.vstack([S,np.zeros((6,3))]));geometries.append(x);derivatives.append(D.reshape(6,3,3))
    if k%500==0:status('building_native_3D_metric',grid=size,completed=k,total=len(q))
   xyz=np.array(geometries).reshape(shape+(6,3));tangent=np.array(derivatives).reshape(shape+(6,3,3));np.savez_compressed(cache,geometry_A=xyz,tangents_A_per_q=tangent,q=q)
  mu=[]
  for component in dm['component_models']:mu.append(design(q,component['powers'],np.array(dm['scale']),(0,0,0))@component['coefficients'])
  mu=(np.stack(mu,axis=-1)@frame.T).reshape(shape+(3,));x=xyz-np.einsum('i,...ia->...a',m,xyz)[...,None,:]/m.sum();d=tangent-np.einsum('i,...iam->...am',m,tangent)[...,None,:,:]/m.sum();second=np.einsum('i,...ia,...ib->...ab',m,x,x);I=np.trace(second,axis1=-2,axis2=-1)[...,None,None]*np.eye(3)-second;cross=np.cross(x[...,None,:],d.swapaxes(-1,-2)).swapaxes(-1,-2);C=np.einsum('i,...iam->...am',m,cross);G=np.einsum('i,...iam,...ian->...mn',m,d,d)
  surface=lam_rotation_surface_from_metric_tensors(axes,v*CM_MHZ,I,C,G,periodic=(False,False,False),labels=('q1_NH2_oop','q3_CN_torsion','q4_HCO_oop'),dipole_au=mu,metadata=dict(protocol_id='dvr-sparse-analytic-fit.v1',native_coordinate_owner='ORACLE/SMITH ESALC-I',potential_model=str(modelpath),status='DIAGNOSTIC_NOT_FINAL_DELTAVIB',nine_in_plane_modes_frozen=True,new_QM_jobs=0))
  source=write_lam_rotation_surface(DVR/f'grid{size}_surface.npz',surface)
  for retained in tuple(int(v) for v in os.environ.get('FAM_DVR_RETAINED_STATES','40,80').split(',')):
   status('LOCK_3D_diagonalization',grid=size,retained_states=retained,isotopologue='parent')
   result=solve_lam_rotation(surface,j_values=(0,1),lam_state_count=retained,level_count=8,diagonalizer_backend='arpack',primitive_basis='dvr',workers=1);path=write_lam_rotation_result(DVR/f'grid{size}_states{retained}_levels.json',result,surface_path=source);lev=json.loads(path.read_text());gaps=np.sort([r['energy_MHz'] for r in lev['blocks']['1']])[:3]-lev['ground_energy_MHz'];lo,mid,hi=gaps;ABC=np.array([mid+hi-lo,lo+hi-mid,lo+mid-hi])/2;x0=ref-np.average(ref,axis=0,weights=m);I0=sum(mm*(r@r*np.eye(3)-np.outer(r,r)) for mm,r in zip(m,x0));Be=ROT/np.linalg.eigvalsh(I0);vec=result.basis.vectors;prob=abs(vec[:,0])**2;prob/=prob.sum();edge=[float(np.sum(prob[abs(q[:,a])>.85*max(abs(axes[a]))])) for a in range(3)]
   mu_flat=mu.reshape(-1,3);transition=vec.conj().T@(mu_flat*vec[:,0,None]);strength=np.sum(abs(transition)**2,axis=1);levels=np.array(lev['lam_basis_energies_MHz']);gaps0=(levels-levels[0])/CM_MHZ
   physical_edge=[float(prob[abs(q[:,a])>.85*max(abs(box[a]))].sum()) for a in range(3)]
   row=dict(grid=size,grid_shape=list(shape),physical_Dirichlet_walls_q=box.tolist(),primitive_nodes='interior; fixed zero ghost nodes at physical walls',retained_states=retained,isotopologue='parent',effective_ABC_MHz=ABC.tolist(),DVR_minus_planar_Be_MHz=(ABC-Be).tolist(),J0_gaps_cm=gaps0[:12].tolist(),ground_outer_15percent_probability_per_axis=physical_edge,ground_outer_15percent_of_node_extent_probability_per_axis=edge,ground_probability_outside_sampled_convex_hull=float(prob[outside].sum()),grid_fraction_outside_sampled_convex_hull=float(outside.mean()),ground_probability_beyond_sampled_axis_extents=float(prob[beyond].sum()),analytic_continuation_requested=continuation,domain_extension_qualified=False if os.environ.get('FAM_DVR_DIAGNOSTIC_BOX') else None,potential_model_sha256=hashlib.sha256(modelpath.read_bytes()).hexdigest(),IR_transition_strength_au2=strength.tolist(),IR_transition_gaps_cm=gaps0.tolist(),scope='Frozen nine-mode bath; unqualified final DeltaVib. Numerical grid convergence, physical domain, analytic continuation and boundary probability must be assessed; matched VPT2 subtraction and bath correction remain.');results.append(row);save(DVR/'results.json',results)
 status('diagnostic_complete',final_DeltaVib_ready=False,new_QM_jobs=0)
if __name__=='__main__':
 try:main()
 except Exception as e:status('failed',error=str(e),traceback=traceback.format_exc());raise
