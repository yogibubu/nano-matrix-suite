"""Checkpointed ozone contraction, virtual-space and field-step controls (Oracle).

Only the published analytic source is sampled. Stretch diagonals stay 1D VPT2.
The complete finite-space check is the explicitly requested ozone reference.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from full_metric_benchmark_common import require_compute_host
from benchmark_reduced_ozone import (published_surfaces,make_bend,polynomial_terms,CM,AMU)
from matrix_zaff.incremental import InternalCoordinate,IncrementalPotential
from matrix_zaff.reduced_internal import reduced_internal_catalog,plan_reduced_acquisition,fit_reduced_internal
from matrix_pdvci import ProductOperator,ProductTerm,product_states,save_mode_archive
from matrix_pdvci.reduced_internal import perturbative_stretch_mode,reduced_potential_terms,graded_product_terms,solve_reduced_residual_control as solve_reduced_pdvci
from matrix_pdvci.curvilinear import CurvilinearMetricExpansion,curvilinear_metric_terms
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR

def configure(output, source):
 global host,root,ref,eq,g,dip,pes,source_hash
 host=require_compute_host()
 import torch
 torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
 root=Path(output);ref=np.load(root/'reference_derivatives.npz');eq=ref['equilibrium'];g=[ref[f'g{k}'] for k in range(3)];dip=[ref[f'd{k}'] for k in range(4)]
 pes,_=published_surfaces(Path(source));source_hash=json.loads((root/'report.json').read_text())['source_sha256']

import torch
def observation(q):
 q=torch.tensor(q,requires_grad=True);v=pes(q);return float(v.detach()),torch.autograd.grad(v,q)[0].detach().numpy()

def acquire(h):
 axes=tuple(InternalCoordinate('R'+str(i),'inverse_distance',float(eq[i]),(.9,1.65),4,switch=(1.7,2.5),unit='angstrom') for i in range(2))+(InternalCoordinate('theta','cosine_angle',float(eq[2]),(float(eq[2]-.5),float(eq[2]+.5)),6),)
 cat=reduced_internal_catalog(axes,['bond','bond','angle'],[(0,1),(0,2),(1,0,2)],permutation_generators=((1,0,2),))
 plan=plan_reduced_acquisition(cat,[h]*3,maximum_points=48)
 # Symmetric diagonal stencils qualify local derivatives; algebraic rank
 # alone is insufficient to control truncation error in a minimal stencil.
 points=[q.copy() for q in plan['points']]
 for axis in range(3):
  for amount in (-2.,-1.,1.,2.):
   q=eq.copy();q[axis]+=amount*h
   if not any(np.max(abs(q-other))<1e-12 for other in points):points.append(q)
 plan['points']=np.asarray(points);plan['selected_points']=len(points)
 plan['policy']='rank-complete mixed field plus symmetric diagonal derivative control'
 wide=np.tile(eq,(12,1));wide[:,2]+=np.linspace(-.5,.5,12)
 obs=[observation(q) for q in plan['points']];ext=[observation(q) for q in wide]
 extensions=[dict(axis=2,points=wide,energies=[x[0] for x in ext],gradients=[x[1] for x in ext])]
 model,fit=fit_reduced_internal(cat,plan,[x[0] for x in obs],[x[1] for x in obs],energy_reference=float(ref['f0']),source_sha256=source_hash,diagonal_extensions=extensions)
 np.savez(root/f'final_acquisition_h{h}.npz',points=plan['points'],energies=[x[0] for x in obs],gradients=[x[1] for x in obs],wide_points=wide,wide_energies=[x[0] for x in ext],wide_gradients=[x[1] for x in ext])
 (root/f'final_field_h{h}.json').write_text(json.dumps(model.to_dict(),indent=2)+'\n')
 return model,fit,len(plan['points'])+12

def construct(model,retained,grid,*,bend_model=None,width=.45):
 modes=tuple(perturbative_stretch_mode(model.derivative(eq,[2 if j==i else 0 for j in range(3)]),model.derivative(eq,[3 if j==i else 0 for j in range(3)]),model.derivative(eq,[4 if j==i else 0 for j in range(3)]),g[0][i,i]/AMU,label='R'+str(i),retained=retained) for i in range(2))+(make_bend(eq,model if bend_model is None else bend_model,*[v[(2,)*(k+2)]*CM/AMU for k,v in enumerate(g)],retained=retained,count=grid,width=width),)
 terms=[ProductTerm(1.,((i,'h1d_cm'),)) for i in range(3)]+list(reduced_potential_terms(model,modes))
 for degree in range(3):
  metric=[np.zeros_like(v) for v in g];metric[degree]=g[degree]*CM/AMU
  for t in curvilinear_metric_terms(modes,CurvilinearMetricExpansion(*metric)):
   terms+=list(graded_product_terms(t.coefficient,t.factors,modes,2-degree))
 op=ProductOperator(modes,tuple(terms));props=tuple(ProductOperator(modes,tuple(polynomial_terms(dip,component=c,modes=modes))) for c in range(3))
 return modes,op,props

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--finish',action='store_true');parser.add_argument('--output',type=Path,required=True);parser.add_argument('--source',type=Path,required=True);args=parser.parse_args()
 configure(args.output,args.source)
 report=dict(host=host,threads=2,steps=[],basis=[],selected=[],timing_scope='warm imports; energies and gradients on the published analytic PES; common equilibrium, metric and dipole derivative acquisition excluded')
 if args.finish:report=json.loads((root/'final_convergence.json').read_text())
 for h in (() if args.finish else (.005,.0025,.00125)):
  model,fit,points=acquire(h);modes,op,props=construct(model,16,88)
  states=product_states(modes,use_virtual_space=True,maximum_total_quanta=12,energy_cutoff_cm=18000.)
  H=op.compiled_matrix(states,workers=2);mu=np.stack([p.compiled_matrix(states,workers=2) for p in props]);ev,u=eigh(H,subset_by_index=(0,3));delta=ev-ev[0];mom=np.einsum('i,cij,jr->cr',u[:,0],mu,u)
  row=dict(step=h,points=points,products=len(states),origins_cm=delta.tolist(),intensities_km_mol=(IR_TRANSITION_FACTOR*delta*np.sum(abs(mom)**2,axis=0)).tolist(),fit=fit)
  report['steps'].append(row);print('STEP',row,flush=True)
  (root/'final_convergence.json').write_text(json.dumps(report,indent=2)+'\n')
 # Frozen production field; separate numerical convergence from field changes.
 if args.finish:model=IncrementalPotential.from_dict(json.loads((root/'final_field_h0.00125.json').read_text()))
 for retained,grid,quanta in ([] if args.finish else [(10,72,8),(12,80,10),(14,88,12),(16,96,14)]):
  modes,op,props=construct(model,retained,grid);states=product_states(modes,use_virtual_space=True,maximum_total_quanta=quanta,energy_cutoff_cm=20000.)
  H=op.compiled_matrix(states,workers=2);mu=np.stack([p.compiled_matrix(states,workers=2) for p in props]);ev,u=eigh(H,subset_by_index=(0,3));delta=ev-ev[0];mom=np.einsum('i,cij,jr->cr',u[:,0],mu,u)
  row=dict(retained=retained,grid=grid,maximum_total_quanta=quanta,products=len(states),origins_cm=delta.tolist(),intensities_km_mol=(IR_TRANSITION_FACTOR*delta*np.sum(abs(mom)**2,axis=0)).tolist())
  report['basis'].append(row);print('BASIS',row,flush=True)
  np.savez(root/f'final_complete_q{quanta}.npz',hamiltonian=H,properties=mu,states=states,energies_cm=ev,vectors=u,transition_matrices=np.einsum('ir,cij,js->crs',u,mu,u))
  (root/'final_convergence.json').write_text(json.dumps(report,indent=2)+'\n')
  # Target only ground + 3 fundamentals, retaining the same external domain.
  if quanta>=10:
   tick=time.perf_counter()
   try:
    result=solve_reduced_pdvci(op,states,((0,0,0),(1,0,0),(0,1,0),(0,0,1)),props,maximum_selected=256,energy_tolerance_cm=.05)
    de=result['energies_cm']-result['energies_cm'][0];strength=sum(abs(m[0])**2 for m in result['transition_matrices']);intensity=IR_TRANSITION_FACTOR*de*strength
    selected=dict(maximum_total_quanta=quanta,products=len(states),selected=result['selected_count'],origins_cm=de.tolist(),intensities_km_mol=intensity.tolist(),maximum_error_cm=float(np.max(abs(de-delta))),seconds=time.perf_counter()-tick)
    report['selected'].append(selected);print('SELECTED',selected,flush=True)
    np.savez(root/f'final_selected_q{quanta}.npz',selected=result['selected_indices'],energies_cm=result['energies_cm'],transition_matrices=np.stack(result['transition_matrices']))
   except ValueError as error:
    report['selected'].append(dict(maximum_total_quanta=quanta,error=str(error)[:300]));print('SELECTION_LIMIT',quanta,str(error)[:300],flush=True)
  (root/'final_convergence.json').write_text(json.dumps(report,indent=2)+'\n')
 modes,op,props=construct(model,14,88)
 for i,m in enumerate(modes):save_mode_archive(root/f'final_modal_{i}.npz',m)

 if args.finish:
  from matrix_pdvci.targeted import target_problem
  from matrix_pdvci.selection import DressedSelectionSettings
  from matrix_pdvci.effective import second_order_effective_property
  from scipy.sparse import csc_matrix
  complete=np.load(root/'final_complete_q12.npz');saved=np.load(root/'final_selected_q12.npz')
  matrix=csc_matrix(complete['hamiltonian']);properties=tuple(csc_matrix(x) for x in complete['properties'])
  selected=saved['selected'];external=np.array([i for i in range(matrix.shape[0]) if i not in selected])
  result,unsafe=target_problem(matrix,properties,selected,external,[(1,)]*matrix.shape[0],DressedSelectionSettings(roots=4,maximum_iterations=1,maximum_external_amplitude=.25))
  ev,u,wave,*_=result
  transition=np.stack([u.conj().T@second_order_effective_property(p,wave)@u for p in properties])
  report['saved_operator_replay']=dict(unsafe=len(unsafe),maximum_energy_difference_cm=float(np.max(abs(ev-saved['energies_cm']))),maximum_line_strength_difference_au2=float(np.max(abs(abs(transition)**2-abs(saved['transition_matrices'])**2))))
  if len(unsafe) or report['saved_operator_replay']['maximum_energy_difference_cm']>1e-8 or report['saved_operator_replay']['maximum_line_strength_difference_au2']>1e-10:raise ValueError('Saved operator replay failed')
  # Separate the diagonal fit and finite angular domain controls.
  class ExactBend:
   energy_reference=float(ref['f0'])
   def energy(self,q):return float(pes(torch.tensor(q)))
  diagonal_controls=[]
  for label,width,cut in [('fitted',.4,None),('fitted',.45,None),('fitted',.48,None),('source',.45,ExactBend())]:
   mm,oo,pp=construct(model,14,88,bend_model=cut,width=width)
   states=product_states(mm,use_virtual_space=True,maximum_total_quanta=12,energy_cutoff_cm=20000.)
   hh=oo.compiled_matrix(states,workers=2);mu=np.stack([p.compiled_matrix(states,workers=2) for p in pp]);ee,uu=eigh(hh,subset_by_index=(0,3));de=ee-ee[0]
   moment=np.einsum('i,cij,jr->cr',uu[:,0],mu,uu)
   diagonal_controls.append(dict(diagonal=label,half_domain_radian=width,origins_cm=de.tolist(),intensities_km_mol=(IR_TRANSITION_FACTOR*de*np.sum(abs(moment)**2,axis=0)).tolist()))
  report['diagonal_and_domain_control']=diagonal_controls
  timings=[]
  for repeat in range(5):
   tick=time.perf_counter();fitted,_,point_count=acquire(.00125);tfield=time.perf_counter()-tick
   tick=time.perf_counter();mm,oo,pp=construct(fitted,14,88);states=product_states(mm,use_virtual_space=True,maximum_total_quanta=12,energy_cutoff_cm=20000.);tconstruct=time.perf_counter()-tick
   tick=time.perf_counter();solved=solve_reduced_pdvci(oo,states,((0,0,0),(1,0,0),(0,1,0),(0,0,1)),pp,maximum_selected=256,energy_tolerance_cm=.05);tsolve=time.perf_counter()-tick
   timings.append(dict(field_seconds=tfield,local_and_operator_seconds=tconstruct,solver_seconds=tsolve,total_seconds=tfield+tconstruct+tsolve,points=point_count,selected=solved['selected_count'],candidates=len(states)))
  report['production_five_repetitions']=timings
  print('FINAL_CONTROLS',report['saved_operator_replay'],diagonal_controls,flush=True)
  print('TIMINGS',timings,flush=True)
  (root/'final_convergence.json').write_text(json.dumps(report,indent=2)+'\n')
