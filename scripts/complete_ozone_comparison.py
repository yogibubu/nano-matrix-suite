"""Consolidate independently converged ozone controls and five-repeat costs."""
import sys,os

def extended_ozone_comparison():
 import json,time
 from pathlib import Path
 import numpy as np
 from scipy.linalg import eigh
 from full_metric_benchmark_common import require_compute_host
 from reference_ozone_full_ci import ozone_normal_mapping,assign_extended_bands
 from matrix_pdvci import load_mode_archive,ProductOperator
 from matrix_pdvci.vp2td_input import load_reference
 from matrix_pdvci.reduced_internal import solve_reduced_pdvci
 from benchmark_reduced_ozone import polynomial_terms
 from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2
 from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,sonic_gvpt2_spectrum,IR_TRANSITION_FACTOR
 host=require_compute_host();root=Path('docs/science/ozone_reduced_20261122/oracle')
 data=np.load(root/'reference_derivatives.npz');field,frequencies,displacement=ozone_normal_mapping(data)
 inverse=np.linalg.inv(displacement)
 local=tuple(load_mode_archive(root/f'final_modal_{i}.npz')for i in range(3))
 source=np.load(root/'final_complete_q12.npz');states=tuple(map(tuple,source['states']));H=source['hamiltonian'];mu=source['properties']
 def character_operators(modes,basis):
  answer=[]
  for first,second in ((0,None),(1,None),(2,None),(0,0),(0,1),(0,2)):
   if second is None:tensors=(0.,inverse[first])
   else:tensors=(0.,np.zeros(3),np.outer(inverse[first],inverse[second])+np.outer(inverse[second],inverse[first]))
   operator=ProductOperator(modes,tuple(polynomial_terms(tensors,modes=modes)))
   answer.append(operator.compiled_matrix(basis,workers=2))
  return np.asarray(answer)
 chars=character_operators(local,states)
 def lines(e,v,dipole,character):
  origins=e-e[0];moments=np.einsum('i,cij,jr->cr',v[:,0],dipole,v)
  intensity=IR_TRANSITION_FACTOR*origins*np.sum(abs(moments)**2,axis=0)
  strengths=abs(np.einsum('i,cij,jr->cr',v[:,0],character,v))**2
  return assign_extended_bands(origins,intensity,strengths)
 controls=[]
 e,u=eigh(H,subset_by_index=(0,6));complete=lines(e,u,mu,chars)
 controls.append(dict(maximum_total_quanta=12,products=len(states),bands=complete))
 larger=root/'final_complete_q14.npz'
 if larger.exists():
  from converge_reduced_ozone import configure,construct
  from matrix_zaff.incremental import IncrementalPotential
  configure(root,root.parent/'source');model=IncrementalPotential.from_dict(json.loads((root/'final_field_h0.00125.json').read_text()))
  modes,_,_=construct(model,16,96);z=np.load(larger)
  ee,vv=eigh(z['hamiltonian'],subset_by_index=(0,6))
  bands=lines(ee,vv,z['properties'],character_operators(modes,tuple(map(tuple,z['states']))))
  controls.append(dict(maximum_total_quanta=14,products=len(z['states']),bands=bands))
 ref,_=load_reference(root/'algebraic_complete_reference.npz',use_native=False)
 targets=((0,0,0),(0,0,1),(1,0,0),(0,1,0),(0,0,2),(1,0,1),(0,1,1))
 tick=time.perf_counter()
 solved=solve_reduced_pdvci(ProductOperator(local,()),states,targets,reference=ref,
  reference_states=tuple((i,)for i in range(len(states))),maximum_selected=len(states),
  energy_tolerance_cm=.05,property_relative_tolerance=.005,selection_batch=32,maximum_iterations=40)
 result=solved['algebraic_result'];moments=np.stack(solved['transition_matrices'])
 origins=result.energies_cm-result.energies_cm[0]
 intensity=IR_TRANSITION_FACTOR*origins*np.sum(abs(moments[:,0,:])**2,axis=0)
 indices=solved['selected_indices'];vectors=result.vectors
 character=abs(np.einsum('i,cij,jr->cr',vectors[:,0],chars[:,indices][:,:,indices],vectors))**2
 pdvci=assign_extended_bands(origins,intensity,character)
 de=max(abs(a['origin_cm']-b['origin_cm'])for a,b in zip(pdvci,complete))
 di=max(abs(a['intensity_km_mol']-b['intensity_km_mol'])/max(abs(b['intensity_km_mol']),1e-8)for a,b in zip(pdvci,complete))
 if de>.2 or di>.01:raise ValueError(f'Extended PDVCI fails same-Hamiltonian tolerance: {de} cm-1, {di} relative intensity')
 dp=SonicPropertyDerivatives(np.einsum('ca,ai->ci',data['d1'],displacement),
  np.einsum('cab,ai,bj->cij',data['d2'],displacement,displacement),
  np.einsum('dabc,ai,bj,ck->dijk',data['d3'],displacement,displacement,displacement))
 gv=solve_sonic_gvpt2(field,max_quanta=3,resonance_policy='gdv')
 requested=tuple(tuple(row['normal_state'])for row in complete)
 spectrum=sonic_gvpt2_spectrum(gv,dipole=dp,field=field,transition_states=requested)
 gvrows=[]
 for row in complete:
  i=spectrum.states.index(tuple(row['normal_state']))
  gvrows.append(dict(label=row['label'],normal_state=row['normal_state'],origin_cm=float(spectrum.transition_energies_cm[i]),intensity_km_mol=float(spectrum.ir_intensities_km_mol[i])))
 report=dict(host=host,scope='common published PES/DMS; solver error separated from reduced-field approximation',
  target_labels=[r['label']for r in complete],reduced_complete_CI=controls,pdvci=pdvci,gvpt2=gvrows,
  selected_products=solved['selected_count'],same_Hamiltonian_products=len(states),
  maximum_same_Hamiltonian_frequency_error_cm=de,maximum_same_Hamiltonian_intensity_relative_error=di,
  external_state_sums=0,complete_X_rebuilt=False,seconds=time.perf_counter()-tick,
  selection_history=solved['selection_history'],diagnostics=solved['diagnostics'])
 (root/'extended_band_comparison.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist()if isinstance(x,np.ndarray)else float(x))+'\n')
 np.savez(root/'extended_band_solution.npz',states=np.asarray(solved['solver'].states),energies_cm=result.energies_cm,
  vectors=vectors,transition_matrices=moments,complete_energies_cm=e,complete_vectors=u)
 print('EXTENDED_BAND_COMPARISON',json.dumps({k:v for k,v in report.items()if k not in ('selection_history','diagnostics','reduced_complete_CI')}),flush=True)

def shared_gradient_ozone_comparison():
 import json,time
 from pathlib import Path
 import numpy as np
 from scipy.linalg import eigh
 from matrix_architect.reduced_internal_protocol import shared_gradient_starting_field
 from matrix_zaff.incremental import IncrementalPotential
 from matrix_pdvci import ProductOperator,ProductTerm,ContractedModeBasis,product_states
 from matrix_pdvci.product_algebraic import product_reference_with_accurate_modes
 from matrix_pdvci.reduced_internal import reduced_potential_terms,perturbative_stretch_mode,solve_reduced_pdvci
 from matrix_pdvci.vp2td_input import save_reference
 from benchmark_reduced_ozone import polynomial_terms,CM,AMU
 from converge_reduced_ozone import configure,construct
 from reference_ozone_full_ci import ozone_normal_mapping,assign_extended_bands
 from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
 from full_metric_benchmark_common import require_compute_host
 host=require_compute_host();base=Path('docs/science/ozone_reduced_20261122/oracle');root=base/'shared_gradient_start';root.mkdir(exist_ok=True)
 configure(base,base.parent/'source');ref=np.load(base/'reference_derivatives.npz');eq=ref['equilibrium']
 tick=time.perf_counter();obs=np.load(base/'final_acquisition_h0.00125.npz')
 field=shared_gradient_starting_field(obs['points']-eq,obs['gradients'],reference_gradient=ref['f1'])
 extraction=time.perf_counter()-tick
 np.savez(root/'starting_field.npz',**{k:v for k,v in field.items()if isinstance(v,np.ndarray)})
 model=IncrementalPotential.from_dict(json.loads((base/'final_field_h0.00125.json').read_text()))
 normal,_,displacement=ozone_normal_mapping(ref);inverse=np.linalg.inv(displacement)
 baseline=json.loads((base/'extended_band_comparison.json').read_text())
 reports=[]
 for retained,grid,quanta in ((14,88,12),(16,96,14)):
  start=time.perf_counter();oldm,oldop,oldprops=construct(model,retained,grid)
  modes=tuple(perturbative_stretch_mode(field['f2_native'][i,i],field['f3_native'][i,i,i],
    model.derivative(eq,[4 if j==i else 0 for j in range(3)]),ref['g0'][i,i]/AMU,label='R'+str(i),retained=retained)for i in range(2))+(oldm[2],)
  oldmixed=reduced_potential_terms(model,modes)
  newmixed=polynomial_terms((0.,np.zeros(3),field['f2_native']*CM,field['f3_native']*CM),mixed_only=True,modes=modes)
  terms=oldop.terms+tuple(ProductTerm(-t.coefficient,t.factors)for t in oldmixed)+tuple(newmixed)
  op=ProductOperator(modes,terms);properties=tuple(ProductOperator(modes,p.terms)for p in oldprops)
  states=product_states(modes,use_virtual_space=True,maximum_total_quanta=quanta,energy_cutoff_cm=20000.)
  H=op.compiled_matrix(states,workers=2);mu=np.stack([p.compiled_matrix(states,workers=2)for p in properties])
  character=[]
  for first,second in ((0,None),(1,None),(2,None),(0,0),(0,1),(0,2)):
   ts=(0.,inverse[first])if second is None else(0.,np.zeros(3),np.outer(inverse[first],inverse[second])+np.outer(inverse[second],inverse[first]))
   character.append(ProductOperator(modes,tuple(polynomial_terms(ts,modes=modes))).compiled_matrix(states,workers=2))
  character=np.asarray(character)
  e,v=eigh(H,subset_by_index=(0,6));origins=e-e[0];moments=np.einsum('i,cij,jr->cr',v[:,0],mu,v)
  intensity=IR_TRANSITION_FACTOR*origins*np.sum(abs(moments)**2,axis=0)
  strengths=abs(np.einsum('i,cij,jr->cr',v[:,0],character,v))**2
  bands=assign_extended_bands(origins,intensity,strengths)
  report=dict(products=len(states),retained=retained,grid=grid,maximum_total_quanta=quanta,bands=bands,
              operator_and_complete_solution_seconds=time.perf_counter()-start)
  np.savez(root/f'complete_q{quanta}.npz',states=states,hamiltonian=H,properties=mu,character=character,energies_cm=e,vectors=v)
  reports.append(report);print('STARTING_FIELD_BASIS',quanta,json.dumps(report),flush=True)
  if quanta==12:
   levels=sum(m.energies_cm[np.asarray(states)[:,i]]for i,m in enumerate(modes));n=len(states)
   finite=ContractedModeBasis('shared-gradient-domain','finite-modal-reference',levels,4,n,n,
       {'identity':np.eye(n),'coupling':H-np.diag(levels),**{f'mu{k}':x for k,x in enumerate(mu)}},
       {'physical_products':np.asarray(states).tolist(),'diagonal_stretches':'one-dimensional VPT2; immutable'})
   props={f'mu{k}':(((1.,((0,f'mu{k}'),),()),),(),())for k in range(3)}
   prep=time.perf_counter();reference=product_reference_with_accurate_modes((),(finite,),((1.,((0,'coupling'),),()),),(),properties=props,resonance_window_cm=1e-8)
   save_reference(root/'complete_reference.npz',reference,provenance={'field':'native shared-gradient starting field','external_state_sums':0},include_native=False)
   report['reference_preparation_seconds']=time.perf_counter()-prep
   target=((0,0,0),(0,0,1),(1,0,0),(0,1,0),(0,0,2),(1,0,1),(0,1,1))
   samples=[]
   for repeat in range(5):
    t=time.perf_counter();solved=solve_reduced_pdvci(ProductOperator(modes,()),states,target,reference=reference,
       reference_states=tuple((i,)for i in range(n)),maximum_selected=n,energy_tolerance_cm=.15,
       property_relative_tolerance=.01,selection_batch=32,maximum_iterations=40)
    samples.append(time.perf_counter()-t)
   result=solved['algebraic_result'];a=solved['selected_indices'];transition=np.stack(solved['transition_matrices'])
   en=result.energies_cm-result.energies_cm[0];ii=IR_TRANSITION_FACTOR*en*np.sum(abs(transition[:,0,:])**2,axis=0)
   cc=abs(np.einsum('i,cij,jr->cr',result.vectors[:,0],character[:,a][:,:,a],result.vectors))**2
   pd=assign_extended_bands(en,ii,cc)
   report.update(pdvci=pd,selected_products=solved['selected_count'],selection_converged=bool(solved['converged']),
      selected_seconds_samples=samples,selected_seconds_median=float(np.median(samples)),external_state_sums=0,
      maximum_same_H_frequency_error_cm=max(abs(a['origin_cm']-b['origin_cm'])for a,b in zip(pd,bands)))
   np.savez(root/'pdvci_solution.npz',states=np.asarray(solved['solver'].states),energies_cm=result.energies_cm,vectors=result.vectors,transition_matrices=transition)
 report=dict(host=host,schema='matrix.ozone.shared_gradient_start.v3',field_extraction_seconds=extraction,
   observations_reused=len(obs['points']),new_electronic_points=0,native_cubic_constants=9,
   local_diagonal_profiles='same acquired radial quartic derivatives and interpolated bend cut; no new full-field data',
   kinetic='same complete acquired curvilinear metric; no chemical filter',cases=reports,
   gvpt2=baseline['gvpt2'],published_surface_reference=json.loads((base/'full_ci_extended_report.json').read_text())[-1]['bands'],
   field_audit={k:v for k,v in field.items()if not isinstance(v,np.ndarray)},
   cost_scope='field extraction, operator construction, one-time dressing preparation, five repeated selected solves; historical acquisition reported separately')
 (root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
 print('SHARED_GRADIENT_OZONE_DONE',flush=True)


def ozone_lock_spectrum():
 """Project existing full-PES vertices and let LOCK calculate resolved lines."""
 import json,time
 from types import SimpleNamespace
 from pathlib import Path
 import numpy as np
 import torch
 from full_metric_benchmark_common import require_compute_host
 from reference_ozone_full_ci import build_complete_ozone_operator
 from matrix_trinity.polyspherical_kinetic import apply_modal_products
 from matrix_rovib.full_metric_rovib import coupled_contracted_rovibrational_lines
 host=require_compute_host();torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
 root=Path('docs/science/ozone_reduced_20261122/oracle');out=root/'lock_spectrum';out.mkdir(exist_ok=True)
 data=np.load(root/'reference_derivatives.npz');start=time.perf_counter();reports=[]
 for size,nq in ((12,30),):
  h,c,r,grid,raw=build_complete_ozone_operator(data,root.parent/'source',size,nq)
  saved=np.load(root/f'full_ci_extended_{size}_{nq}.npz');e=saved['energies_cm'];v=saved['vectors']
  cache=out/f'vibrational_reference_{size}_{nq}_96.npz'
  if cache.exists():
   z=np.load(cache);e=z['energies_cm'];v=z['vectors']
  else:
   from scipy.sparse.linalg import eigsh
   e,v=eigsh(h,k=96,which='SA',tol=1e-10,v0=np.random.default_rng(20261124).normal(size=h.shape[0]));order0=np.argsort(e);e=e[order0];v=v[:,order0]
   np.savez(cache,energies_cm=e,vectors=v)
  shape=(size,)*3
  contract=lambda terms,u:u.conj().T@(terms@u if hasattr(terms,'matmat')else apply_modal_products(terms,u,shape))
  with torch.no_grad():mu=raw(torch.tensor(grid)).numpy()
  theta=grid[:,2]/2;body=np.stack((mu[:,0]*np.sin(theta)+mu[:,1]*np.cos(theta),np.zeros(len(grid)),mu[:,0]*np.cos(theta)-mu[:,1]*np.sin(theta)),axis=1)
  # Bond-fixed Cartesian x,y,z correspond to b,c,a in the shared Ir convention.
  order=np.array([2,0,1]);wave=h.evaluate_grid(v)
  for keep in (4,8,12,24,48,96):
   u=v[:,:keep];cor=np.asarray([contract(c[a],u)for a in order]);rot=np.asarray([[contract(r[a][b],u)for b in order]for a in order])
   rot=.5*(rot+rot.swapaxes(0,1));dip=np.einsum('si,sa,sj->aij',wave[:,:keep].conj(),body[:,order],wave[:,:keep])*2.541746473
   field=SimpleNamespace(energies_cm=e[:keep],coriolis_cm=cor,rotational_cm=rot,dipole_debye=dip,coordinate_id='published ozone bond-fixed coordinates; same full PES and dipole surface')
   transition=coupled_contracted_rovibrational_lines(field,0,1,lower_vibrations=(0,),upper_vibrations=(0,1,2,3),minimum_strength=1e-12)
   report=dict(retained_vibrational_states=keep,lines=list(transition.lines),diagnostics=transition.diagnostics)
   reports.append(report);print('LOCK_OZONE_LINES',keep,json.dumps(report),flush=True)
   np.savez(out/f'contracted_{keep}.npz',energies_cm=e[:keep],coriolis_cm=cor,rotational_cm=rot,dipole_debye=dip)
  full=json.loads((root/'rotational_report.json').read_text())[-1]
  report=dict(host=host,engine='LOCK',scope='common full-PES rovibrational control; independent of the reduced-potential acquisition test',
   J_lower=0,J_upper=1,basis=size,quadrature=nq,contractions=reports,full_J1_reference=full,
   seconds=time.perf_counter()-start,thermal_population_applied=False,
   intensity_definition='reduced electric-dipole line strengths D^2; no arbitrary experimental scaling',new_electronic_points=0)
  (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
 print('LOCK_OZONE_SPECTRUM_DONE',flush=True)


def ozone_missing_couplings():
 """Factorial field diagnostic at fixed potential diagonals, kinetic and dipole."""
 from pathlib import Path
 from itertools import permutations,combinations_with_replacement
 import json,time
 import numpy as np
 from scipy.linalg import eigh
 from matrix_zaff.incremental import IncrementalPotential
 from matrix_pdvci import ProductOperator
 from matrix_pdvci.reduced_internal import perturbative_stretch_mode
 from benchmark_reduced_ozone import polynomial_terms,CM,AMU
 from converge_reduced_ozone import configure,construct
 from reference_ozone_full_ci import assign_extended_bands
 from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
 from full_metric_benchmark_common import require_compute_host
 host=require_compute_host();base=Path('docs/science/ozone_reduced_20261122/oracle');root=base/'shared_gradient_start';ref=np.load(base/'reference_derivatives.npz');eq=ref['equilibrium'];field=np.load(root/'starting_field.npz')
 configure(base,base.parent/'source');model=IncrementalPotential.from_dict(json.loads((base/'final_field_h0.00125.json').read_text()))
 benchmark=json.loads((base/'full_ci_extended_report.json').read_text())[-1]['bands']
 c3=np.zeros((3,)*3)
 for p in permutations((0,1,2)):c3[p]=ref['f3'][p]
 q4=np.array(ref['f4'],copy=True)
 for ids in np.ndindex(q4.shape):
  if len(set(ids))!=2:q4[ids]=0.
 cases=[];singles=[];groups=[];t0=time.perf_counter()
 for retained,grid,quanta in ((14,88,12),(16,96,14)):
  old,_,_=construct(model,retained,grid)
  modes=tuple(perturbative_stretch_mode(field['f2_native'][i,i],field['f3_native'][i,i,i],model.derivative(eq,[4 if j==i else 0 for j in range(3)]),ref['g0'][i,i]/AMU,label='R'+str(i),retained=retained)for i in range(2))+(old[2],)
  saved=np.load(root/f'complete_q{quanta}.npz');states=tuple(map(tuple,saved['states']));H=saved['hamiltonian'];mu=saved['properties'];chars=saved['character']
  def matrix(f3=None,f4=None):
   tensors=(0.,np.zeros(3),np.zeros((3,3)),np.zeros((3,)*3)if f3 is None else f3*CM,np.zeros((3,)*4)if f4 is None else f4*CM)
   return ProductOperator(modes,tuple(polynomial_terms(tensors,modes=modes))).compiled_matrix(states,workers=2)
  a=matrix(c3);b=matrix(f4=q4)
  def solve(h):
   e,v=eigh(h,subset_by_index=(0,6));w=e-e[0];mom=np.einsum('i,cij,jr->cr',v[:,0],mu,v)
   intensities=IR_TRANSITION_FACTOR*w*np.sum(abs(mom)**2,axis=0)
   strengths=abs(np.einsum('i,cij,jr->cr',v[:,0],chars,v))**2
   bands=assign_extended_bands(w,intensities,strengths)
   return dict(bands=bands,fundamental_MAE_cm=float(np.mean([abs(x['origin_cm']-y['origin_cm'])for x,y in zip(bands[:3],benchmark[:3])])),
     all_six_MAE_cm=float(np.mean([abs(x['origin_cm']-y['origin_cm'])for x,y in zip(bands,benchmark)])))
  for name,delta in [('starting',np.zeros_like(H)),('plus_three_index_cubic',a),('plus_two_index_quartics',b),('plus_both',a+b)]:
   report=dict(name=name,maximum_total_quanta=quanta,products=len(states),**solve(H+delta));cases.append(report);print('OZONE_ABLATION',json.dumps(report),flush=True)
  if quanta in (12,14):
   from matrix_architect.reduced_internal_protocol import shared_gradient_starting_field
   observations=np.load(base/'final_acquisition_h0.00125.npz')
   acquired=shared_gradient_starting_field(observations['points']-eq,observations['gradients'],reference_gradient=ref['f1'],include_axial_quartics=True)
   direct=acquired['f4_native_axial'].copy()
   for ids in np.ndindex(direct.shape):
    if len(set(ids))!=2:direct[ids]=0.
   groups.append(dict(name='all_three_plus_one_from_available_gradients',maximum_total_quanta=quanta,new_electronic_points=0,**solve(H+matrix(f4=direct))))
   for name,patterns in [('stretch_stretch_three_plus_one',((0,0,0,1),(0,1,1,1))),('stretch_stretch_two_plus_two',((0,0,1,1),)),('stretch_cubed_bend',((0,0,0,2),(1,1,1,2))),('stretch_squared_bend_squared',((0,0,2,2),(1,1,2,2))),('stretch_bend_cubed',((0,2,2,2),(1,2,2,2)))]:
    tensor=np.zeros((3,)*4)
    for ids in patterns:
     for perm in set(permutations(ids)):tensor[perm]=ref['f4'][perm]
    groups.append(dict(name=name,maximum_total_quanta=quanta,**solve(H+matrix(f4=tensor))))
   for ids in combinations_with_replacement(range(3),4):
    if len(set(ids))!=2:continue
    tensor=np.zeros((3,)*4)
    for perm in set(permutations(ids)):tensor[perm]=ref['f4'][perm]
    report=dict(maximum_total_quanta=quanta,indices=list(ids),derivative_hartree_per_native_units=float(ref['f4'][ids]),**solve(H+matrix(f4=tensor)))
    singles.append(report)
  np.savez(root/f'missing_couplings_q{quanta}.npz',cubic_increment=a,quartic_increment=b,states=np.array(states))
 from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2,_modalize_sonic_field
 from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,sonic_gvpt2_spectrum
 from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
 diagonals=np.zeros((3,)*4)
 for i in range(3):diagonals[(i,)*4]=model.derivative(eq,[4 if j==i else 0 for j in range(3)])
 vpt_controls=[];normal_quartic_effects={}
 for name,extra3,extra4 in [('starting',0.,0.),('plus_three_index_cubic',c3,0.),('plus_two_index_quartics',0.,q4),('plus_both',c3,q4)]:
  model3=np.array(field['f3_native'],copy=True);model3[2,2,2]=model.derivative(eq,[0,0,3])
  model2=np.array(field['f2_native'],copy=True);model2[2,2]=model.derivative(eq,[0,0,2])
  current=SonicVPT2Input(model2,model3+extra3,diagonals+extra4,ref['g0'],ref['g1'],ref['g2'],0.)
  w,mapping,*_=_modalize_sonic_field(current);displacement=mapping/(np.sqrt(w*CM)/HESSIAN_EIGENVALUE_TO_CM)[None,:]
  dp=SonicPropertyDerivatives(ref['d1']@displacement,np.einsum('cab,ai,bj->cij',ref['d2'],displacement,displacement),np.einsum('dabc,ai,bj,ck->dijk',ref['d3'],displacement,displacement,displacement))
  t=time.perf_counter();solution=solve_sonic_gvpt2(current,max_quanta=3,resonance_policy='gdv')
  requested=tuple(tuple(r['normal_state'])for r in benchmark)
  spectrum=sonic_gvpt2_spectrum(solution,dipole=dp,field=current,transition_states=requested)
  rows=[]
  for row,state in zip(benchmark,requested):
   i=spectrum.states.index(state);rows.append(dict(label=row['label'],origin_cm=float(spectrum.transition_energies_cm[i]),intensity_km_mol=float(spectrum.ir_intensities_km_mol[i])))
  vpt_controls.append(dict(name=name,bands=rows,nuclear_seconds=time.perf_counter()-t))
  if name=='starting':
   tensor=np.zeros((3,)*4)
   for ids in ((0,0,0,1),(0,1,1,1)):
    for perm in set(permutations(ids)):tensor[perm]=ref['f4'][perm]
   normal4=np.einsum('ijkl,ia,jb,kc,ld->abcd',tensor,displacement,displacement,displacement,displacement,optimize=True)*CM
   normal_quartic_effects=dict(native_family='F1112 and F1222; symmetry-related O-O stretches',normal_order=['bend','antisymmetric stretch','symmetric stretch'],
       transformed_diagonal_cm=[float(normal4[(i,)*4])for i in range(3)],
       transformed_semidiagonal_cm=[[float(normal4[i,i,j,j])for j in range(3)]for i in range(3)],
       first_order_VPT2_fundamental_shifts_cm=[float(sum(normal4[i,i,j,j]for j in range(3))/8)for i in range(3)])
 result=dict(host=host,scope='same diagonal profiles, kinetic metric, dipole and product domain in every case; only declared native potential derivatives added',
    reference='complete published-PES VCI, 16 functions / 38 quadrature',native_coordinates=['R1 / angstrom','R2 / angstrom','theta / radian'],
    new_electronic_points=0,missing_coefficients_source='already available full published-PES derivative reference; diagnostic, not part of starting acquisition cost',
    three_index_cubic_hartree_per_A2_rad=float(ref['f3'][0,1,2]),two_index_quartic_constants=9,
    cases=cases,individual_quartics=singles,symmetry_preserving_quartic_groups=groups,same_field_GVPT2=vpt_controls,primitive_to_normal_quartic_diagnostic=normal_quartic_effects,published_surface_reference=benchmark,seconds=time.perf_counter()-t0)
 (root/'missing_couplings.json').write_text(json.dumps(result,indent=2)+'\n');print('OZONE_ABLATION_DONE',flush=True)


def ozone_equivalent_stretch_comparison():
 """A priori equivalent non-XH reference; no preliminary force-field modes."""
 import json,time
 from pathlib import Path
 from types import SimpleNamespace
 import numpy as np
 import torch
 from scipy.linalg import eigh
 from matrix_gf.mixed_reference import equivalent_non_xh_stretch_reference
 from matrix_architect.reduced_internal_protocol import shared_gradient_starting_field
 from matrix_zaff.incremental import IncrementalPotential
 from matrix_pdvci import ProductOperator,ProductTerm,product_states
 from matrix_pdvci.reduced_internal import perturbative_stretch_mode,graded_product_terms
 from matrix_pdvci.curvilinear import CurvilinearMetricExpansion,curvilinear_metric_terms
 from benchmark_reduced_ozone import published_surfaces,polynomial_terms,make_bend,CM,AMU
 from reference_ozone_full_ci import ozone_normal_mapping,assign_extended_bands
 from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
 from full_metric_benchmark_common import require_compute_host
 host=require_compute_host();root=Path('docs/science/ozone_reduced_20261122/oracle');out=root/'equivalent_stretch_transport';out.mkdir(exist_ok=True)
 torch.set_default_dtype(torch.float64);torch.set_num_threads(2)
 ref=np.load(root/'reference_derivatives.npz');eq=ref['equilibrium'];pes,_=published_surfaces(root.parent/'source')
 xyz=np.array([[0.,0.,0.],[eq[0]*np.sin(eq[2]/2),0.,eq[0]*np.cos(eq[2]/2)],[-eq[1]*np.sin(eq[2]/2),0.,eq[1]*np.cos(eq[2]/2)]])
 definition=SimpleNamespace(point_group='C2v',reference_coordinates_angstrom=xyz,primitives=tuple(SimpleNamespace(identifier=f'R{i}',function='R',atoms=(1,i+2))for i in range(2)))
 rule=equivalent_non_xh_stretch_reference(definition,np.eye(2),('O','O','O'),atom_permutations=((1,3,2),),masses_amu=[15.99491461957]*3)
 rows=np.eye(3);rows[:2,:2]=rule['primitive_row_transformation'];mapping=np.linalg.inv(rows)
 offsets=np.array([amount*.00125*axis for axis in np.eye(3)for amount in(-2,-1,1,2)]);energies=[];gradients=[];tick=time.perf_counter()
 for q in offsets:
  x=torch.tensor(eq+mapping@q,requires_grad=True);v=pes(x);energies.append(float(v.detach()));gradients.append(torch.autograd.grad(v,x)[0].detach().numpy()@mapping)
 field=shared_gradient_starting_field(offsets,gradients,reference_gradient=ref['f1']@mapping,include_axial_quartics=True)
 acq=time.perf_counter()-tick
 np.savez(out/'acquired_field.npz',points=offsets,energies=energies,gradients=gradients,**{k:v for k,v in field.items()if isinstance(v,np.ndarray)},native_displacement=mapping)
 model=IncrementalPotential.from_dict(json.loads((root/'final_field_h0.00125.json').read_text()))
 class Bend:
  energy_reference=model.energy_reference
  def energy(self,q):return model.energy(eq+mapping@q)
 g0=rows@ref['g0']@rows.T
 g1=np.einsum('ai,bj,ijk,kc->abc',rows,rows,ref['g1'],mapping,optimize=True)
 g2=np.einsum('ai,bj,ijkl,kc,ld->abcd',rows,rows,ref['g2'],mapping,mapping,optimize=True)
 dip=(ref['d0'],ref['d1']@mapping,np.einsum('cab,ai,bj->cij',ref['d2'],mapping,mapping),np.einsum('dabc,ai,bj,ck->dijk',ref['d3'],mapping,mapping,mapping))
 _,_,normal=ozone_normal_mapping(ref);character_map=np.linalg.inv(normal)@mapping
 reports=[];complete4=np.einsum('ijkl,ia,jb,kc,ld->abcd',ref['f4'],mapping,mapping,mapping,mapping,optimize=True)
 primitive=np.load(root/'shared_gradient_start/starting_field.npz')
 same2=mapping.T@primitive['f2_native']@mapping
 same3=np.einsum('ijk,ia,jb,kc->abc',primitive['f3_native'],mapping,mapping,mapping,optimize=True)
 diagonal4=np.zeros((3,)*4)
 for i in range(3):diagonal4[(i,)*4]=model.derivative(eq,[4 if j==i else 0 for j in range(3)])
 same4=np.einsum('ijkl,ia,jb,kc,ld->abcd',diagonal4,mapping,mapping,mapping,mapping,optimize=True)
 variants=(('transported_native_starting_field',same2,same3,same4,same4),
           ('collective_diagonal_refinement',field['f2_native'],field['f3_native'],field['f4_native_axial'],same4),
           ('complete_quartic_refinement',field['f2_native'],field['f3_native'],field['f4_native_axial'],complete4))
 for keep,grid,quanta in((14,88,12),(16,96,14)):
  for name,f2_use,f3_use,f4_diag,f4_mixed in variants:
   modes=tuple(perturbative_stretch_mode(f2_use[i,i],f3_use[i,i,i],f4_diag[(i,)*4],g0[i,i]/AMU,label=('symmetric O-O','antisymmetric O-O')[i],retained=keep)for i in range(2))+(make_bend(np.zeros(3),Bend(),g0[2,2]*CM/AMU,g1[2,2,2]*CM/AMU,g2[2,2,2,2]*CM/AMU,retained=keep,count=grid,width=.45),)
   terms=[ProductTerm(1.,((i,'h1d_cm'),))for i in range(3)]+polynomial_terms((0.,np.zeros(3),f2_use*CM,f3_use*CM),mixed_only=True,modes=modes)
   for degree,tensor in enumerate((g0,g1,g2)):
    metric=[np.zeros_like(t)for t in(g0,g1,g2)];metric[degree]=tensor*CM/AMU
    for t in curvilinear_metric_terms(modes,CurvilinearMetricExpansion(*metric)):terms.extend(graded_product_terms(t.coefficient,t.factors,modes,2-degree))
   op=ProductOperator(modes,tuple(terms));states=product_states(modes,use_virtual_space=True,maximum_total_quanta=quanta,energy_cutoff_cm=20000.)
   H=op.compiled_matrix(states,workers=2);mu=np.asarray([ProductOperator(modes,tuple(polynomial_terms(dip,component=c,modes=modes))).compiled_matrix(states,workers=2)for c in range(3)])
   chars=[]
   for a,b in((0,None),(1,None),(2,None),(0,0),(0,1),(0,2)):
    tensors=(0.,character_map[a])if b is None else(0.,np.zeros(3),np.outer(character_map[a],character_map[b])+np.outer(character_map[b],character_map[a]))
    chars.append(ProductOperator(modes,tuple(polynomial_terms(tensors,modes=modes))).compiled_matrix(states,workers=2))
   chars=np.asarray(chars)
   f4=np.array(f4_mixed,copy=True)
   for ids in np.ndindex(f4.shape):
    if len(set(ids))==1:f4[ids]=0.
   delta=ProductOperator(modes,tuple(polynomial_terms((0.,np.zeros(3),np.zeros((3,3)),np.zeros((3,)*3),f4*CM),modes=modes))).compiled_matrix(states,workers=2)
   e,u=eigh(H+delta,subset_by_index=(0,6));w=e-e[0];mom=np.einsum('i,cij,jr->cr',u[:,0],mu,u);I=IR_TRANSITION_FACTOR*w*np.sum(abs(mom)**2,axis=0)
   strength=abs(np.einsum('i,cij,jr->cr',u[:,0],chars,u))**2
   reports.append(dict(name=name,products=len(states),maximum_total_quanta=quanta,bands=assign_extended_bands(w,I,strength)))
   print('EQUIVALENT_STRETCH_CASE',json.dumps(reports[-1]),flush=True)
   np.savez(out/f'{name}_q{quanta}.npz',hamiltonian=H,properties=mu,character=chars,states=np.asarray(states))
 result=dict(host=host,rule={k:v for k,v in rule.items()if not isinstance(v,np.ndarray)},native_displacement=mapping.tolist(),cases=reports,
   gradient_geometries=12,extended_bend_geometries_reused=12,preliminary_harmonic_electronic_points=0,acquisition_seconds=acq,
   all_residual_quadratic_potential_and_kinetic_couplings=True,diagonal_stretchings='analytic 1D VPT2 only',
   reference='published full-PES VCI',published_surface_reference=json.loads((root/'full_ci_extended_report.json').read_text())[-1]['bands'])
 (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');print('EQUIVALENT_STRETCH_DONE',flush=True)


if '--equivalent-stretches' in sys.argv:
 ozone_equivalent_stretch_comparison();sys.exit(0)

if '--missing-couplings' in sys.argv:
 ozone_missing_couplings();sys.exit(0)

if '--lock-spectrum' in sys.argv:
 ozone_lock_spectrum();sys.exit(0)

if '--shared-gradient-start' in sys.argv:
 shared_gradient_ozone_comparison();sys.exit(0)

if '--extended-bands' in sys.argv:
 extended_ozone_comparison();sys.exit(0)
if '--formamide' in sys.argv:
 import json,time,hashlib
 from pathlib import Path
 import numpy as np
 from full_metric_benchmark_common import require_compute_host
 from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2,_modalize_sonic_field
 from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,sonic_gvpt2_spectrum
 from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
 host=require_compute_host();cm=219474.6313705
 source=Path.home()/'pdvci-vscf-20261027/experiments/20261028_formamide_zaff'
 origin=Path.home()/'morpheus_fam/IR_FAM_20261024'
 output=Path('docs/science/formamide_reduced_20261122/oracle');output.mkdir(parents=True,exist_ok=True)
 chart=np.load(origin/'DVR_NH2/chart.npz');metric=np.load(output/'full_metric.npz');mu=np.load(Path.home()/'pdvci_xh_20261117/formamide_dipole_tensors.npz')
 scale=HESSIAN_EIGENVALUE_TO_CM**2/cm
 active=(0,2,3,1,4,5,6,7,8,9,10,11);native=np.argsort(active)
 g=[metric[f'g{k}'][np.ix_(*([native]*(k+2)))] for k in range(3)]
 report=dict(host=host,threads=int(os.environ.get('OPENBLAS_NUM_THREADS','1')),source_level='revDSD-PBEP86-D3BJ/jun-cc-pVTZ',coordinate_basis='archived curvilinear ESALC-I source; no Cartesian-mode replacement',LAM_indices_zero_based=[0,2,3],new_electronic_jobs=0,cases=[])
 for name in ['full_quartic','full_quartic_h005']:
  path=source/name/'full_quartic_field.npz';f=np.load(path)
  field=SonicVPT2Input(*[f[k+'_cm']/cm for k in ('harmonic','cubic','quartic')],*[v/scale for v in g],float(metric['scalar0']))
  frequency,mapping,*_=_modalize_sonic_field(field)
  transform=mapping/(np.sqrt(frequency*cm)/HESSIAN_EIGENVALUE_TO_CM)[None,:]
  dip=SonicPropertyDerivatives(mu['first']@transform,np.einsum('cab,ai,bj->cij',mu['second'],transform,transform,optimize=True),np.einsum('dabc,ai,bj,ck->dijk',mu['third'],transform,transform,transform,optimize=True))
  start=time.perf_counter();gv=solve_sonic_gvpt2(field,max_quanta=3,resonance_policy='gdv');energy_seconds=time.perf_counter()-start
  targets=tuple(tuple(int(j==i) for j in range(12)) for i in range(12))
  start=time.perf_counter();spec=sonic_gvpt2_spectrum(gv,dipole=dip,field=field,transition_states=targets);response_seconds=time.perf_counter()-start
  row=dict(field=name,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),harmonic_cm=frequency.tolist(),fundamentals_cm=gv.fundamentals_cm.tolist(),states=[list(t) for t in spec.states],requested_states=[list(t) for t in targets],intensities_km_mol=spec.ir_intensities_km_mol.tolist(),transition_energies_cm=spec.transition_energies_cm.tolist(),dipole_moments_au=spec.dipole_moments_au.tolist(),energy_seconds=energy_seconds,response_seconds=response_seconds,total_nuclear_seconds=energy_seconds+response_seconds)
  report['cases'].append(row)
  if name=='full_quartic':np.savez(output/'common_curvilinear_field.npz',**{f'f{k}':f[key+'_cm']/cm for k,key in zip((2,3,4),('harmonic','cubic','quartic'))},**{f'g{k}':v/scale for k,v in enumerate(g)},mu1=mu['first'],mu2=mu['second'],mu3=mu['third'],reference_A=chart['reference_A'],masses_amu=chart['masses_amu'],sonic_displacement_per_q=chart['sonic_displacement_per_q'])
  (output/'gvpt2_complete_metric.json').write_text(json.dumps(report,indent=2)+'\n');print('FORMAMIDE_FULL_GVPT2',name,row['fundamentals_cm'],row['total_nuclear_seconds'],flush=True)
 sys.exit(0)
# Use the existing production algebraic owner, never the residual-state solver.
if '--residual-control' not in sys.argv:
 sys.path.insert(0,os.environ.get('PDVCI_EXISTING_SOURCE',os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'packages','matrix-pdvci','src')))
 import json,time,hashlib
 from pathlib import Path
 import numpy as np
 from matrix_pdvci import ContractedModeBasis,load_mode_archive
 from matrix_pdvci.algebraic import PDVCI
 from matrix_pdvci.product_algebraic import product_reference_with_accurate_modes
 from full_metric_benchmark_common import require_compute_host
 host=require_compute_host();root=Path('docs/science/ozone_reduced_20261122/oracle')
 source=np.load(root/'final_complete_q12.npz');products=source['states'];H=source['hamiltonian'];mu=source['properties'];n=len(products)
 local=[load_mode_archive(root/f'final_modal_{i}.npz') for i in range(3)]
 levels=sum(m.energies_cm[products[:,i]] for i,m in enumerate(local))
 targets=((0,0,0),(1,0,0),(0,1,0),(0,0,1));lookup={tuple(state):i for i,state in enumerate(products)}
 seeds=tuple((lookup[s],) for s in targets);domain=tuple((i,) for i in range(n))
 factor=16.194107547
 from converge_reduced_ozone import configure,acquire,construct
 configure(root,root.parent/'source')
 if '--replay-only' in sys.argv:
  from matrix_pdvci.vp2td_input import load_reference
  loaded,metadata=load_reference(root/'algebraic_complete_reference.npz',use_native=False)
  saved=np.load(root/'algebraic_reuse_solution.npz')
  solver=PDVCI(loaded,tuple(map(tuple,saved['selected_products'])),max_states=384)
  result=solver.solve(roots=4,targeted=True,guard_roots=4,matrix_free=False)
  moments=np.stack([result.transition_moments(f'mu{k}') for k in range(3)])
  replay=dict(maximum_energy_difference_cm=float(np.max(abs(result.energies_cm-saved['energies_cm']))),maximum_squared_moment_difference_au2=float(np.max(abs(abs(moments)**2-abs(saved['transition_matrices'])**2))),bulk_external_state_sums=result.diagnostics['bulk_external_state_sums'])
  if replay['maximum_energy_difference_cm']>1e-8 or replay['maximum_squared_moment_difference_au2']>1e-10:raise ValueError('Saved-reference replay failed')
  report=json.loads((root/'algebraic_reuse.json').read_text());report['saved_reference_replay']=replay
  (root/'algebraic_reuse.json').write_text(json.dumps(report,indent=2)+'\n')
  print('REPLAY',replay);sys.exit(0)
 # A finite acquired domain is passed to the existing finite-modal reference;
 # all protected diagonal stretching terms are already in its supplied H0.
 # No quartic diagonal is introduced or promoted by this adapter.
 def run():
  start=time.perf_counter()
  field,_,point_count=acquire(.00125);field_seconds=time.perf_counter()-start
  tick=time.perf_counter();physical_modes,physical,properties_local=construct(field,14,88)
  native_h=physical.compiled_matrix(tuple(map(tuple,products)),workers=2)
  native_mu=np.stack([p.compiled_matrix(tuple(map(tuple,products)),workers=2) for p in properties_local])
  if np.max(abs(native_h-H))>1e-8 or np.max(abs(native_mu-mu))>1e-10:raise ValueError('Rebuilt field differs from frozen operator')
  local_seconds=time.perf_counter()-tick
  reference_started=time.perf_counter()
  mode=ContractedModeBasis('frozen-product-domain','finite-modal-reference',levels,4,n,n,
   {'identity':np.eye(n),'coupling':H-np.diag(levels),**{f'mu{k}':v for k,v in enumerate(mu)}},
   {'physical_products':products.tolist(),'diagonal_stretches':'one-dimensional VPT2; immutable'})
  properties={f'mu{k}':(((1.,((0,f'mu{k}'),),()),),(),()) for k in range(3)}
  reference=product_reference_with_accurate_modes((),(mode,),((1.,((0,'coupling'),),()),),(),properties=properties,resonance_window_cm=1e-8)
  preparation=time.perf_counter()-reference_started
  from matrix_pdvci import ProductOperator
  from matrix_pdvci.reduced_internal import solve_reduced_pdvci
  solved=solve_reduced_pdvci(ProductOperator(tuple(local),()),tuple(map(tuple,products)),targets,
      reference=reference,reference_states=domain,maximum_selected=384,
      energy_tolerance_cm=.05,property_relative_tolerance=.001,selection_batch=32)
  if not solved['converged']:raise ValueError('Selected energies and intensities have not converged')
  result=solved['algebraic_result'];solver=solved['solver'];moments=np.stack(solved['transition_matrices'])
  energies=result.energies_cm-result.energies_cm[0]
  intensities=factor*energies*np.sum(abs(moments[:,0,:])**2,axis=0)
  elapsed=time.perf_counter()-start
  return dict(reference=reference,solver=solver,result=result,moments=moments,report=dict(field_seconds=field_seconds,local_and_operator_seconds=local_seconds,preparation_seconds=preparation,total_seconds=elapsed,selected=len(solver.states),iterations=len(solved['selection_history']),history=solved['selection_history'],origins_cm=energies.tolist(),intensities_km_mol=intensities.tolist(),diagnostics=dict(result.diagnostics)))

 outcome=run();rep=outcome['report'];full=source['energies_cm']-source['energies_cm'][0]
 rep['same_operator_error_cm']=float(np.max(abs(np.array(rep['origins_cm'])-full)))
 rep['host']=host;rep['owner_source']=str(Path(__import__('matrix_pdvci.algebraic',fromlist=['PDVCI']).__file__).parent.parent);rep['reference_input_sha256']=hashlib.sha256((root/'final_complete_q12.npz').read_bytes()).hexdigest()
 from matrix_pdvci.vp2td_input import save_reference,load_reference
 save_reference(root/'algebraic_complete_reference.npz',outcome['reference'],provenance=dict(source_operator_sha256=rep['reference_input_sha256'],scope='same finite 455-product protected-diagonal reference'))
 loaded,_=load_reference(root/'algebraic_complete_reference.npz',use_native=False)
 replay_solver=PDVCI(loaded,outcome['solver'].states,max_states=384)
 replay=replay_solver.solve(roots=4,targeted=True,guard_roots=4,matrix_free=False)
 replay_moments=np.stack([replay.transition_moments(f'mu{k}') for k in range(3)])
 rep['saved_reference_replay']=dict(maximum_energy_difference_cm=float(np.max(abs(replay.energies_cm-outcome['result'].energies_cm))),maximum_squared_moment_difference_au2=float(np.max(abs(abs(replay_moments)**2-abs(outcome['moments'])**2))),bulk_external_state_sums=replay.diagnostics['bulk_external_state_sums'])
 if rep['saved_reference_replay']['maximum_energy_difference_cm']>1e-8 or rep['saved_reference_replay']['maximum_squared_moment_difference_au2']>1e-10:raise ValueError('Saved complete algebraic reference replay failed')
 np.savez(root/'algebraic_reuse_solution.npz',selected_products=np.array(outcome['solver'].states),energies_cm=outcome['result'].energies_cm,vectors=outcome['result'].vectors,transition_matrices=outcome['moments'])
 (root/'algebraic_reuse.json').write_text(json.dumps(rep,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x) if isinstance(x,np.number) else x)+'\n')
 # Timings include preparation of the complete algebraic reference in every run.
 measurements=[run()['report'] for _ in range(5)]
 rep['five_repetitions']=measurements
 rep['median_total_seconds']=float(np.median([x['total_seconds'] for x in measurements]))
 rep['median_preparation_seconds']=float(np.median([x['preparation_seconds'] for x in measurements]))
 rep['loaded_owner_modules']={name:module.__file__ for name,module in sys.modules.items() if name.startswith('matrix_pdvci') and hasattr(module,'__file__')}
 (root/'algebraic_reuse.json').write_text(json.dumps(rep,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else float(x) if isinstance(x,np.number) else x)+'\n')
 print('ALGEBRAIC_FINAL',rep['same_operator_error_cm'],rep['median_total_seconds'],rep['median_preparation_seconds'],flush=True)
 sys.exit(0)
import json,time
from pathlib import Path
import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_gvpt2,_modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives,sonic_gvpt2_spectrum
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from benchmark_reduced_ozone import CM
host=require_compute_host();root=Path('docs/science/ozone_reduced_20261122/oracle')
read=lambda name:json.loads((root/name).read_text())
base=read('report.json');conv=read('final_convergence.json');full=read('full_ci_report.json')[-1];cost=read('cost_control.json');data=np.load(root/'reference_derivatives.npz')
field=SonicVPT2Input(data['f2'],data['f3'],data['f4'],data['g0'],data['g1'],data['g2'],0.)
freqs,mapping,*_=_modalize_sonic_field(field);disp=mapping/(np.sqrt(freqs*CM)/HESSIAN_EIGENVALUE_TO_CM)[None,:]
dp=SonicPropertyDerivatives(np.einsum('ca,ai->ci',data['d1'],disp),np.einsum('cab,ai,bj->cij',data['d2'],disp,disp),np.einsum('dabc,ai,bj,ck->dijk',data['d3'],disp,disp,disp))
gvtimes=[]
for repeat in range(5):
 tick=time.perf_counter();gv=solve_sonic_gvpt2(field,max_quanta=3,resonance_policy='gdv');spectrum=sonic_gvpt2_spectrum(gv,dipole=dp,field=field);gvtimes.append(time.perf_counter()-tick)
ref=np.array(full['origins_cm'][1:4]);iref=np.array(full['band_strengths_km_mol'][1:4]);selected=next(x for x in conv['selected'] if x['maximum_total_quanta']==12)
rows=[]
for name,frequency,intensity in [('Complete VCI',ref,iref),('Full GVPT2',gv.fundamentals_cm,spectrum.ir_intensities_km_mol[1:4]),('Reduced PDVCI',selected['origins_cm'][1:4],selected['intensities_km_mol'][1:4]),('Cross same-PES replay',np.asarray(cost['cross'][-1]['fundamentals_cm']).reshape(-1)[::-1],None)]:
 f=np.asarray(frequency);i=None if intensity is None else np.asarray(intensity)
 rows.append(dict(method=name,origins_cm=f.tolist(),errors_cm=(f-ref).tolist(),mae_cm=float(np.mean(abs(f-ref))),intensities_km_mol=None if i is None else i.tolist(),intensity_relative_errors_percent=None if i is None else (100*(i/iref-1)).tolist()))
rt=conv['production_five_repetitions'];med=lambda key:float(np.median([x[key] for x in rt]))
reduced=dict(field_median_seconds=med('field_seconds'),local_and_operator_median_seconds=med('local_and_operator_seconds'),solver_median_seconds=med('solver_seconds'),total_median_seconds=med('total_seconds'),samples=rt,geometries=26,local_geometries=14,extended_angle_geometries=12,selected=selected['selected'],candidates=selected['products'])
gvf=base['reduced'][-1]['gvpt2_field_five_repetitions_seconds'];gvt=dict(field_samples_seconds=gvf,solution_and_intensity_samples_seconds=gvtimes,field_median_seconds=float(np.median(gvf)),solution_and_intensity_median_seconds=float(np.median(gvtimes)),total_median_seconds=float(np.median(np.asarray(gvf)+gvtimes)))
q12=conv['basis'][-2];q14=conv['basis'][-1]
summary=dict(host=host,threads=2,isotopic_mass_amu=15.99491461957,source_sha256=base['source_sha256'],source_fortran_maximum_errors=base['source_fortran_maximum_errors'],mode_order=['bend','antisymmetric stretch','symmetric stretch'],rows=rows,costs=dict(reduced=reduced,gvpt2=gvt,complete_vci=cost['full_ci'],complete_vci_median_seconds=cost['full_ci_median_seconds'],cross=cost['cross'],cross_median_seconds=cost['cross_median_seconds'],cross_unique_energy_geometries=142,cross_energy_invocations=450),convergence=dict(full_vci_maximum_12_to_14_change_cm=float(np.max(abs(np.array(read('full_ci_report.json')[-2]['origins_cm'][1:4])-ref))),reduced_virtual_maximum_change_cm=float(np.max(abs(np.array(q12['origins_cm'])-q14['origins_cm']))),selected_maximum_error_cm=selected['maximum_error_cm'],selected_12_to_14_maximum_change_cm=float(np.max(abs(np.array(conv['selected'][-2]['origins_cm'])-conv['selected'][-1]['origins_cm']))),field_step_maximum_change_cm=float(np.max(abs(np.array(conv['steps'][-2]['origins_cm'])-conv['steps'][-1]['origins_cm']))),diagonal_and_domain_controls=conv['diagonal_and_domain_control'],saved_operator_replay=conv['saved_operator_replay']),scope='Wall times are measured implementation costs for analytic PES/DMS on Oracle, warm imports, two threads, five repeats; equilibrium, common metric/DMS derivative acquisition and imports excluded. No electronic speedup inferred. Complete VCI uses N=10/Q=26 for costs (<0.014 cm-1 from N=14/Q=34 reference); reduced uses Qtotal=12 and 14 local states, error <0.05 cm-1 against its own numerical controls.')
(root/'residual_control_comparison.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(dict(rows=rows,reduced_cost=reduced['total_median_seconds'],gvpt2_cost=gvt['total_median_seconds'],full_vci_cost=cost['full_ci_median_seconds'],cross_cost=cost['cross_median_seconds']),indent=2))
