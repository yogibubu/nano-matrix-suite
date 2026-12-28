"""Assemble the twelve-SAM/six-LAM/rigid-rotation complex density."""
import os
from pathlib import Path
import sys,json,pickle,subprocess
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
root=Path(os.environ['MATRIX_ME_RUN_ROOT']);job=root/'molecular';oldjob=job/'complete_rates_input'
for pool in (job/'coordinate_owner/packages',root/'packages'):
 for src in sorted(pool.glob('*/src')):sys.path.insert(0,str(src))
sys.path.insert(0,str(oldjob/'runtime'))
import matrix_rovib
matrix_rovib.__path__.insert(0,str(root/'packages/matrix-rovib/src/matrix_rovib'))
import numpy as np
from scipy.special import logsumexp
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field
from matrix_trinity.periodic_sam_force import PeriodicSAMForce,periodic_force_features
from matrix_trinity.mixed_statistical import occupation_shells
from matrix_dvr.rational_periodic_eg import RationalPeriodicEG
from matrix_dvr.msr import periodic_rotor_levels_variable_inertia
from matrix_rovib.statistical_convolution import convolve_discrete_measure
from matrix_rovib.native_rotor import NativeRotorParameters,rotational_energy_levels,rotational_hamiltonian
from oh_ch3oh_periodic_geometry import rotate,velocity,transported_sam
from acquire_oh_ch3oh_reduced_periodic import zero_j_moment
from oh_ch3oh_rate_statistics import rotor
folder=job/'output/master_equation/complex_12SAM';out=job/'output/master_equation/complete_complex_density';out.mkdir(exist_ok=True)
f=dict(np.load(folder/'field.npz'));x=f['xyz'];mass=f['masses'];weights=np.repeat(mass,3)
field=SonicVPT2Input(*(f[k] for k in ('hessian','cubic','quartic','G','G1','G2','scalar')),'semidiagonal_model');freq,modes,*_=_modalize_sonic_field(field)
sam=f['cartesian_displacements_angstrom']@modes;sam/=np.linalg.norm(np.sqrt(weights[:,None])*sam,axis=0)[None,:]
T=np.array([200.,250.,298.,350.,400.,500.,600.]);beta=1.4387768775039338/T;grid=np.linspace(0,2*np.pi,2049)
sectors=[];reports=[]
for label in ('C_O','OH_orientation'):
 source=oldjob/'output/reduced_periodic/RC'/label;target=out/(label+'_12SAM_DVR.npz')
 if target.exists():
  z=np.load(target);levels=z['levels_cm'];reports.append(json.loads((out/(label+'_12SAM_DVR.json')).read_text()))
 else:
  r=np.load(source/'reference_section.npz');oldframe=r['sam'];P=oldframe.T@(weights[:,None]*sam)
  coverage=float(np.linalg.norm(oldframe@P-sam));assert coverage<1e-6,coverage
  K=P.T@(r['stiffness_cm'][:,None]*P);eigen,U=np.linalg.eigh(K);P=P@U;frame=oldframe@P
  raw=np.load(source/'shape_shared_SAM_force.npz');force=PeriodicSAMForce(raw['reference_force']@P,raw['mixed_hessian']@P,raw['response_coefficients']@P)
  model=RationalPeriodicEG.from_dict(json.loads((source/'rational_periodic_fit/periodic_surface.json').read_text()));V=model.evaluate(grid);Vg=model.evaluate(grid,derivative=1);Vh=model.evaluate(grid,derivative=2)
  A,p=periodic_force_features(grid,V,Vg,origin=model.origin,origin_gradient=model.gradient,origin_curvature=model.curvature,denominator_b=model.denominator_b);F=force.evaluate(A,p)
  d=1+model.denominator_b*(1-np.cos(grid));dp=model.denominator_b*np.sin(grid)
  ap=Vg-model.gradient*np.cos(grid);sp=-(Vg*(1-np.cos(grid))+(V-model.origin)*np.sin(grid))/d+(V-model.origin)*(1-np.cos(grid))*dp/d**2
  pp=(Vh+model.gradient*np.sin(grid))/model.curvature;Fp=pp[:,None]*force.reference_mixed_hessian+np.column_stack((ap,sp))@force.amplitude_shape_response
  spec=json.loads((source/'qualification.json').read_text())['rotor'];transport,tp=transported_sam(x,spec,frame,grid);positions=np.array([rotate(x,spec,a) for a in grid]);velocities=np.array([velocity(y,spec) for y in positions]);q=-F/eigen;qp=-Fp/eigen;potential=V-.5*np.sum(F*F/eigen,axis=1)
  xyz=positions+np.einsum('gik,gk->gi',transport,q).reshape(positions.shape);vv=velocities+np.einsum('gik,gk->gi',transport,qp)+np.einsum('gik,gk->gi',tp,q)
  moments=np.array([zero_j_moment(y,v.reshape(x.shape),mass) for y,v in zip(xyz,vv)]);spectra=[];lq=[]
  for size in (161,241):
   spectra.append(periodic_rotor_levels_variable_inertia(grid,potential,moments,basis_size=size)['levels_cm']);lq.append(logsumexp(-beta[:,None]*spectra[-1],axis=1))
  change=float(max(abs(spectra[0][:20]-spectra[1][:20])));thermal=float(max(abs(np.expm1(lq[0]-lq[1]))));assert change<.1 and thermal<.01,(change,thermal)
  levels=np.array(spectra[-1]);np.savez_compressed(target,levels_cm=levels,potential_cm=potential,inertia_amu_A2=moments,conditional_frame=frame)
  report=dict(label=label,qualified=True,retained_SAM_count=12,source_frame_residual=coverage,basis_sizes=[161,241],first_twenty_level_change_cm=change,partition_relative_change=thermal,maximum_SAM_response_A=float(np.max(abs(xyz-positions))),minimum_inertia_amu_A2=float(min(moments)),source_evaluations=0)
  (out/(label+'_12SAM_DVR.json')).write_text(json.dumps(report,indent=2)+'\n');reports.append(report)
 sectors.append((label,levels,np.full(len(levels),1/3 if label=='C_O' else 1.)))
 print('LAM',label,'ground',levels[0],reports[-1],flush=True)
for name in ('fragment_separation','fragment_COM_azimuth','fragment_COM_polar','second_OH_tilt'):
 z=np.load(job/'output/master_equation/soft_motions'/(name+'_DVR.npz'));levels=z['levels_cm'];sectors.append((name,levels,np.ones(len(levels))))
# Validate the energy-only optimization against the unchanged full rotor owner.
rotor_error=0.
for J in range(9):
 pars=NativeRotorParameters(17000.,6000.,4200.);rotor_error=max(rotor_error,float(max(abs(rotational_energy_levels(pars,J)-np.linalg.eigvalsh(rotational_hamiltonian(pars,J))))))
assert rotor_error<1e-7,rotor_error
rotation=rotor(oldjob,'RC',x,mass,sigma=1.);re=rotation['energies_cm'];rw=rotation['weights']
model=pickle.loads((folder/'HDC_model.pickle').read_bytes());matched=pickle.loads((folder/'matched_partition.pickle').read_bytes());states=np.array(list(occupation_shells(12,matched['maximum_explicit_quanta'])),int);ee=model.energies(states)-model.zero_point_cm;wl=np.load(folder/'frozen_WL_measure.npz')['weights'];stat=json.loads((folder/'statistics.json').read_text());origin=float(model.zero_point_cm+sum(v[1][0] for v in sectors));electronic=(json.loads((job/'input/RC.json').read_text())['energy_hartree']-json.loads((job/'input/reactant_asymptote.json').read_text())['reference_energy_hartree'])*219474.6313705
logq=np.log(stat['complete_partition_WL'])-beta*model.zero_point_cm
for name,levels,sw in sectors:logq+=logsumexp(np.log(sw)[None,:]-beta[:,None]*levels,axis=1)
logq+=rotation['log_partition'];maxE=30000.
from concurrent.futures import ThreadPoolExecutor
for step in (10.,5.):
 target=out/('density_de'+format(step,'g')+'.npz')
 if target.exists():continue
 count=int(maxE/step)+1;finite=convolve_discrete_measure(np.array([1.]),step,ee,wl.mean(axis=0),algorithm='positive_direct');density=np.zeros(count);density[:min(count,len(finite))]=finite[:count]
 def cone(item):
  anchor,gaps=item;energy=float(model.energies(anchor[None,:])[0]-model.zero_point_cm);kernel=np.array([1.])
  for gap in gaps[np.isfinite(gaps)]:
   levels=gap*np.arange(int((maxE-energy)/gap)+1);kernel=convolve_discrete_measure(kernel,step,levels,np.ones(len(levels)),algorithm='positive_direct')[:count]
  kernel[0]-=1.;shifted=convolve_discrete_measure(kernel,step,np.array([energy]),np.ones(1),algorithm='positive_direct');return shifted[:count]
 with ThreadPoolExecutor(max_workers=4) as pool:
  for i,values in enumerate(pool.map(cone,zip(matched['tail_anchor_states'],matched['tail_frequencies_cm']))):
   density[:len(values)]+=values
   if i%500==0:print('density',step,'tail cone',i,flush=True)
 for name,levels,sw in sectors:
  relative=levels-levels[0];active=relative<=maxE;density=convolve_discrete_measure(density,step,relative[active],sw[active],algorithm='positive_direct')[:count]
  print('density',step,'convolved',name,flush=True)
 active=re<=maxE;density=convolve_discrete_measure(density,step,re[active],rw[active],algorithm='positive_direct')[:count]
 energy=np.arange(count)*step;keep=density>0;reconstruction=logsumexp(np.log(density[keep])[None,:]-beta[:,None]*energy[keep],axis=1)-beta*origin;error=np.expm1(reconstruction-logq)
 np.savez_compressed(target,excitation_energy_cm=energy,state_counts=density,origin_cm=origin+electronic,internal_origin_cm=origin,electronic_shift_cm=electronic,temperatures_K=T,complete_log_partition_internal=logq,complete_log_partition_common=logq-beta*electronic,canonical_grid_relative_difference=error)
 print('COMPLETE DENSITY',step,'origin',origin+electronic,'thermal grid error',error,flush=True)
report=dict(temperatures_K=T.tolist(),SAM_count=12,LAM_count=6,profile_names=[s[0] for s in sectors],included_sectors=['SAM','LAM','rotation'],internal_ground_cm=origin,electronic_shift_cm=electronic,common_ground_cm=origin+electronic,complete_internal_log_partition=logq.tolist(),LAM_reports=reports,rotational_J_maximum=int(rotation['maximum_J']),rotational_energy_owner_control_MHz=rotor_error,rotation_infinite_J_relative_bound=rotation['relative_infinite_J_tail_bound'].tolist(),new_source_evaluations=0)
(out/'statistics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
