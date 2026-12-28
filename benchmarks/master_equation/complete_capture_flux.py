"""Common-reference fragment DOS and centrifugal capture on acquired radial fit."""
import os
from pathlib import Path
import sys,subprocess,pickle,json
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
root=Path(os.environ['MATRIX_ME_RUN_ROOT']);base=root/'molecular';job=base/'complete_rates_input'
for pool in (base/'coordinate_owner/packages',root/'packages'):
 for src in pool.glob('*/src'):sys.path.insert(0,str(src))
import matrix_zaff
matrix_zaff.__path__.insert(0,str(root/'packages/matrix-zaff/src/matrix_zaff'))
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from scipy.constants import h,k,atomic_mass,c
from scipy.integrate import simpson
from matrix_trinity.mixed_statistical import occupation_shells
from matrix_trinity.statistical_partition import matched_occupation_partition
from matrix_trinity.spectral_tail import spectral_matched_tail_factors
from matrix_rovib.statistical_convolution import convolve_discrete_measure
from matrix_zaff.radial import ContactCapturePotential
out=base/'output/master_equation/complete_capture';out.mkdir(exist_ok=True)
T=np.array([200.,250.,298.,350.,400.,500.,600.]);beta=1.4387768775039338/T;maxE=35000.
model=pickle.loads((job/'electronic_reference/revDSD_jun_cc_pVTZ/methanol/native_anharmonic_field/HDC_model.pickle').read_bytes());states=np.array(list(occupation_shells(11,6)));energy=model.energies(states)-model.zero_point_cm
z=np.load(job/'output/revdsd_rate_sectors/methanol/WL_DOS.npz');edges=z['energy_bin_edges_cm'];counts=z['density_of_states'];bins=np.minimum(np.searchsorted(edges,energy,side='right')-1,len(counts)-1);hist=np.bincount(bins,minlength=len(counts));weight=counts[bins]/hist[bins]
matched=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=6,max_partition_states=20000);L=np.load(job/'output/CH_revdsd_HDC_spectral_tail_20261031/methanol_R3.npz')['levels_cm'];tail=spectral_matched_tail_factors(model,matched,L,inverse_temperatures=beta)
sectors=[]
z=np.load(job/'output/revdsd_DVR/methanol/C_O/spectrum.npz');e=z['levels_cm'];sectors.append(('methanol_torsion',e-e[0],np.ones(len(e))/3))
z=np.load(job/'output/rate_assembly/revDSD_methanol/quantum_rotor.npz');sectors.append(('methanol_rotation',z['energies_cm'],z['weights']))
rows=np.array(json.loads((job/'sources/Stanton2019_OH_rovibronic_levels.json').read_text())['rows']);sectors.append(('OH_coupled_rovibronic',rows[:,0],rows[:,1]/2))
z=np.load(base/'output/master_equation/CH_complete_microcanonical/complete_flux.npz');logD=z['reactant_log_measure'];m1=32.02621475;m2=17.00273965;mu=m1*m2/(m1+m2);logv=1.5*np.log(h*h/(2*np.pi*mu*atomic_mass*k*T))+np.log(1e6);expected_logq=logD+logv
profile=json.loads((base/'output/master_equation/soft_motions/fit_qualification.json').read_text())['profiles'][0];radial=ContactCapturePotential.from_dict(profile['model']);Rmin=profile['minimum_radii_A'][0];Rmax=Rmin*10000;rr=np.geomspace(Rmin,Rmax,1200);V=np.array([radial.derivatives(float(r)).energy-radial.asymptote for r in rr]);coef=h/(8*np.pi*np.pi*c*100*mu*atomic_mass*1e-20);Lmax=int(np.ceil(np.sqrt((maxE-V[0])*Rmin**2/coef)))+2
threshold=[]
for J in range(Lmax+1):
 u=V+coef*J*(J+1)/rr**2;best=max(0.,float(u[0]),float(u[-1]));idx=np.where((u[1:-1]>=u[:-2])&(u[1:-1]>=u[2:]))[0]+1
 for i in idx:
  fit=minimize_scalar(lambda r:-(radial.derivatives(float(r)).energy-radial.asymptote+coef*J*(J+1)/r**2),bounds=(rr[i-1],rr[i+1]),method='bounded');best=max(best,-float(fit.fun))
 threshold.append(best)
threshold=np.array(threshold);g=2*np.arange(len(threshold))+1;direct=c*100*np.exp(logv)*np.sum(g*np.exp(-beta[:,None]*threshold),axis=1)/beta
print('CAPTURE thresholds',len(threshold),'mu',mu,'direct rates',direct,flush=True)
from concurrent.futures import ThreadPoolExecutor
reports=[]
for de in (5.,2.5):
 target=out/('capture_de'+format(de,'g')+'.npz')
 if target.exists():continue
 N=int(maxE/de)+1;density=np.zeros(N);finite=convolve_discrete_measure(np.ones(1),de,energy,weight,algorithm='positive_direct');density[:min(N,len(finite))]=finite[:N]
 def cone(row):
  anchor,groups=row;kernel=np.ones(1)
  for group in groups:
   e=group['levels_cm'];e=e[e<=maxE];kernel=convolve_discrete_measure(kernel,de,e,np.ones(len(e)),algorithm='positive_direct')[:N]
  kernel[0]-=1;shift=float(model.energies(anchor[None,:])[0]-model.zero_point_cm);return convolve_discrete_measure(kernel,de,np.array([shift]),np.ones(1),algorithm='positive_direct')[:N]
 with ThreadPoolExecutor(max_workers=4) as pool:
  for i,d in enumerate(pool.map(cone,zip(matched['tail_anchor_states'],tail['ladders']))):
   density[:len(d)]+=d
   if i%2000==0:print('capture fragment',de,'tail',i,flush=True)
 for name,e,w in sectors:
  active=e<=maxE;density=convolve_discrete_measure(density,de,e[active],w[active],algorithm='positive_direct')[:N]
 axis=np.arange(N)*de;positive=density>0;lq=logsumexp(np.log(density[positive])[None,:]-beta[:,None]*axis[positive],axis=1);qerror=np.expm1(lq-expected_logq)
 # Positive interpolation of threshold locations; trapezoidal half-open counting.
 active=threshold<=maxE;deposit=convolve_discrete_measure(np.ones(1),de,threshold[active],g[active],algorithm='positive_direct')[:N];orb=np.cumsum(deposit)-.5*deposit;orb=np.pad(orb,(0,N-len(orb)),constant_values=orb[-1]);nonzero=density>0;flux=convolve_discrete_measure(orb,de,axis[nonzero],density[nonzero],algorithm='positive_direct')[:N];rates=c*100*np.exp(-logD)*simpson(flux[None,:]*np.exp(-beta[:,None]*axis),x=axis,axis=1);err=rates/direct-1
 np.savez_compressed(target,energy_cm=axis,crp=flux,fragment_counts=density,orbital_crp=orb,thresholds_cm=threshold,temperatures_K=T,reactant_log_measure=logD,rates_cm3_molecule_s=rates,direct_capture_rates=direct,fragment_partition_relative_difference=qerror,canonical_relative_difference=err)
 print('CAPTURE COMPLETE',de,'rates',rates,'fragment error',qerror,'capture error',err,flush=True)
 reports.append(dict(step_cm=de,fragment_partition_relative_difference=qerror.tolist(),canonical_relative_difference=err.tolist(),rates_cm3_molecule_s=rates.tolist()))
report=dict(temperatures_K=T.tolist(),radial_profile=profile['model'],capture_model='one-coordinate centrifugal radial capture; single acquired fragment orientation, not angular variational capture',fragment_statistics='frozen WL finite bins with conditional state inventory; spectral HDC tails, torsion, molecular rotation and coupled OH rovibronic levels',source_evaluations=0,maximum_orbital_J=Lmax,thermal_capture_direct_cm3_molecule_s=direct.tolist(),OH_degeneracy='published weights divided by two; complex doublet counted in shared reactant measure',controls=reports)
(out/'qualification.json').write_text(json.dumps(report,indent=2)+'\n')
