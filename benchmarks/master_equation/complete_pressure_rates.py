"""Ar master equation using common-reference molecular state measures."""
import os
from pathlib import Path
import sys,subprocess,json,argparse,hashlib
import numpy as np

def setup():
 if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':raise RuntimeError('verified Mac Studio required')
 root=Path(os.environ['MATRIX_ME_RUN_ROOT']);base=root/'molecular'
 for src in (root/'packages').glob('*/src'):sys.path.insert(0,str(src))
 return root,base

def main():
 root,base=setup()
 from matrix_kinetics.master_equation.workflow import run_request
 from matrix_kinetics.master_equation.xyzin import write_request,load_request
 from matrix_rovib.statistical_convolution import convolve_discrete_measure
 from matrix_kinetics.master_equation.molecular_inputs import average_resolved_crp
 from scipy.integrate import simpson
 from scipy.special import logsumexp
 p=argparse.ArgumentParser();p.add_argument('--step',type=float,default=25.);p.add_argument('--maximum',type=float,default=20000.);p.add_argument('--alpha',type=float,default=200.);p.add_argument('--stanton-adjusted',action='store_true');a=p.parse_args();de=a.step
 source=base/'output/master_equation';out=source/('Stanton_adjusted_pressure' if a.stanton_adjusted else 'complete_pressure_rates');out.mkdir(exist_ok=True)
 density=np.load(source/'complete_complex_density/density_de5.npz');CH=np.load(source/('CH_stanton_adjusted' if a.stanton_adjusted else 'CH_complete_microcanonical')/'complete_flux.npz');OH=np.load(base/'complete_rates_input/output/rate_assembly/R2/IRC_transverse'/('Stanton_adjusted/spectra/statistical_spectra.npz' if a.stanton_adjusted else 'spectra/statistical_spectra.npz'));capture=np.load(source/'complete_capture/capture_de2.5.npz');T=CH['temperatures_K'];beta=1.4387768775039338/T
 origin=float(density['origin_cm'])-12954.2297430901;N=int((a.maximum-origin)/de)+1;axis=origin+np.arange(N)*de
 counts=convolve_discrete_measure(np.ones(1),de,density['excitation_energy_cm'],density['state_counts'],algorithm='positive_direct')[:N];active=counts>0;axis=axis[active];counts=counts[active]
 # Explicit conservative piecewise-linear averaging of supplied CRPs over a grain.
 def average(x,y):
  return average_resolved_crp(x,y,axis,np.full(len(axis),de),closed_below_support=True)
 C=average(CH['energy_cm'],CH['crp'][1]);O=average(OH['rotated_excitation_cm'],OH['rovibrational_cumulative_probability'][1]);cap=average(capture['energy_cm'],capture['crp']);logD=CH['reactant_log_measure']
 highp=np.array([2.99792458e10*np.exp(-logD)*simpson(curve[None,:]*np.exp(-beta[:,None]*grid),x=grid,axis=1) for grid,curve in ((CH['energy_cm'],CH['crp'][1]),(OH['rotated_excitation_cm'],OH['rovibrational_cumulative_probability'][1]))]);q=logsumexp(np.log(counts)[None,:]-beta[:,None]*axis,axis=1);expected_q=density['complete_log_partition_common']+beta*12954.2297430901
 # Volume-additive complex LJ estimate from a single monomer parameter source.
 sigma=(3.626**3+2.75**3)**(1/3);epsilon=(481.8*3.626**6+80.*2.75**6)/sigma**6
 ref='OH+CH3OH:separated-rovibronic-ground:composite-v1';request=dict(schema='matrix.kinetics.master_equation.request.v1',mode='numerical_diagnostic',energy_reference=ref,temperatures_K=T.tolist(),pressures_Pa=(np.array([0,1e-4,1e-3,1e-2,.1,1.,10.,100.])*1e5).tolist(),wells=[dict(well='RC',energy_cm=axis.tolist(),width_cm=np.full(len(axis),de).tolist(),log_counts=np.log(counts).tolist(),included_sectors=['SAM','LAM','rotation'])],capture=dict(well='RC',crp=cap.tolist(),partition_energy_reference=ref,reactant_log_partition_per_cm3=logD.tolist()),product_channels=[dict(well='RC',name='H2O+CH2OH',crp=C.tolist()),dict(well='RC',name='H2O+CH3O',crp=O.tolist())],bath_gases=[dict(name='Ar',mole_fraction=1.,mass_amu=39.948)],well_bath_parameters={'RC':{'Ar':dict(well_mass_amu=49.0289544,collision_model='lennard_jones',well_sigma_angstrom=sigma,bath_sigma_angstrom=3.33,well_epsilon_K=epsilon,bath_epsilon_K=136.5,alpha_300_cm=a.alpha,alpha_exponent=.8,energy_model='bin_integrated')}},execution=dict(workers=4,cpu_budget=4,threads_per_worker=1,checkpoint_directory=str(out/('checkpoints_de'+format(de,'g')+'_E'+format(a.maximum,'g')+'_a'+format(a.alpha,'g')))),provenance=dict(host='Mac Studio di Vincenzo',complex_ground_relative_reactants_cm=origin,CH='revDSD/jun-cc-pVTZ field and Stanton ab-initio barrier',OH='qualified analytic PES and its reactant rovibronic ground',complex='analytic PES conditional 12SAM + 6LAM + rotation',capture='single acquired radial orientation with centrifugal partial waves; anisotropic capture not qualified',collision_parameters='estimated volume-additive monomer LJ, alpha sensitivity; not measured complex-Ar data',transport_source='https://web.stanford.edu/group/haiwanglab/FFCM2/docs/TrialModel/Transport/',source_evaluations=0,subthreshold_tight_flux='no extrapolation below the archived separated-reactant threshold; pressure model is conditional on supplied flux support',pressure_interpretation='long-time product/return yields; no artificial irreversible stabilization sink'))
 if a.stanton_adjusted:
  from molecular_barrier_controls import reference
  request['provenance'].update(barrier_reference=reference(),CH='revDSD field; adjusted Stanton electronic origin',OH='analytic PES field; adjusted Stanton electronic origin and explicit OH SO reference')
 label='de'+format(de,'g')+'_E'+format(a.maximum,'g')+'_a'+format(a.alpha,'g');path=out/(label+'.xyzin');geom=json.loads((base/'input/RC.json').read_text());xyz=geom.get('xyz_angstrom',geom.get('xyz'));symbols=geom.get('symbols', ['C','O','H','H','H','H','O','H'])
 if xyz is None:
  f=np.load(source/'complex_12SAM/field.npz');xyz=f['xyz']
 if not path.exists():path.write_text(str(len(xyz))+'\nOH + methanol complex; common-energy kinetic request\n'+'\n'.join(s+' '+' '.join(format(float(v),'.14g') for v in row) for s,row in zip(symbols,xyz))+'\n')
 write_request(path,request);request=load_request(path)
 print('ME START',label,'states',len(axis),'complex thermal error',np.expm1(q-expected_q),'canonical tight rates',highp,flush=True)
 result=run_request(request);result.update(grid_step_cm=de,energy_maximum_cm=a.maximum,alpha_300_cm=a.alpha,complex_partition_relative_difference=np.expm1(q-expected_q).tolist(),canonical_tight_rates_cm3_molecule_s=highp.tolist(),temperatures_K=T.tolist(),input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 (out/(label+'.json')).write_text(json.dumps(result,indent=2)+'\n');print('ME COMPLETE',label,[(r['temperature_K'],r['pressure_Pa']/1e5,r['rates_cm3_molecule_s'])for r in result['rows']],flush=True)
if __name__=='__main__':main()
