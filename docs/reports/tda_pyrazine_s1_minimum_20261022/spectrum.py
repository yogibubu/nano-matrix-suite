"""AH FC/HT spectrum from the two native stationary Cartesian fields."""
from pathlib import Path
import os,sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3];O=Path(__file__).parent
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
SATI=Path(os.environ['SATI_SOURCE']);sys.path[:0]=[str(SATI/'packages'/p/'src') for p in ('matrix-trinity','matrix-gf')]
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState,HarmonicVibronicModel,CM_PER_HARTREE,HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.vibronic_td import harmonic_vibronic_td
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_workflow import vibronic_json_value
R=ROOT/'docs/reports/tda_vh_case_audit_20261022/pyrazine/vacuum';f=np.load(R/'root_1.npz');end=np.load(O/'analytic_hessian.npz');s=json.loads((O/'summary.json').read_text());assert s['positive_modes']==24
M=np.repeat(np.array([12.]*4+[14.00307400443]*2+[1.00782503223]*4),3);n=24;c=HESSIAN_EIGENVALUE_TO_CM/np.sqrt(CM_PER_HARTREE)
wi,ti,_,_=ESALCHarmonicState(f['F0'],np.eye(n),np.zeros(n),'S0').modes();wf,tf,_,_=ESALCHarmonicState(end['F1'],np.eye(n),np.zeros(n),'S1').modes()
Li=np.sqrt(M)[:,None]*(f['Q']@ti/c);Lf=np.sqrt(M)[:,None]*(end['Q']@tf/c)
J=Lf.T@Li;delta=(f['coordinates_bohr']-end['coordinates_bohr']).ravel();k=Lf.T@(np.sqrt(M)*delta)/c
posterior=json.loads((R/'calibration.json').read_text())['posterior_spectrum_offset_ev'];EV=27.211386245988
# Ground energy follows directly from the original ground-geometry native total and gap.
initial_record=json.loads((O/'trajectory.json').read_text())[0];initial_total=initial_record['energy_hartree'];e0=initial_total-initial_record['gap_ev']/EV
gap=(s['total_energy_hartree']-e0)*CM_PER_HARTREE+posterior*8065.54393734921
model=HarmonicVibronicModel(wi,wf,J,np.sqrt(wf)*k,gap,f['mu'],f['dmu']@ti/np.sqrt(wi)[None,:],provenance=dict(pes_model='AH',scope='Two stationary native fields, full Cartesian mass-weighted Duschinsky projection; common molecular orientation preserved by D2h symmetry, no fitted curvature or geometry',posterior_spectrum_offset_ev=posterior,ground_gradient_max=1.0969944429228828e-7,final_gradient_max=s['stationary']['gradient_max']))
np.savez_compressed(O/'AH_model.npz',wi=wi,wf=wf,J=J,shift=model.final_shift_dimensionless,mu=model.transition_dipole_au,dmu=model.transition_gradient_dimensionless_au,relaxed_gap_cm=gap,origin_cm=model.origin_cm,Li=Li,Lf=Lf)
def save(name,result):
 arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)};other={k:v for k,v in result.items() if k not in arrays}
 for key in ('line_columns','components','component_densities_au2_per_cm'):
  for k,v in other.pop(key,{}).items():arrays[key+'_'+k]=v
 np.savez_compressed(O/(name+'.npz'),**arrays);(O/(name+'.json')).write_text(json.dumps(vibronic_json_value(other),indent=2)+'\n')
for temp in (0,300):
 for step,points,tag in ((.25,4097,'base'),(.125,8193,'fine')):
  print('AH',temp,tag,flush=True);save(f'AH_TD_{temp}K_{tag}',harmonic_vibronic_td(model,operator='FCHT',temperature_K=temp,time_step_fs=step,time_points=points,gaussian_sigma_cm=80.,workers=8))
print('AH TI',flush=True);save('AH_TI_0K',harmonic_vibronic_ti(model,operator='FCHT',selection='adaptive',target_fraction=.9999,maximum_states=2000000,maximum_transitions=2000000,maximum_integrals=4000000,workers=8,line_format='columns'))
(O/'AH_summary.json').write_text(json.dumps(dict(pes_model='AH',origin_ev=model.origin_cm/8065.54393734921,adiabatic_electronic_gap_ev=gap/8065.54393734921,initial_orthogonality_error=float(np.linalg.norm(Li.T@Li-np.eye(24))),final_orthogonality_error=float(np.linalg.norm(Lf.T@Lf-np.eye(24))),duschinsky_orthogonality_error=float(np.linalg.norm(J.T@J-np.eye(24))),duschinsky_condition=float(np.linalg.cond(J)),posterior_offset_ev=posterior,scope=model.provenance),indent=2)+'\n');print('AH COMPLETE',flush=True)
