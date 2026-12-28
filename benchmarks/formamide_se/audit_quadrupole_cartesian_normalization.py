"""Independent first-order linear-rotor quadrupole normalization audit."""
from pathlib import Path
import os,sys
ROOT=Path(os.environ.get("FAM_CAMPAIGN_ROOT",Path(__file__).resolve().parent))
sys.path.insert(0,str(ROOT))
from run_joint_geometry_spectrum import save,DATA,systems_and_nuisance
from matrix_rovib.spin_hyperfine import quadrupole_body_block,_quadrupole_scalar_factor,_quadrupole_cartesian_normalization
from matrix_rovib.global_fit import fit_global_assigned_spectra
if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Run numerical audit remotely')
rows=[]
for twoI in (2,3,4,5,6):
 for N in (1,2,3):
  b=quadrupole_body_block(N,N,(1.,-.5,-.5,0.,0.,0.),'Ir',twoI)[N,N]
  for twoF in range(abs(2*N-twoI),2*N+twoI+1,2):
   native=float((b*_quadrupole_scalar_factor(N,N,0,2*N,2*N,(twoI,),(twoI,),twoF,(twoI,),0)).real)
   I=twoI/2;F=twoF/2;C=F*(F+1)-I*(I+1)-N*(N+1)
   analytic=-(.75*C*(C+1)-N*(N+1)*I*(I+1))/(2*I*(2*I-1)*(2*N-1)*(2*N+3))
   rows.append(dict(I=I,N=N,F=F,native_MHz=native,analytic_MHz=analytic,error_MHz=native-analytic))
maximum=max(abs(r['error_MHz']) for r in rows)
save(ROOT/'full_geometry_refinement_fits/quadrupole_normalization_audit.json',dict(rows=rows,maximum_error_MHz=maximum,physical_definition='H_Q=chi[3Iz^2-I(I+1)]/[4I(2I-1)] for a fixed axial EFG; first-order linear-rotor energies',spin_normalizations={str(i/2):_quadrupole_cartesian_normalization(i) for i in (2,3,4,5,6)}))
if maximum>1e-11:raise RuntimeError('Analytical quadrupole audit failed')
print('ANALYTIC_AUDIT',len(rows),maximum,flush=True)
systems,_=systems_and_nuisance();variables=[]
for label,abc in DATA['ABC_MHz'].items():
 variables += [dict(name=f'{label}:{axis}',initial=v,scale=1000.,targets=[dict(system=label,path=f'rotor.{axis}_MHz')]) for axis,v in zip('ABC',abc)]
request=dict(schema='matrix.lock.global_spectral_fit.v1',datasets=DATA['datasets'],variables=variables,options=dict(max_nfev=80,rank_rcond=1e-10))
save(ROOT/'full_geometry_refinement_fits/fixed_published_hyperfine_control_request.json',request)
r=fit_global_assigned_spectra(systems,request)
save(ROOT/'full_geometry_refinement_fits/fixed_published_hyperfine_control.json',r)
print('FIXED_PUBLISHED_HYPERFINE_CONTROL',r['success'],r['metrics']['rms_residual_MHz'],flush=True)
