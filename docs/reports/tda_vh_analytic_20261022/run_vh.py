"""Native analytic-Hessian VH handoff to existing TRINITY/SATI on Oracle."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import null_space
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
SATI=Path(os.environ['SATI_SOURCE'])
sys.path[:0]=[str(SATI/'packages'/p/'src') for p in ('matrix-trinity','matrix-gf')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import grimme_xtb_stda
from matrix_gfn2.tda_two_photon import molecular_dipole_mo
from matrix_trinity.vibronic_harmonic import ESALCHarmonicState,harmonic_vibronic_from_esalc
from matrix_trinity.vibronic_ti import harmonic_vibronic_ti
from matrix_trinity.vibronic_td import harmonic_vibronic_td
from matrix_trinity.vibronic_workflow import vibronic_json_value
OUT=Path(__file__).parent/'water_vh';OUT.mkdir(exist_ok=True)
mass=np.array([15.99491461957,1.00782503223,1.00782503223]);m=np.repeat(mass,3)
calc=GFN2Calculator(['O','H','H'],scf_energy_tolerance_hartree=1e-12,
    scf_wavefunction_tolerance_electron=1e-10,scf_mixer_tolerance=1e-10,maximum_scf_iterations=500)
def objective(y):
    result=calc.evaluate(y.reshape(3,3)/1.8897261254578281,compute_cm5=False,compute_bond_orders=False)
    return result.energy_hartree,result.gradient_hartree_per_bohr.ravel()
seed=np.array([[0.,0.,0.],[.76,0.,.59],[-.76,0.,.59]])*1.8897261254578281
opt=minimize(objective,seed.ravel(),jac=True,method='BFGS',options=dict(gtol=1e-7,maxiter=100))
y=opt.x.reshape(3,3)
ground=calc.evaluate(y/1.8897261254578281,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False)
assert np.max(abs(ground.gradient_hartree_per_bohr))<1e-6
state=ground.orbital_state
center=np.average(y,axis=0,weights=mass);rigid=[]
for axis in np.eye(3):
    rigid.append(np.tile(axis,3)*np.sqrt(m))
    rigid.append(np.cross(np.tile(axis,(3,1)),y-center).ravel()*np.sqrt(m))
Q=null_space(np.array(rigid))/np.sqrt(m)[:,None]
H0=calc.ground_state_hessian(state).hessian_hartree_per_bohr2
F0=Q.T@H0@Q;F0=.5*(F0+F0.T)
identity=hashlib.sha256(Q.tobytes()).hexdigest()
initial=ESALCHarmonicState(F0,np.eye(3),np.zeros(3),identity,label='native GFN2 S0')
excited=grimme_xtb_stda(state,roots=20,spectral_range_ev=30.)
dip=np.sqrt(2)*molecular_dipole_mo(state)[:,excited.occupied_orbitals,excited.virtual_orbitals]
attempts=[];chosen=None
for root,energy in enumerate(excited.excitation_energies_hartree):
    mu=dip@excited.amplitudes[root]
    if energy<=0 or mu@mu<1e-8:
        attempts.append(dict(root=root+1,energy_ev=float(energy*27.211386245988),status='nonpositive_or_dark'));continue
    operator=calc.closed_shell_stda_hessian(state,excited=excited,root=root,spectral_range_ev=30.)
    F1=Q.T@np.column_stack([operator.matvec(Q[:,k]) for k in range(Q.shape[1])])
    F1=.5*(F1+F1.T)
    vector=excited.amplitudes[root]
    gradient=np.einsum('i,abij,j->ab',vector,operator.first_matrix.derivative_hartree_per_bohr,vector)
    final=ESALCHarmonicState(F1,np.eye(3),np.zeros(3),identity,gradient_hartree=Q.T@gradient.ravel(),label=f'native sTDA root {root+1}')
    if min(np.linalg.eigvalsh(F1))<=0:
        attempts.append(dict(root=root+1,energy_ev=float(energy*27.211386245988),status='nonpositive_final_curvature',eigenvalues=np.linalg.eigvalsh(F1).tolist()));continue
    model=harmonic_vibronic_from_esalc(initial,final,electronic_gap_cm=energy*219474.6313705,
        transition_dipole_au=mu,pes_model='VH')
    if model.origin_cm<=0:
        attempts.append(dict(root=root+1,status='nonpositive_quadratic_origin'));continue
    chosen=dict(root=root+1,excitation_energy_ev=float(energy*27.211386245988),
        initial_frequencies_cm=model.initial_frequencies_cm.tolist(),final_frequencies_cm=model.final_frequencies_cm.tolist(),
        mode_map=model.mode_map.tolist(),origin_cm=model.origin_cm,derivative_route=operator.derivative_route,
        hessian_diagnostics=operator.diagnostics)
    np.savez_compressed(OUT/'model.npz',coordinates_bohr=y,Q=Q,F0=F0,F1=F1,gradient=gradient,
        wi=model.initial_frequencies_cm,wf=model.final_frequencies_cm,J=model.mode_map,
        shift=model.final_shift_dimensionless,gap=model.electronic_gap_cm,mu=mu)
    break
report=dict(chosen=chosen,attempts=attempts,selection='first positive bright root with positive VH curvatures and quadratic origin',
    scope='native analytic-Hessian VH-FC pipeline qualification; minimal-basis GFN2/sTDA, no experimental accuracy or Rydberg benchmark',
    ground_gradient_max=float(np.max(abs(ground.gradient_hartree_per_bohr))))
(OUT/'selection.json').write_text(json.dumps(vibronic_json_value(report),indent=2)+'\n')
assert chosen is not None,'No bound positive-energy VH model among the predefined native roots'
def save(name,result):
    arrays={k:result.pop(k) for k in list(result) if isinstance(result[k],np.ndarray)}
    for key in ('line_columns','components','component_densities_au2_per_cm'):
        for k,v in result.pop(key,{}).items():arrays[key+'_'+k]=v
    np.savez_compressed(OUT/(name+'.npz'),**arrays)
    (OUT/(name+'.json')).write_text(json.dumps(vibronic_json_value(result),indent=2)+'\n')
save('TI',harmonic_vibronic_ti(model,operator='FC',selection='adaptive',target_fraction=.9999,
    maximum_states=300000,maximum_transitions=300000,maximum_integrals=1000000,workers=2,line_format='columns'))
for step,points,tag in ((.25,4097,'base'),(.125,8193,'fine')):
    save('TD_'+tag,harmonic_vibronic_td(model,operator='FC',time_step_fs=step,time_points=points,
        temperature_K=0.,gaussian_sigma_cm=80.,workers=2))
print(json.dumps(chosen,indent=2),flush=True)
