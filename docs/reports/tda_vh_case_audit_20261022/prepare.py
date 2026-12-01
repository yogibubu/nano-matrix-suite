"""Native GFN2/sTDA analytic vertical harmonic fields, vacuum or ALPB water."""
from pathlib import Path
import sys, json, argparse, time, hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import null_space
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.stda import grimme_xtb_stda
from matrix_gfn2.sf_tda import SFTDAResult
from matrix_gfn2.sf_tda_hessian import SFTDAHessianOperator
from matrix_gfn2.tda_two_photon import molecular_dipole_mo, molecular_dipole_mo_derivative

parser=argparse.ArgumentParser();parser.add_argument('--environment',choices=['vacuum','water'],required=True)
parser.add_argument('--case',choices=['glyoxal','pyrazine'],required=True)
parser.add_argument('--response',choices=['iterative','spectral'],default='spectral')
args=parser.parse_args();OUT=Path(__file__).parent/args.case/args.environment;OUT.mkdir(parents=True,exist_ok=True)
BOHR=1.8897261254578281;EV=27.211386245988
lines=(Path(__file__).parent/'inputs'/f'{args.case}.xyz').read_text().splitlines()[2:]
atoms=[r.split()[0] for r in lines if r.strip()]
seed=np.array([[float(x) for x in r.split()[1:4]] for r in lines if r.strip()])
# Rotate the molecular plane to xy for inspecting the orbital pi weights.
_,_,axes=np.linalg.svd(seed-seed.mean(axis=0),full_matrices=False);seed=seed@axes.T
masses={'H':1.00782503223,'C':12.,'N':14.00307400443,'O':15.99491461957}
mass=np.array([masses[a] for a in atoms]);m=np.repeat(mass,3)
calc=GFN2Calculator(atoms,alpb_solvent=None if args.environment=='vacuum' else 'water',
    scf_energy_tolerance_hartree=1e-12,scf_wavefunction_tolerance_electron=1e-10,
    scf_mixer_tolerance=1e-10,maximum_scf_iterations=800)
def objective(y):
    r=calc.evaluate(y.reshape(-1,3)/BOHR,compute_cm5=False,compute_bond_orders=False)
    return r.energy_hartree,r.gradient_hartree_per_bohr.ravel()
if (OUT/'geometry.npz').exists():
    y=np.load(OUT/'geometry.npz')['coordinates_bohr'];iterations=-1
else:
    opt=minimize(objective,(seed*BOHR).ravel(),jac=True,method='BFGS',options=dict(gtol=2e-7,maxiter=200))
    y=opt.x.reshape(-1,3);iterations=opt.nit
ground=calc.evaluate(y/BOHR,retain_orbitals=True,compute_cm5=False,compute_bond_orders=False)
gradient_max=float(np.max(abs(ground.gradient_hartree_per_bohr)))
assert gradient_max<2e-6,gradient_max
np.savez_compressed(OUT/'geometry.npz',coordinates_bohr=y,gradient=ground.gradient_hartree_per_bohr)
(OUT/'geometry.xyz').write_text(f'{len(atoms)}\nGFN2 {args.environment}, S0 minimum\n'+''.join(f'{a} {x/BOHR:.12f} {y/BOHR:.12f} {z/BOHR:.12f}\n' for a,(x,y,z) in zip(atoms,y)))
print('S0 minimum',args.environment,iterations,gradient_max,flush=True)
state=ground.orbital_state
center=np.average(y,axis=0,weights=mass);rigid=[]
for axis in np.eye(3):
    rigid.append(np.tile(axis,len(atoms))*np.sqrt(m))
    rigid.append(np.cross(np.tile(axis,(len(atoms),1)),y-center).ravel()*np.sqrt(m))
Q=null_space(np.array(rigid))/np.sqrt(m)[:,None]
H0=calc.ground_state_hessian(state).hessian_hartree_per_bohr2
F0=Q.T@H0@Q;F0=.5*(F0+F0.T)
print('S0 Hessian',np.linalg.eigvalsh(F0)[:5],flush=True)
assert min(np.linalg.eigvalsh(F0))>0,'S0 reference is not a vibrational minimum'
excited=grimme_xtb_stda(state,roots=20,spectral_range_ev=30.)
base=calc.closed_shell_stda_hessian(state,excited=excited,root=0,spectral_range_ev=30.)
A=base.first_matrix.matrix_hartree;A1=base.operator.matrix_first_derivative
energy,U=np.linalg.eigh(A)
proxy=SFTDAResult(energy,U.T,np.linalg.norm(A@U-U*energy,axis=0),0,True)
dip=np.sqrt(2)*molecular_dipole_mo(state)[:,excited.occupied_orbitals,excited.virtual_orbitals]
mu=dip@U
values,vectors=np.linalg.eigh(state.overlap)
lowdin=(vectors*np.sqrt(values))@vectors.T@state.coefficients
pz=(np.sum(abs(state.basis.spherical_to_cartesian[state.basis.cartesian_type==4])**2,axis=0)>1e-8)
pi=np.sum(abs(lowdin[pz])**2,axis=0)
hole=(abs(U.T)**2)@pi[excited.occupied_orbitals]
particle=(abs(U.T)**2)@pi[excited.virtual_orbitals]
rows=[];candidates=[]
for root in range(min(40,len(energy))):
    separation=float(min(abs(np.delete(energy,root)-energy[root])))
    row=dict(root=root+1,energy_ev=float(energy[root]*EV),dipole_squared=float(mu[:,root]@mu[:,root]),
        hole_pi_weight=float(hole[root]),particle_pi_weight=float(particle[root]),nearest_gap_ev=separation*EV)
    accepted=(root<6 and row['nearest_gap_ev']>.01)
    row['candidate']=bool(accepted);rows.append(row)
    if accepted:candidates.append(root)
(OUT/'electronic_states.json').write_text(json.dumps(rows,indent=2)+'\n')
state_arrays=dict(C=state.coefficients,S=state.overlap,energies=energy,U=U,occ=excited.occupied_orbitals,
    vir=excited.virtual_orbitals,coordinates_bohr=y,Q=Q,F0=F0,H0=H0,mu=mu)
for name in ('cartesian_atom','cartesian_type','primitive_offsets','primitive_exponents','primitive_coefficients','spherical_to_cartesian'):
    state_arrays['basis_'+name]=getattr(state.basis,name)
np.savez_compressed(OUT/'electronic.npz',**state_arrays)
print('Root candidates',[(r+1,float(energy[r]*EV)) for r in candidates],flush=True)
assert candidates,'no resolved low root'
current={}
def second(direction):
    key=np.asarray(direction).tobytes()
    if current.get('key')!=key:
        current.clear();current['key']=key;current['matrix']=base.matrix_second_derivative_action(direction)
    return current['matrix']
operators={root:SFTDAHessianOperator(base.operator.tda_operator,proxy,A1,second,root=root,
    ground_state_hessian_operator=None,response_tolerance=1e-10) for root in candidates}
fields={root:np.empty((Q.shape[1],Q.shape[1])) for root in candidates}
second_symmetry=[]
started=time.perf_counter()
for col in range(Q.shape[1]):
    direction=Q[:,col]
    a2=second(direction)
    second_symmetry.append(float(np.max(abs(a2-a2.swapaxes(-1,-2)))))
    assert np.all(np.isfinite(a2)) and second_symmetry[-1]<1e-7,second_symmetry[-1]
    av=np.einsum('q,qij->ij',direction,A1)
    for root in candidates:
        u=U[:,root];coupling=U.T@av@u
        denominator=energy[root]-energy;denominator[root]=1.;coupling[root]=0.
        du=U@(coupling/denominator)
        explicit=np.einsum('i,qij,j->q',u,a2,u)
        relaxation=2*np.einsum('i,qij,j->q',u,A1,du)
        fields[root][:,col]=(Q.T@operators[root].excitation_matvec(direction)+F0[:,col] if args.response=='iterative' else Q.T@(explicit+relaxation)+F0[:,col])
    print('Analytic VH column',col+1,Q.shape[1],time.perf_counter()-started,flush=True)
ddip_mo=molecular_dipole_mo_derivative(state,base.molecular_response.first.coefficient_derivative)
ddip=np.sqrt(2)*ddip_mo[...,excited.occupied_orbitals,excited.virtual_orbitals].reshape(3,y.size,-1)
diagnostics=[]
for root in candidates:
    raw=fields[root];F1=.5*(raw+raw.T)
    g=np.einsum('i,qij,j->q',U[:,root],A1,U[:,root])
    dmu=np.empty((3,y.size))
    for k in range(y.size):
        couplings=U.T@A1[k]@U[:,root]
        denom=energy[root]-energy;denom[root]=1.;couplings[root]=0.
        dv=U@(couplings/denom)
        dmu[:,k]=ddip[:,k]@U[:,root]+dip@dv
    eigen=np.linalg.eigvalsh(F1)
    item=dict(root=root+1,energy_ev=float(energy[root]*EV),curvature_eigenvalues=eigen.tolist(),
        positive_curvature=bool(min(eigen)>0),raw_reciprocity=float(np.max(abs(raw-raw.T))),
        quadratic_origin_ev=float((energy[root]-.5*(Q.T@g)@np.linalg.solve(F1,Q.T@g))*EV))
    diagnostics.append(item)
    np.savez_compressed(OUT/f'root_{root+1}.npz',F0=F0,F1=F1,gradient=Q.T@g,
        gap_hartree=energy[root],mu=mu[:,root],dmu=dmu@Q,Q=Q,coordinates_bohr=y)
    print('VH curvature',json.dumps(item),flush=True)
report=dict(molecule=args.case,environment=args.environment,ground_gradient_max=gradient_max,
    coordinate_identity=hashlib.sha256(Q.tobytes()).hexdigest(),roots=diagnostics,second_matrix_symmetry=second_symmetry,root_response=args.response,analytic_diagnostics=base.diagnostics,
    derivative_route=base.derivative_route,scope='complete native analytic VH fields, separate ground-state minima in vacuum and ALPB water')
(OUT/'curvatures.json').write_text(json.dumps(report,indent=2)+'\n')
