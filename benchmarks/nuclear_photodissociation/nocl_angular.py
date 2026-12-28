"""Three-coordinate scalar-J=0 NOCl nuclear response, public hybrid potential.

A unit scalar operator tests nuclear dynamics. It is not an electric-dipole
J=0 to J=1 spectrum or an absolute molecular photodissociation cross section.
"""
import argparse,json,time,socket,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import kron,eye,diags,csc_matrix
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from scipy.constants import physical_constants
from matrix_dvr.jacobi_bend import legendre_bend_dvr
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import coupled_nuclear_radial_model
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
from nocl_public_field import NOClPublicField

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--angular-order',type=int,default=8)
parser.add_argument('--fragment-states',type=int,default=4)
parser.add_argument('--energies',type=float,nargs='+',default=[.8,1.,1.2])
parser.add_argument('--prepare-only',action='store_true')
args=parser.parse_args();start=time.perf_counter()
f=NOClPublicField('nocl_public_model.json');muR=f.data['mass_R_amu']*f.amu;mur=f.data['mass_r_amu']*f.amu
bend=legendre_bend_dvr(args.angular_order);nt=len(bend.cosines)
rb=FiniteElementDVR(np.linspace(0,1.5,7),order=8);r=rb.nodes[:-1]+1.5;nr=len(r);tr=rb.kinetic()[:-1,:-1]/mur
if not 1<=args.fragment_states<=nr:parser.error('Invalid fragment-state count')
j2=bend.angular_momentum_squared
internal_kinetic=kron(csc_matrix(tr),eye(nt))+kron(diags(1/(2*mur*r*r)),csc_matrix(j2))
# Bound state in the complete r/bend primitive product, with the physical
# J=0 radial contribution j^2/(2 mu_R R^2), including both angular terms.
Rleft=3.8;ib=FiniteElementDVR(np.linspace(0,1.8,9),order=8);R=ib.nodes[:-1]+Rleft;nR=len(R)
tR=ib.kinetic()[:-1,:-1]/muR
v=f.ground(R[:,None,None],r[None,:,None],bend.cosines[None,None,:])
h0=(kron(csc_matrix(tR),eye(nr*nt))+kron(eye(nR),internal_kinetic)
    +kron(diags(1/(2*muR*R*R)),kron(eye(nr),csc_matrix(j2)))+diags(v.ravel()))
trial=(np.exp(-((R-4.315)/.15)**2)[:,None,None]*np.exp(-((r-2.136)/.11)**2)[None,:,None]
       *np.exp(-((bend.cosines-np.cos(np.deg2rad(127.4)))/.16)**2)[None,None,:]
       *np.sqrt(ib.weights[:-1,None,None]*rb.weights[None,:-1,None]*bend.weights[None,None,:]))
bound_start=time.perf_counter()
cache=Path('initial_state.npz');reused_initial=cache.exists();matrix=h0.tocsc()
fingerprint=hashlib.sha256(matrix.data.tobytes()+matrix.indices.tobytes()+matrix.indptr.tobytes()).hexdigest()
definition=hashlib.sha256(Path(__file__).read_bytes().split(b'bound_start=')[0]+Path('nocl_public_field.py').read_bytes()+Path('nocl_public_model.json').read_bytes()+str(nt).encode()).hexdigest()
if cache.exists():
    with np.load(cache,allow_pickle=False) as old:
        if 'operator_definition_sha256' not in old or str(old['operator_definition_sha256'])!=definition:
            raise ValueError('Initial-state checkpoint belongs to a different operator; use a separate run directory')
        e=np.atleast_1d(old['energy_hartree']);psi=old['coefficients'][:,None]
else:
    e,psi=eigsh(h0,k=1,which='SA',v0=trial.ravel(),tol=1e-9,maxiter=20000)
e0=float(e[0]);residual=float(np.linalg.norm(h0@psi[:,0]-e0*psi[:,0]));assert residual<1e-8
initial=psi[:,0].reshape(nR,nr*nt);full_initial=np.vstack([initial,np.zeros((1,nr*nt))])
bound_seconds=time.perf_counter()-bound_start
if not cache.exists():np.savez(cache,energy_hartree=e0,coefficients=psi[:,0],angular_order=nt,NO_primitive_dimension=nr,operator_sha256=fingerprint,operator_definition_sha256=definition)
if args.prepare_only:
    report=dict(status='prepared_initial_state',angular_order=nt,NO_primitive_dimension=nr,
                energy_hartree=e0,residual=residual,elapsed_seconds=time.perf_counter()-start)
    Path('bound_state.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    raise SystemExit(0)
# Fragment eigenfunctions with the NO rotational kinetic term included.
energies=[];vectors=[];labels=[]
for j in range(nt):
    vals,vec=eigh(tr+np.diag(f.no_potential(r)+j*(j+1)/(2*mur*r*r)))
    block=np.einsum('rv,t->rtv',vec[:,:args.fragment_states],bend.modal_to_dvr[:,j]).reshape(nr*nt,args.fragment_states)
    for vindex in range(args.fragment_states):energies.append(vals[vindex]);vectors.append(block[:,vindex]);labels.append((vindex,j))
order=np.argsort(energies);thresholds=np.array(energies)[order];U=np.array(vectors).T[:,order];labels=np.array(labels)[order]
contraction=ContractedModeProduct(thresholds*f.cm,U,np.array([0.]),thresholds[-1]*f.cm+1)
coeff=f.interaction_operators(r[:,None],bend.cosines[None,:])
projected=np.array([contraction.project_matrix(diags(c.ravel())) for c in coeff])
# Remove only matrix-multiplication roundoff from exactly Hermitian factors.
assert np.max(abs(projected-projected.swapaxes(1,2)))<1e-12*max(1.,np.max(abs(projected)))
projected=.5*(projected+projected.swapaxes(1,2));limits=np.diag(thresholds)
maps=f.data['s1_maps']
def potential(x):
    er=np.exp(maps['R_exponent']*(x+Rleft-maps['R_reference_bohr']))
    return limits[None]+np.einsum('mr,mij->rij',er[None]*(1-er[None])**np.arange(5)[:,None],projected)
def source(x):
    values=np.zeros((len(x),nr*nt));valid=(x>=0)&(x<=ib.radius)
    values[valid]=ib.evaluate(x[valid])@full_initial
    return contraction.project(values.T).T[:,:,None]
prep=time.perf_counter()
model=coupled_nuclear_radial_model(np.linspace(0,24-Rleft,121),potential,source,
    reduced_mass=muR,thresholds=thresholds,angular_momenta=labels[:,1],radial_origin=Rleft,
    order=8,storage='sparse',maximum_matrix_bytes=2*1024**3)
solver=model.outgoing(method='sparse',radial_ordering=True,permutation='NATURAL')
preparation=time.perf_counter()-prep;scan=time.perf_counter();result=[];flux=[]
for index,photon in enumerate(args.energies):
    energy=e0+photon/physical_constants['Hartree energy in eV'][0]
    opened,amp=solver.evaluate_amplitudes(energy);row=np.zeros(len(thresholds));row[opened]=abs(amp[0])**2;result.append(row)
    if index==0:
        audit=solver.evaluate(energy);flux.append(float(np.max(abs(audit.scattering.conj().T@audit.scattering-np.eye(len(opened))))))
        assert flux[-1]<1e-7
    assert np.all(np.isfinite(row))
result=np.array(result);scan_seconds=time.perf_counter()-scan
probability=abs(initial.reshape(nR,nr,nt))**2
source_norm=float(np.sum(model.operators.sources**2))
report=dict(status='completed_scalar_J0_nuclear_control',host=socket.gethostname(),numerical_threads=1,
    angular_order=nt,NO_primitive_dimension=nr,fragment_vibrational_states=args.fragment_states,channels=len(thresholds),
    angular_measure='d(cos(theta))',radial_functions=model.operators.basis.size,total_dimension=model.operators.hamiltonian.shape[0],
    initial_energy_hartree=e0,initial_operator_sha256=fingerprint,initial_operator_definition_sha256=definition,reused_initial_checkpoint=reused_initial,initial_residual=residual,initial_solve_seconds=bound_seconds,
    retained_source_norm=source_norm,initial_probability_first_R_element=float(probability[R<4.025].sum()),
    initial_probability_last_R_element=float(probability[R>5.375].sum()),
    photons_eV=args.energies,total_density_hartree_inverse=result.sum(axis=1).tolist(),maximum_flux_error=max(flux),
    preparation_seconds=preparation,scan_seconds=scan_seconds,elapsed_seconds=time.perf_counter()-start,
    optical_scope='unit scalar nuclear source, not a laboratory electric-dipole operator',
    model='public Manthe interaction plus ExoMol NO curve; spin-free scalar J=0')
Path('nocl_angular.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez('nocl_angular.npz',photons_eV=args.energies,partial_density=result,labels_v_j=labels,
    thresholds_hartree=thresholds,initial_energy_hartree=e0,initial_angular_probability=probability.sum(axis=(0,1)),
    cosines=bend.cosines)
print(json.dumps(report,indent=2),flush=True)
