"""Public NOCl fixed-angle nuclear benchmark: Manthe interaction + ExoMol NO.

Two coordinates, R and r_NO. This explicitly defined variant is not the old
MCTDH field. A unit constant optical operator gives relative nuclear strengths,
not an absolute molecular cross section. All numerical work runs remotely.
"""
from pathlib import Path
import json,time,socket,argparse
import numpy as np
from scipy.constants import physical_constants
from scipy.sparse import kron,eye,diags,csc_matrix
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import coupled_nuclear_radial_model
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
from matrix_trinity.dissociation_channels import contracted_dissociation_channels

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--internal-elements",type=int,default=4)
parser.add_argument("--radial-elements",type=int,default=202)
parser.add_argument("--retained",type=int,nargs="*")
parser.add_argument("--reference-states",type=int,help="Explicit retained reference for primitive-grid checks; default is the full internal space")
args=parser.parse_args()
if args.internal_elements<2 or args.radial_elements<2:parser.error("At least two elements per coordinate required")
start=time.perf_counter()
data=json.loads(Path('nocl_public_model.json').read_text())
cm=physical_constants['hartree-inverse meter relationship'][0]/100
bohr_A=physical_constants['Bohr radius'][0]*1e10
amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
muR=data['mass_R_amu']*amu;mur=data['mass_r_amu']*amu
angle=np.deg2rad(data['fixed_angle_degrees']);cosine=np.cos(angle)
parameters=data['no_emo']
def no_potential(r_bohr):
    r=r_bohr*bohr_A;re=parameters['RE'];reference=re if parameters['RREF']<0 else parameters['RREF']
    powers=np.where(r<re,parameters['PL'],parameters['PR'])
    y=(r**powers-reference**powers)/(r**powers+reference**powers)
    n=np.where(r<re,parameters['NL'],parameters['NR']).astype(int)
    beta=sum(parameters.get('B'+str(i),0)*y**i*(n>=i) for i in range(9))
    return (parameters['VE']+(parameters['DE']-parameters['VE'])*(1-np.exp(-beta*(r-re)))**2)/cm
coeff=np.zeros((4,5,7))
for name,value in data['s1_coefficients'].items():coeff[tuple(map(int,name[1:]))]=value
maps=data['s1_maps'];w=np.exp(maps['cos_exponent']*cosine)-np.exp(maps['cos_exponent']*np.cos(np.deg2rad(maps['angle_reference_degrees'])))
def excited(R,r):
    er=np.exp(maps['R_exponent']*(R-maps['R_reference_bohr']))
    return no_potential(r)+er*np.polynomial.polynomial.polyval3d(
        np.broadcast_to(r-maps['r_reference_bohr'],np.broadcast_shapes(np.shape(R),np.shape(r))),
        np.broadcast_to(1-er,np.broadcast_shapes(np.shape(R),np.shape(r))),
        np.full(np.broadcast_shapes(np.shape(R),np.shape(r)),w),coeff)
def ground(R,r):
    value=np.zeros(np.broadcast_shapes(np.shape(R),np.shape(r)))
    for term in data['s0_terms']:
        a,b,c=term['powers'];value+=term['coefficient']*R**a*r**b*cosine**c
    return value
# Primitive NO stretch DVR, same in the initial and final electronic models.
rleft=1.5;rb=FiniteElementDVR(np.linspace(0,1.5,args.internal_elements+1),order=8)
r=rb.nodes[:-1]+rleft;tr=rb.kinetic()[:-1,:-1]/mur;n=len(r)
hinf=tr+np.diag(no_potential(r));energies,states=eigh(hinf)
# Complete coupled initial two-coordinate state on the finite bound-state box.
Rleft=3.8;ib=FiniteElementDVR(np.linspace(0,1.8,9),order=8)
R=ib.nodes[:-1]+Rleft;tR=ib.kinetic()[:-1,:-1]/muR
v0=ground(R[:,None],r[None,:]);h0=kron(csc_matrix(tR),eye(n))+kron(eye(len(R)),csc_matrix(tr))+diags(v0.ravel())
initial_energy,initial_vector=eigsh(h0,k=1,which='SA',tol=1e-10)
e0=float(initial_energy[0]);initial=initial_vector[:,0].reshape(len(R),n)
if initial.ravel()[np.argmax(abs(initial))]<0:initial=-initial
full_initial=np.vstack([initial,np.zeros((1,n))])
def full_source(x):
    if x<0 or x>ib.radius:return np.zeros((n,1))
    return (ib.evaluate(np.array([x]))@full_initial)[0,:,None]
def hamiltonian(x):return tr+np.diag(excited(x+Rleft,r))
photons_eV=np.linspace(.6,2.,41);hartree_eV=physical_constants['Hartree energy in eV'][0]
final_energies=e0+photons_eV/hartree_eV
records=[];spectra={};partials={}
reference_count=args.reference_states or n
counts=args.retained or [2,4,8,16,reference_count]
if reference_count not in counts:counts.append(reference_count)
if any(k<1 or k>n for k in counts):parser.error("Invalid retained-state count")
for count in sorted(set(counts)):
    before=time.perf_counter()
    ceiling=energies[-1]*cm+1 if count==n else float(.5*(energies[count-1]+energies[count])*cm)
    internal=ContractedModeProduct(energies*cm,states,np.array([0.]),ceiling)
    channels=contracted_dissociation_channels(internal,hamiltonian,full_source,
        asymptotic_hamiltonian=hinf,coordinate_id='NOCl-fixed-angle-R-r-bohr-flat-measure-v1')
    model=coupled_nuclear_radial_model(np.linspace(0,24-Rleft,args.radial_elements+1),channels.potential_matrix,channels.source,
        reduced_mass=muR,thresholds=channels.thresholds,order=8,storage='sparse',maximum_matrix_bytes=512*1024**2)
    solver=model.outgoing(method='sparse',radial_ordering=True,permutation='NATURAL')
    preparation=time.perf_counter()-before;scan=time.perf_counter()
    partial=np.zeros((len(photons_eV),count));unit=[]
    for i,e in enumerate(final_energies):
        if e<=channels.thresholds[0]:continue
        opened,amplitudes=solver.evaluate_amplitudes(e);partial[i,opened]=abs(amplitudes[0])**2
        if i%20==0:
            check=solver.evaluate(e)
            assert np.max(abs(check.amplitudes-amplitudes))<1e-7
            unit.append(np.max(abs(check.scattering.conj().T@check.scattering-np.eye(len(opened)))))
    assert max(unit,default=0)<1e-7, "Scattering flux audit failed"
    assert np.all(np.isfinite(partial)), "Nonfinite response"
    elapsed=time.perf_counter()-scan;spectra[count]=partial.sum(axis=1);partials[count]=partial
    records.append(dict(retained_NO_states=count,radial_functions=model.operators.basis.size,
        total_dimension=model.operators.hamiltonian.shape[0],matrix_nnz=model.operators.hamiltonian.nnz,
        preparation_seconds=preparation,scan_seconds=elapsed,maximum_flux_error=float(max(unit,default=0))))
    np.savez(f'nocl_states_{count}.npz',photons_eV=photons_eV,density=spectra[count],partial=partial)
    Path('nocl_progress.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records[-1]),flush=True)
for record in records:
    k=record['retained_NO_states'];ref=spectra[reference_count]
    record['peak_normalized_difference']=float(np.max(abs(spectra[k]-ref))/max(ref))
    record['integrated_relative_difference']=float(abs(np.trapezoid(spectra[k]-ref,x=photons_eV))/np.trapezoid(ref,x=photons_eV))
    record['lowest_two_channels_difference']=float(np.max(abs(partials[k][:,:2]-partials[reference_count][:,:2]))/max(ref))
report=dict(status='completed_fixed_angle_nuclear_model',model_definition=data['definition'],
    physical_dimensions=2,fixed_angle_degrees=data['fixed_angle_degrees'],
    optical_operator=data['optical_operator'],host=socket.gethostname(),numerical_threads=1,
    initial_energy_hartree=e0,initial_residual_norm=float(np.linalg.norm(h0@initial_vector[:,0]-e0*initial_vector[:,0])),
    NO_primitive_dimension=n,reference_retained_states=reference_count,internal_elements=args.internal_elements,radial_elements=args.radial_elements,fragment_levels_cm=((energies-energies[0])*cm).tolist(),
    records=records,elapsed_seconds=time.perf_counter()-start,
    scope='two-coordinate relative nuclear response; angular dynamics, absolute electronic intensity and comparison with experiment require separate input')
Path('nocl_fixed_angle.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez('nocl_fixed_angle.npz',photons_eV=photons_eV,initial_energy_hartree=e0,
    fragment_levels_cm=(energies-energies[0])*cm,
    **{f'density_{k}':v for k,v in spectra.items()},**{f'partial_{k}':v for k,v in partials.items()})
print(json.dumps(report,indent=2),flush=True)
