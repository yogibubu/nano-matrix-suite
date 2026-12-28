"""Three-coordinate model: two resident Morse-DVR/VCI modes plus radial continuum.

A numerical model qualification, not a molecular or experimental prediction.
The complete 6x6 modal product is the reference; reduced states use the same
Hamiltonian and source through the resident contraction owner.
"""
from pathlib import Path
from itertools import product
import time,json,socket
import numpy as np
from scipy.constants import physical_constants
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import coupled_nuclear_radial_model
from matrix_pdvci.basis import contracted_dvr_mode
from matrix_pdvci.operators import ProductOperator,ProductTerm
from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian,solve_sparse_banded_variational
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
from matrix_trinity.dissociation_channels import contracted_dissociation_channels

start=time.perf_counter();cm=physical_constants['hartree-inverse meter relationship'][0]/100
radial=FiniteElementDVR(np.linspace(0,8,13),order=8)
r=radial.nodes[:-1];kinetic=radial.kinetic()[:-1,:-1]
modes=[]
for index,(depth,alpha,mass,center) in enumerate([(.06,1.1,1000.,2.3),(.045,.95,1250.,2.5)]):
    q=r-center;potential=depth*(1-np.exp(-alpha*q))**2
    modes.append(contracted_dvr_mode(q,kinetic/mass*cm,potential*cm,
        label=f'internal_Morse_{index+1}',active_size=6,virtual_size=6))
modes=tuple(modes);basis=np.array(list(product(range(6),repeat=2)))
terms=(ProductTerm(1.,((0,'h1d_cm'),)),ProductTerm(1.,((1,'h1d_cm'),)),
       ProductTerm(.001*cm,((0,'q'),(1,'q'))))
operator=ProductOperator(modes,terms)
h=operator.sparse_matrix(map(tuple,basis))
wrapper=SparseVibrationalHamiltonian(basis,np.array([1500.,1200.]),h,
    dict(maximum_total_quanta=10,maximum_harmonic_energy_cm=None))
states=solve_sparse_banded_variational(wrapper,level_count=36,workers=1)
hinf=h.toarray()/cm
coupling=ProductOperator(modes,(ProductTerm(1.,((0,'q'),)),
    ProductTerm(.7,((1,'q'),)),ProductTerm(.3,((0,'q'),(1,'q'))))).matrix(map(tuple,basis)).real
source_internal=states.eigenvectors[:,0].real + .3*coupling@states.eigenvectors[:,0].real
source_internal/=np.linalg.norm(source_internal)
identity=np.eye(36)
def full_hamiltonian(x):
    return hinf+.008*np.exp(-((x-3.5)/1.3)**2)*(identity+.5*coupling)
def full_source(x):
    f=np.exp(-.5*((x-3.)/.5)**2)-np.exp(-.5*((x+3.)/.5)**2)
    return (f*source_internal)[:,None]
energies=states.energies_cm[0]/cm+np.linspace(.001,.08,81)
records=[];spectra={};partials={}
for retained in [4,8,12,20,36]:
    prep=time.perf_counter()
    ceiling=states.energies_cm[-1]+1 if retained==36 else .5*sum(states.energies_cm[retained-1:retained+1])
    contraction=ContractedModeProduct(states.energies_cm,states.eigenvectors.real,np.array([0.]),float(ceiling))
    channels=contracted_dissociation_channels(contraction,full_hamiltonian,full_source,
        asymptotic_hamiltonian=hinf,coordinate_id='controlled-two-Morse-flat-measure-v1')
    model=coupled_nuclear_radial_model(np.linspace(0,24,25),channels.potential_matrix,channels.source,
        reduced_mass=1.,thresholds=channels.thresholds,order=6,storage='sparse')
    backend=model.outgoing(method='sparse',radial_ordering=True,permutation='NATURAL');preparation=time.perf_counter()-prep
    scan=time.perf_counter();values=[];resolved=np.zeros((len(energies),retained));flux=[]
    for i,e in enumerate(energies):
        opened,amplitudes=backend.evaluate_amplitudes(e)
        resolved[i,opened]=abs(amplitudes[0])**2
        values.append(sum(resolved[i]))
        if i%20==0:
            result=backend.evaluate(e)
            assert np.max(abs(result.amplitudes-amplitudes))<1e-8
            flux.append(np.max(abs(result.scattering.conj().T@result.scattering-np.eye(len(result.open_channels)))))
    elapsed=time.perf_counter()-scan
    spectra[retained]=np.array(values);partials[retained]=resolved
    records.append(dict(retained_states=retained,radial_functions=model.operators.basis.size,
        total_dimension=model.operators.hamiltonian.shape[0],matrix_nnz=model.operators.hamiltonian.nnz,
        preparation_seconds=preparation,scan_seconds=elapsed,maximum_flux_error=float(max(flux))))
    np.savez(f'internal_states_{retained}.npz',energies_hartree=energies,density=spectra[retained],partial=resolved)
    Path('internal_progress.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records[-1]),flush=True)
reference=spectra[36];peak=max(reference)
for record in records:
    k=record['retained_states']
    record['peak_normalized_profile_difference']=float(max(abs(spectra[k]-reference))/peak)
    record['integrated_strength_relative_difference']=float(abs(np.trapezoid(spectra[k]-reference,x=energies))/np.trapezoid(reference,x=energies))
    record['lowest_four_channel_profile_difference']=float(np.max(abs(partials[k][:,:4]-partials[36][:,:4]))/peak)
    assert record['maximum_flux_error']<1e-8
# One small dense/sparse equivalence check, with identical resident quadrature.
small=4
ceiling=.5*sum(states.energies_cm[small-1:small+1])
c=ContractedModeProduct(states.energies_cm,states.eigenvectors.real,np.array([0.]),float(ceiling))
channels=contracted_dissociation_channels(c,full_hamiltonian,full_source,
    asymptotic_hamiltonian=hinf,coordinate_id='controlled-two-Morse-flat-measure-v1')
a=coupled_nuclear_radial_model(np.linspace(0,24,25),channels.potential_matrix,channels.source,
    reduced_mass=1.,thresholds=channels.thresholds,order=6).outgoing()
b=coupled_nuclear_radial_model(np.linspace(0,24,25),channels.potential_matrix,channels.source,
    reduced_mass=1.,thresholds=channels.thresholds,order=6,storage='sparse').outgoing(method='sparse')
difference=max(float(np.max(abs(a.evaluate(e).amplitudes-b.evaluate(e).amplitudes))) for e in energies[::20])
assert difference<1e-8,difference
report=dict(status='passed_numerical_model',molecular_prediction=False,host=socket.gethostname(),numerical_threads=1,
    degrees_of_freedom=3,internal_modes='two Morse DVR modes with mixed coupling, six modals each',
    internal_owners=['matrix_pdvci.basis.contracted_dvr_mode','matrix_trinity.vibronic_sparse.solve_sparse_banded_variational',
                    'matrix_trinity.vibronic_contracted_basis.ContractedModeProduct'],
    bare_internal_dimension=36,records=records,dense_sparse_amplitude_difference=difference,
    elapsed_seconds=time.perf_counter()-start)
Path('internal_contraction_optimized.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez('internal_contraction_optimized.npz',energies_hartree=energies,internal_energies_cm=states.energies_cm,
    **{f'density_{k}':v for k,v in spectra.items()},**{f'partial_{k}':v for k,v in partials.items()})
print(json.dumps(report,indent=2),flush=True)
