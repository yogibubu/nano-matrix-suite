"""Check real coupled open/closed nuclear channels with resident solvers."""
from pathlib import Path
import json,socket,time
import numpy as np
from matrix_sparks.nuclear_continuum import coupled_nuclear_radial_model
from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct

start=time.perf_counter();records=[]
for mass in [1.,1836.15267343]:
    thresholds=np.array([0.,.4])/mass
    def potential(r):
        v=np.broadcast_to(np.diag(thresholds),(len(r),2,2)).copy()
        v[:,0,1]=v[:,1,0]=.08*np.exp(-((r-3)/.8)**2)/mass
        return v
    def source(r):
        x=np.exp(-((r-3)/.7)**2)-np.exp(-((r+3)/.7)**2)
        d=np.zeros((len(r),2,2));d[:,0,0]=x;d[:,1,1]=x
        return d
    model=coupled_nuclear_radial_model(np.linspace(0,24,25),potential,source,
        reduced_mass=mass,thresholds=thresholds,order=8)
    solvers={key:model.outgoing(method=key) for key in ['spectral','sparse']}
    for energy in [.08,.2,.4,.6,1.0]:
        a,b=[solver.evaluate(energy/mass) for solver in solvers.values()]
        unit=float(np.max(abs(a.scattering.conj().T@a.scattering-np.eye(len(a.open_channels)))))
        difference=float(np.max(abs(a.amplitudes-b.amplitudes))/max(1e-12,np.max(abs(a.amplitudes))))
        assert unit<1e-10,(mass,energy,unit)
        assert difference<1e-8,(mass,energy,difference)
        assert np.array_equal(a.open_channels,np.flatnonzero(energy/mass>thresholds))
        records.append(dict(mass=mass,scaled_energy=energy,open_channels=a.open_channels.tolist(),
            flux_unitarity_error=unit,solver_relative_amplitude_difference=difference))
# Reuse the existing internal-state contraction; no new internal eigensolver.
angle=.37
rotation=np.array([[np.cos(angle),-np.sin(angle),0.],
                   [np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
internal=ContractedModeProduct(np.array([0.,400.,2000.]),rotation,np.array([0.]),1000.)
assert internal.size==2
embedding=rotation[:,:2]
def contracted_potential(r):
    full=[]
    for matrix in potential(r):
        bare=embedding@matrix@embedding.T
        bare[2,2]=2./mass
        full.append(internal.project_matrix(bare))
    return np.array(full)
def contracted_source(r):
    return np.array([internal.project(embedding@d) for d in source(r)])
connected=coupled_nuclear_radial_model(np.linspace(0,24,25),contracted_potential,contracted_source,
    reduced_mass=mass,thresholds=thresholds,order=8).outgoing()
reference=model.outgoing()
connection=max(float(np.max(abs(connected.evaluate(e/mass).amplitudes-reference.evaluate(e/mass).amplitudes)))
               for e in [.2,.6,1.])
assert connection<1e-8,connection
report=dict(status='passed', internal_owner='matrix_trinity.vibronic_contracted_basis.ContractedModeProduct',
    contracted_internal_states=internal.size, internal_basis_rotation_amplitude_difference=connection,host=socket.gethostname(),cases=records,elapsed_seconds=time.perf_counter()-start,
    model='two coupled channels, explicit decaying closed-channel boundary; common radial reduced mass')
Path('channel_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
