"""Matched TI/TD spectra with two coupled internal fragment channels."""
from pathlib import Path
import time,socket,json
import numpy as np
from matrix_sparks.nuclear_continuum import (coupled_nuclear_radial_model,
    coupled_nuclear_source_correlation,nuclear_density_from_correlation)

start=time.perf_counter()
thresholds=np.array([0.,.15])
def potential(r):
    v=np.broadcast_to(np.diag(thresholds),(len(r),2,2)).copy()
    v[:,0,1]=v[:,1,0]=.025*np.exp(-((r-3)/.8)**2)
    return v
def source(r):
    s=.65;center=3.
    norm=np.sqrt(np.sqrt(np.pi)*s*(1-np.exp(-center**2/s**2)))
    f=(np.exp(-.5*((r-center)/s)**2)-np.exp(-.5*((r+center)/s)**2))/norm
    return f[:,None,None]*np.array([.8,.6])[None,:,None]
model=coupled_nuclear_radial_model(np.linspace(0,200,201),potential,source,
    reduced_mass=1.,thresholds=thresholds,order=8,storage='sparse')
solver=model.outgoing(method='sparse',radial_ordering=True,permutation='NATURAL')
energies=np.linspace(.025,4.,100)
ti=[]
for e in energies:ti.append(np.sum(abs(solver.evaluate(e).amplitudes[0])**2))
ti=np.array(ti)
times=np.linspace(0,1280,12801)
td=coupled_nuclear_source_correlation(model,times,absorber_start=20.,absorber_strength=.4)
density=nuclear_density_from_correlation(times,td['correlation'],energies)[:,0]
error=float(np.max(abs(density-ti))/np.max(ti))
report=dict(status='passed' if error<.01 else 'needs_longer_propagation_or_absorber_control',
    host=socket.gethostname(),peak_normalized_ti_td_difference=error,
    initial_norm=td['source_norms'].tolist(),remaining_norm=td['final_norms'].tolist(),
    absorbed_wavepacket_weights=td['absorbed_wavepacket_weights'][:,0].tolist(),
    norm_balance_error=td['norm_balance_error'].tolist(),
    interpretation=td['interpretation'],domain_radius_bohr=200.,duration_au=1280.,
    absorber_start_bohr=20.,absorber_strength_hartree=.4,elapsed_seconds=time.perf_counter()-start)
Path('coupled_td.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez('coupled_td.npz',energies_hartree=energies,ti_density=ti,td_density=density,
    times_au=times,correlation=td['correlation'],norms=td['propagated_norms'])
print(json.dumps(report,indent=2),flush=True)
assert error<.01,error
assert max(abs(td['norm_balance_error']))<1e-5
