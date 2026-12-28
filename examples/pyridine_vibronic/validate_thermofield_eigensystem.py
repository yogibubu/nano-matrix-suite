import json,time
from pathlib import Path
import matrix_trinity
root=Path('/local/scratch/home/enzo/pyridine-mc-nac-20261225')
matrix_trinity.__path__.insert(0,str(root/'thermofield_overlay/matrix_trinity'))
import numpy as np
from scipy.linalg import eigh
from matrix_trinity.thermofield_lvc import weighted_thermofield_hamiltonian,gaussian_lanczos_profile
from numba import set_num_threads
set_num_threads(4)
p=dict(np.load(root/'thermofield_300K/common_parameters.npz'));grid=p['grid_cm'][::4]
h,info=weighted_thermofield_hamiltonian(p['frequencies_cm'],p['origins_cm'],p['gradients_cm'],p['weights'],4)
val,vectors=eigh(h.toarray());n=info['nuclear_states'];sources=p['electronic_sources']
weights=np.sum(abs(vectors[np.arange(3)*n].T@sources)**2,axis=1)
exact=np.exp(-.5*((grid[:,None]-val)/50)**2)@weights/(np.sqrt(2*np.pi)*50)
profile,checks=gaussian_lanczos_profile(h,sources,grid,checkpoint_steps=64,maximum_steps=1024)
error=float(np.trapz(abs(profile-exact),grid)/sum(weights))
assert error<1e-8
report=dict(status='PASS',scope='Actual molecular thermofield Hamiltonian in a small complete weighted space; independent full eigensystem versus stationary Lanczos. Not a molecular basis-convergence test.',basis=info,relative_L1_error=error,maximum_density_error_per_cm=float(np.max(abs(profile-exact))))
(root/'thermofield_300K/independent_eigensystem_check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
