import json
from pathlib import Path
import matrix_trinity
root=Path('/local/scratch/home/enzo/pyridine-mc-nac-20261225')
matrix_trinity.__path__.insert(0,str(root/'thermofield_overlay/matrix_trinity'))
import numpy as np
from matrix_trinity.thermofield_lvc import analytic_harmonic_fc_profile
p=dict(np.load(root/'projected_A2/pyridine_A2_LVC.npz'));g=np.diagonal(p['linear_couplings_cm'],axis1=1,axis2=2);mu=p['transition_dipoles_H20_au'];reports={}
for state,idx,file in [('B1',0,'npi_VG_full27.csv'),('B2',2,'pipi_VG_full27.csv')]:
 old=np.loadtxt(root/'MC_VG_control'/file,delimiter=',',skiprows=1)
 strength=np.zeros(3);strength[idx]=mu[idx]@mu[idx]
 profile=analytic_harmonic_fc_profile(p['frequencies_cm'],np.diag(p['electronic_origin_cm']),g,p['initial_gradient_cm'],strength,300,old[:,0],dt_fs=.25,nt=4097)
 error=float(np.trapz(abs(profile-old[:,1]),old[:,0])/strength[idx])
 reports[state]=dict(relative_L1_error=error,maximum_density_error_per_cm=float(np.max(abs(profile-old[:,1]))))
 assert error<1e-5,(state,error)
(root/'thermofield_300K/archived_VG_check.json').write_text(json.dumps(reports,indent=2)+'\n')
print(json.dumps(reports,indent=2))
