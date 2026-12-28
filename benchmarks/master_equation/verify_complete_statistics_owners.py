import os
from pathlib import Path
import subprocess,sys,json
assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
root=Path(os.environ['MATRIX_ME_RUN_ROOT'])
for p in (root/'packages').glob('*/src'):sys.path.insert(0,str(p))
import matrix_rovib
matrix_rovib.__path__.insert(0,str(root/'packages/matrix-rovib/src/matrix_rovib'))
import numpy as np
from matrix_rovib.native_rotor import NativeRotorParameters,rotational_hamiltonian,rotational_energy_levels
from matrix_rovib.statistical_convolution import convolve_discrete_measure
error=0.;cases=0
for rep in ['Ir','IIr','IIIr','Il','IIl','IIIl']:
 for constants in [(17000.,6000.,4200.),(5000.,5000.,5000.),(8000.,3000.,3000.)]:
  for J in range(13):
   p=NativeRotorParameters(*constants,representation=rep);a=rotational_energy_levels(p,J);b=np.linalg.eigvalsh(rotational_hamiltonian(p,J));error=max(error,float(max(abs(a-b))));np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-7);cases+=1
for distortion in ('quartic_MHz','sextic_MHz','octic_MHz'):
 n={'quartic_MHz':5,'sextic_MHz':7,'octic_MHz':9}[distortion];p=NativeRotorParameters(17000.,6000.,4200.,**{distortion:(1e-8,)+(0.,)*(n-1)})
 np.testing.assert_array_equal(rotational_energy_levels(p,5),np.linalg.eigvalsh(rotational_hamiltonian(p,5)));cases+=1
rng=np.random.default_rng(20261101);maximum=0.;count=0
for n in [1,17,101]:
 for ns in [1,10,1000]:
  values=np.exp(np.linspace(-300,30,n));energies=rng.uniform(0,300,ns);weights=rng.uniform(.001,100,ns);step=2.5;lower=np.floor(energies/step).astype(int);frac=energies/step-lower;old=np.zeros(n+int(max(lower))+1)
  for i,f,w in zip(lower,frac,weights):
   old[i:i+n]+=w*(1-f)*values
   if f:old[i+1:i+1+n]+=w*f*values
  new=convolve_discrete_measure(values,step,energies,weights,algorithm='positive_direct');np.testing.assert_allclose(new,old,rtol=2e-14,atol=0);positive=old>0;maximum=max(maximum,float(max(abs(new[positive]/old[positive]-1))));np.testing.assert_array_equal(new[~positive],0);count+=1
report=dict(rotor_cases=cases,maximum_rigid_rotor_difference_MHz=error,positive_convolution_cases=count,maximum_relative_convolution_difference=maximum,exact_zeros_preserved=True)
(root/'molecular/output/master_equation/owner_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
