"""Compare transported optical amplitudes against the original reference."""
from pathlib import Path
import json
import numpy as np
from water_optical_reference import WaterOpticalReference
m=WaterOpticalReference('.')
r,R,c=np.loadtxt('reference_points.txt').T
h,d=m.jacobi_field_and_moments(r,R,c,first_mass=1.00782503223,center_mass=15.99491461957)
reference=np.loadtxt('fortran_optical.txt')
error=float(np.max(abs(d[...,1:3,:].reshape(len(r),4)-reference)))
report=dict(maximum_transported_dipole_difference=error,point_count=len(r),
 frame='Jacobi, components z then x',initial_J=0,final_J=1,final_parity=1,
 coherent_B_D_sources=True)
Path('optical_operator_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
assert error<1e-10
