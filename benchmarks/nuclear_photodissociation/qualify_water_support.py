"""Inspect supplied water support and general tensor operators remotely."""
import json,struct
from pathlib import Path
import numpy as np
from matrix_dvr.jacobi_bend import legendre_bend_dvr,jacobi_product_operator
from matrix_architect.dense_operator_network import DenseOperatorNetwork
from qualify_water_reference import WaterReference

model=WaterReference('.')
r1=np.linspace(1.21,3.5,18)[:,None,None];r2=np.linspace(1.21,14,32)[None,:,None];c=np.linspace(-1,1,17)[None,None,:]
h=model.matrix(r1,r2,c);e=np.linalg.eigvalsh(h)
minimum=np.unravel_index(np.argmin(e[...,0]),e.shape[:-1])
# Check a complete tensor against an explicit Kronecker construction.
R=np.array([1.,2.,3.]);r=np.array([1.3,1.8]);bend=legendre_bend_dvr(4)
tr=np.array([[2.,-.4,0],[-.4,1.,-.2],[0,-.2,2.]])
tf=np.array([[1.,-.3],[-.3,2.]])
v=np.arange(24).reshape(3,2,4)*.01
op=jacobi_product_operator(R,r,bend,tr,tf,v,separation_mass=10.,fragment_mass=5.)
angular_coefficient=1/(20*R[:,None]**2)+1/(10*r[None,:]**2)
explicit=np.kron(tr,np.eye(8))+np.kron(np.eye(3),np.kron(tf,np.eye(4)))+np.diag(v.ravel())
explicit+=np.kron(np.diag(angular_coefficient.ravel()),bend.angular_momentum_squared)
x=np.arange(24)*(.02+.01j)
operator_error=float(np.max(abs(op@x-explicit@x)))
# Independent architecture/activation and rejection checks for the general reader.
n=DenseOperatorNetwork((np.eye(2),),(np.array([1.,-1.]),),('linear',),'manual')
assert np.allclose(n(np.zeros((3,2))),[[1.,-1.]]*3)
rejections=0
for values in [np.array([np.nan,0.]),np.zeros(3)]:
 try:n(values)
 except ValueError:rejections+=1
raw=Path('wvfground.dat').read_bytes();marker=struct.unpack('<i',raw[:4])[0];header=struct.unpack('<5i',raw[4:24])
assert marker==20 and struct.unpack('<i',raw[24:28])[0]==20
radial_support=[]
for bond in [1.8,2.1,2.5]:
 values=model.matrix(bond,np.array([8.,10.,12.,14.,16.,18.]),-.25)
 eig=np.linalg.eigvalsh(values)
 radial_support.append(dict(fragment_bond_bohr=bond,radii_bohr=[8,10,12,14,16,18],eigenvalues_eV=eig.tolist()))
report=dict(finite_sample_count=int(np.prod(e.shape[:-1])),finite=bool(np.all(np.isfinite(e))),
 minimum_lowest_eigenvalue_eV=float(e[...,0][minimum]),minimum_bonds_bohr=[float(r1[minimum[0],0,0]),float(r2[0,minimum[1],0])],
 minimum_cosine=float(c[0,0,minimum[2]]),hermiticity_error=float(np.max(abs(h-h.swapaxes(-1,-2)))),
 tensor_dense_operator_error=operator_error,general_input_rejections=rejections,
 original_initial_header=dict(J=header[0],parity=header[1],nr1=header[2],nr2=header[3],ntheta=header[4]),
 initial_radial_endpoints_in_header=False,asymptotic_samples=radial_support,
 frozen_provider_restrictions='Lower wall below 1.2 bohr or HH below 0.5 bohr; shorter OH capped at 3.6 bohr; longer capped at 16 bohr; dipole OH capped at provider float32 2.1 bohr',
 physical_production_accepted=False)
assert operator_error<1e-12 and rejections==2 and report['finite']
Path('water_support_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
