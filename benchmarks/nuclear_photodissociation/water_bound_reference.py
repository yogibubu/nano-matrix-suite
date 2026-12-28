"""Finite ground-state reconstruction on the supplied water matrix (no QM)."""
import argparse,json,time,socket
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.sparse.linalg import eigsh
from matrix_dvr.jacobi_bend import legendre_bend_dvr,jacobi_product_operator
from qualify_water_reference import WaterReference

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--sizes',type=int,nargs=3,default=[48,32,20])
p.add_argument('--box-r',type=float,nargs=2,default=[1.2,3.4])
a=p.parse_args();start=time.perf_counter();nR,nr,nt=a.sizes
if min(a.sizes)<4:p.error('At least four functions per coordinate required')

def sine(n,lo,hi,mass):
    x=lo+(hi-lo)*np.arange(1,n+1)/(n+1)
    U=np.sqrt(2/(n+1))*np.sin(np.pi*np.arange(1,n+1)[:,None]*np.arange(1,n+1)[None,:]/(n+1))
    kinetic=(U*((np.pi*np.arange(1,n+1)/(hi-lo))**2/(2*mass))[None,:])@U.T
    return x,kinetic

amu=physical_constants['atomic mass constant'][0]/physical_constants['electron mass'][0]
mH,mO=1.00782503223,15.99491461957
muR=mH*(mO+mH)/(mO+2*mH)*amu;mur=mH*mO/(mH+mO)*amu
R,tr=sine(nR,.6,4.,muR);r,tf=sine(nr,*a.box_r,mur);bend=legendre_bend_dvr(nt)
rg=r[None,:,None];sep=R[:,None,None];c=bend.cosines[None,None,:]
ra=rg*mH/(mH+mO)
r2=np.sqrt(sep**2+ra**2+2*sep*ra*c)
cosine=(ra**2+r2**2-sep**2)/(2*ra*r2)
model=WaterReference('..')
v=np.linalg.eigvalsh(model.matrix(rg,r2,cosine))[...,0]/27.21138
h=jacobi_product_operator(R,r,bend,tr,tf,v,separation_mass=muR,fragment_mass=mur)
q=np.exp(-((rg-1.81)/.15)**2-((r2-1.81)/.15)**2-((cosine+.25)/.15)**2)
q*=np.sqrt(bend.weights)[None,None,:]
q=q.ravel();q/=np.linalg.norm(q)
e,u=eigsh(h,k=1,which='SA',v0=q,tol=2e-8,maxiter=1500)
psi=u[:,0].reshape(nR,nr,nt);prob=psi**2
residual=float(np.linalg.norm(h@psi.ravel()-e[0]*psi.ravel()))
report=dict(host=socket.gethostname(),sizes=a.sizes,energy_hartree=float(e[0]),energy_eV=float(e[0]*27.21138),
 residual_hartree=residual,norm=float(prob.sum()),elapsed_seconds=time.perf_counter()-start,
 box_R_bohr=[.6,4.],box_r_bohr=a.box_r,
 probability_R_edge_two_layers=float(prob[:2].sum()+prob[-2:].sum()),
 probability_r_edge_two_layers=float(prob[:,:2].sum()+prob[:,-2:].sum()),
mean_r_bohr=float(np.sum(prob*rg)),
 original_source_grid_reused=False,production_converged=False,
 note='Recomputed H2O scalar ground state; not the archived HOD packet or a photon J=1 calculation')
Path('bound.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez('bound.npz',energy=e[0],packet=psi,separation=R,fragment=r,cosines=bend.cosines,weights=bend.weights)
print(json.dumps(report,indent=2))
