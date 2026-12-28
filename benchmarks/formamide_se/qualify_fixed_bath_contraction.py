"""Algebraic identity of fixed and variable paired bath contractions."""
import json,os
import numpy as np
from fit_three_hydrogen_surface import BASE,save
from matrix_trinity.adiabatic_coriolis import dress_lam_fixed_quadratic_bath_rotation as fixed,dress_lam_variable_quadratic_bath_rotation as variable
from matrix_dvr.coordinate_domains import TriangularGaussianDomain,physical_coordinate_momentum_actions
from matrix_rovib.lam_rotation import read_lam_rotation_surface,_apply_momentum


def main():
    if os.uname().nodename!='Mac.homenet.telecomitalia.it':raise RuntimeError('Remote qualification only')
    rng=np.random.default_rng(6728);ng,nr,dim,nb=45,7,3,2
    u=np.linalg.qr(rng.normal(size=(ng,nr)))[0];pu=1j*rng.normal(size=(ng,dim,nr));e=np.arange(nr)*1.7
    ga=np.diag([3.,4.,6.]);gb=np.array([[5.,.2],[.2,7.]]);hb=np.array([[14.,.3],[.3,18.]])
    a=rng.normal(size=(dim,nb,3))*.02;c=rng.normal(size=(ng,nb,3))*.03
    f=fixed(e,u,pu,ga,gb,hb,a,c)
    v=variable(e,u,pu,np.broadcast_to(ga,(ng,dim,dim)),np.broadcast_to(gb,(ng,nb,nb)),np.broadcast_to(hb,(ng,nb,nb)),
        np.zeros((ng,dim,nb,nb)),np.zeros((ng,dim,nb,nb)),np.broadcast_to(a,(ng,dim,nb,3)),np.zeros((ng,dim,dim,nb,3)),c)
    error=max(float(np.max(abs(f[k]-v[k]))) for k in ('paired_tensor_cm','direct_tensor_cm','virtual_tensor_cm'))
    surface=read_lam_rotation_surface(BASE/'adiabatic_3D/native/Sbig_k2/surface.npz')
    ng=int(np.prod(surface.grid_shape));u=rng.normal(size=(ng,3));u=np.linalg.qr(u)[0]
    J=np.broadcast_to(np.diag([2.,3.,4.]),surface.grid_shape+(3,3))
    p=physical_coordinate_momentum_actions(surface,J,u)
    constant_error=max(float(np.max(abs(p[:,i]-_apply_momentum(surface,i,u)/r))) for i,r in enumerate([2.,3.,4.]))
    t=np.stack(np.meshgrid(*surface.coordinates,indexing='ij'),axis=-1)
    _,J=TriangularGaussianDomain.from_dict(surface.metadata['domain']).evaluate(t)
    p=physical_coordinate_momentum_actions(surface,J,u)
    hermitian=max(float(np.max(abs(u.conj().T@p[:,i]-(u.conj().T@p[:,i]).conj().T))) for i in range(3))
    report=dict(fixed_variable_tensor_identity_max_cm=error,constant_map_momentum_identity_max=constant_error,
        mapped_projected_momentum_Hermiticity_max=hermitian,passed=bool(error<1e-10 and constant_error<1e-10 and hermitian<1e-10),new_QM_jobs=0)
    save(BASE/'adiabatic_3D/fixed_bath_qualification.json',report);print(json.dumps(report))
    if not report['passed']:raise ValueError('Fixed-bath or momentum qualification failed')


if __name__=='__main__':main()
