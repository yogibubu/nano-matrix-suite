"""Six-dimensional molecular test on the resident WHB2017/POTLIB H2CO PES.

No electronic jobs or PES refitting. All six valence coordinates participate
in the full metric and selected modal products. This archive supplies no DMS:
energies and kinetic/rotational operators are tested, not invented IR strengths.
"""
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import platform
import shutil
import subprocess
import time
import numpy as np
from scipy.optimize import minimize
from full_metric_benchmark_common import (require_compute_host, lobatto,
    cut_modals, product_configurations, sampled_product_rule)
from matrix_trinity import RovibPointField, ContractedProductRule, FullMetricWeakForm
from matrix_dvr.full_metric import cartesian_internal_rotation_metric_grid

BOHR=.529177210903; EH=219474.6313705
MASSES=np.array([12.,15.99491461957,1.00782504,1.00782504])


class Surface:
    def __init__(self, source, build):
        build.mkdir(parents=True,exist_ok=True); source=source.resolve(); build=build.resolve()
        link=build/'H2CO'
        if not link.exists():link.symlink_to(source,target_is_directory=True)
        wrapper=build/'batch_wrapper.f90'
        text='''subroutine matrix_h2co_batch(x,n,e) bind(C,name="matrix_h2co_batch")
use iso_c_binding
implicit none
integer(c_int),value::n
real(c_double),intent(in)::x(4,3,n)
real(c_double),intent(out)::e(n)
real(c_double)::xx(3,4)
logical,save::first=.true.
integer::i
character(len=1024)::path
path="'''+str(build)+'''"
if(first)then
call pes_init(path)
first=.false.
endif
do i=1,n
xx=transpose(x(:,:,i))
call getpot(xx,e(i),path)
enddo
end subroutine
'''
        library=build/('h2co_batch.dylib' if platform.system()=='Darwin' else 'h2co_batch.so')
        signature=hashlib.sha256(text.encode()+(source/'H2CO_PIP.f90').read_bytes()).hexdigest()
        marker=build/'build.sha256'
        if not library.exists() or not marker.exists() or marker.read_text().strip()!=signature:
            wrapper.write_text(text); compiler=shutil.which('gfortran')
            if not compiler:raise RuntimeError('gfortran is required for the archived analytic PES')
            subprocess.run([compiler,'-O2','-std=legacy','-fallow-argument-mismatch','-ffree-line-length-none',
                '-fdefault-real-8','-fdefault-double-8','-fPIC','-dynamiclib' if platform.system()=='Darwin' else '-shared',str(source/'H2CO_PIP.f90'),
                str(wrapper),'-o',str(library)],check=True,cwd=build)
            marker.write_text(signature+'\n')
        self.lib=ctypes.CDLL(str(library)); self.fn=self.lib.matrix_h2co_batch
        self.fn.argtypes=[np.ctypeslib.ndpointer(dtype=np.float64,flags='F_CONTIGUOUS'),ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]
        self.hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()}
    def __call__(self,x):
        x=np.asarray(x,float); scalar=x.ndim==2
        if scalar:x=x[None]
        values=np.empty(len(x)); xyz=np.asfortranarray(x.transpose(1,2,0))
        self.fn(xyz,len(x),values)
        return values[0] if scalar else values


def raw(s):
    s=np.atleast_2d(s);n=len(s);x=np.zeros((n,4,3));d=np.zeros((n,4,3,6))
    r,a,b,alpha,beta,tau=s.T;phi=np.pi+tau
    x[:,1,2]=r;d[:,1,2,0]=1
    x[:,2,0]=a*np.sin(alpha);x[:,2,2]=a*np.cos(alpha)
    d[:,2,0,1]=np.sin(alpha);d[:,2,2,1]=np.cos(alpha)
    d[:,2,0,3]=a*np.cos(alpha);d[:,2,2,3]=-a*np.sin(alpha)
    x[:,3,0]=b*np.sin(beta)*np.cos(phi);x[:,3,1]=b*np.sin(beta)*np.sin(phi);x[:,3,2]=b*np.cos(beta)
    d[:,3,0,2]=np.sin(beta)*np.cos(phi);d[:,3,1,2]=np.sin(beta)*np.sin(phi);d[:,3,2,2]=np.cos(beta)
    d[:,3,0,4]=b*np.cos(beta)*np.cos(phi);d[:,3,1,4]=b*np.cos(beta)*np.sin(phi);d[:,3,2,4]=-b*np.sin(beta)
    d[:,3,0,5]=-b*np.sin(beta)*np.sin(phi);d[:,3,1,5]=b*np.sin(beta)*np.cos(phi)
    x-=np.einsum('a,pai->pi',MASSES,x)[:,None,:]/MASSES.sum()
    d-=np.einsum('a,paik->pik',MASSES,d)[:,None,:,:]/MASSES.sum()
    return x,d


class MolecularField:
    def __init__(self,surface,reference):
        self.surface=surface;self.reference=np.asarray(reference);self.x0=raw(self.reference)[0][0]
        self.e0=float(surface(self.x0));self.coordinate_id='H2CO:WHB2017:all-six-valence:Eckart'
        moment=np.sum(MASSES[:,None]*self.x0*self.x0)*np.eye(3)-np.einsum('a,ai,aj->ij',MASSES,self.x0,self.x0)
        _,self.principal=np.linalg.eigh(moment);self.principal[:,0]*=np.linalg.det(self.principal)
    def embedded(self,s):
        x,d=raw(s);cov=np.einsum('a,pai,aj->pij',MASSES,x,self.x0)
        u,_,vt=np.linalg.svd(cov);sign=np.linalg.det(u@vt);u[:,:,2]*=sign[:,None]
        rotation=u@vt;y=x@rotation;d0=np.einsum('paik,pij->pajk',d,rotation)
        sym=np.einsum('a,pai,aj->pij',MASSES,y,self.x0)
        response=np.trace(sym,axis1=1,axis2=2)[:,None,None]*np.eye(3)-sym
        rhs=np.einsum('a,paki->pki',MASSES,np.cross(self.x0[None,:,None,:],d0.swapaxes(-1,-2)))
        omega=np.linalg.solve(response,rhs.swapaxes(1,2))
        dy=d0+np.cross(y[:,:,None,:],omega.swapaxes(1,2)[:,None,:,:]).swapaxes(-1,-2)
        return y@self.principal,np.einsum('paik,ij->pajk',dy,self.principal)
    def __call__(self,s):
        s=np.asarray(s);x,d=self.embedded(s)
        metric=cartesian_internal_rotation_metric_grid(x*BOHR,MASSES,d*BOHR)['kinetic_cm']
        ell=np.column_stack((2/s[:,0],2/s[:,1],2/s[:,2],1/np.tan(s[:,3]),1/np.tan(s[:,4]),np.zeros(len(s))))
        v=(self.surface(raw(s)[0])-self.e0)*EH
        return RovibPointField(metric,ell,v,None,self.coordinate_id,
            'WHB2017/POTLIB analytic PES; full six-coordinate metric; no dipole surface in source archive')


class NormalMolecularField:
    """Linear curvilinear-normal chart of the same exact molecular field."""
    def __init__(self,base,chart):
        self.base=base;self.transform=np.array(chart['transform']);self.inverse=np.linalg.inv(self.transform)
        self.coordinate_id=base.coordinate_id+':curvilinear-normal'
        self.cot=np.eye(9);self.cot[:6,:6]=self.inverse
    def __call__(self,q):
        s=self.base.reference+np.asarray(q)@self.transform.T
        if np.any(s[:,:3]<=0) or np.any(s[:,3:5]<=0) or np.any(s[:,3:5]>=np.pi):
            raise ValueError('normal-coordinate box leaves the regular valence chart')
        f=self.base(s)
        return RovibPointField(self.cot@f.metric_cm@self.cot.T,f.log_density_gradient@self.transform,
            f.potential_cm,None,self.coordinate_id,f.provenance+'; complete linear normal-coordinate pullback')


def normal_chart(base,output):
    path=output/'normal_chart.json'
    if path.exists():
        chart=json.loads(path.read_text())
        if not np.allclose(chart['reference_internal'],base.reference,rtol=0,atol=1e-12):
            raise ValueError('saved normal chart belongs to a different molecular reference')
        return chart
    s0=base.reference;eye=np.eye(6);step=.001
    fun=lambda s:(base.surface(raw(s)[0][0])-base.e0)*EH
    h=np.array([[(fun(s0+step*(i+j))-fun(s0+step*(i-j))-fun(s0+step*(-i+j))+fun(s0-step*(i+j)))/(4*step**2) for j in eye] for i in eye])
    g=base(s0[None]).metric_cm[0,:6,:6];e,u=np.linalg.eigh(g);sg=(u*np.sqrt(e))@u.T
    w2,u=np.linalg.eigh(sg@h@sg);w=np.sqrt(w2);transform=sg@u/np.sqrt(w)[None,:]
    chart=dict(reference_internal=s0.tolist(),frequencies_cm=w.tolist(),transform=transform.tolist(),hessian_cm=h.tolist())
    path.write_text(json.dumps(chart,indent=2)+'\n');return chart


def qualify(field):
    import torch
    from torch.func import jacfwd
    from matrix_dvr.eckart_jet import local_eckart_rotation_torch, audit_coordinate_jet
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    m=torch.tensor(MASSES);ref=torch.tensor(field.x0);principal=torch.tensor(field.principal)
    def embedded_torch(s):
        r,a,b,alpha,beta,tau=s.unbind();z=r*0;phi=np.pi+tau
        x=torch.stack((torch.stack((z,z,z)),torch.stack((z,z,r)),
            torch.stack((a*torch.sin(alpha),z,a*torch.cos(alpha))),
            torch.stack((b*torch.sin(beta)*torch.cos(phi),b*torch.sin(beta)*torch.sin(phi),b*torch.cos(beta)))))
        x=x-(x*m[:,None]).sum(0)/m.sum()
        return x@local_eckart_rotation_torch(x,ref,m)@principal
    origin=torch.tensor(field.reference);j=jacfwd(embedded_torch)(origin).detach().numpy()
    k=jacfwd(jacfwd(embedded_torch))(origin).detach().numpy()
    value=lambda q:field.embedded(field.reference+q)[0].reshape(-1)
    audit=audit_coordinate_jet(value,j.reshape(12,6),k.reshape(12,6,6),step=1e-4)
    if not audit['passed']:raise ValueError(audit)
    x,d=field.embedded(field.reference)
    derivative_error=float(np.max(abs(d[0]-j)))
    rng=np.random.default_rng(703);s=field.reference+rng.normal(size=(12,6))*.04
    x,d=field.embedded(s);native=cartesian_internal_rotation_metric_grid(x*BOHR,MASSES,d*BOHR)
    xr,dr=raw(s);unrot=cartesian_internal_rotation_metric_grid(xr*BOHR,MASSES,dr*BOHR)
    covariance_error=float(np.max(abs(native['kinetic_cm'][:,:6,:6]-unrot['kinetic_cm'][:,:6,:6])))
    rho=np.prod(s[:,:3]**2,axis=1)*np.sin(s[:,3])*np.sin(s[:,4])
    ratio=np.sqrt(np.linalg.det(native['covariant_metric']))/rho
    density_error=float(np.ptp(ratio)/np.mean(ratio))
    fd=np.stack([(field.embedded(s+np.eye(6)[i]*1e-5)[0]-field.embedded(s-np.eye(6)[i]*1e-5)[0])/2e-5 for i in range(6)],axis=-1)
    finite_error=float(np.max(abs(fd-d)))
    if derivative_error>1e-9 or finite_error>1e-8 or covariance_error>1e-8 or density_error>1e-10:
        raise ValueError((derivative_error,finite_error,covariance_error,density_error))
    return dict(eckart_jet_audit=audit,analytic_first_jet_vs_registered_owner=derivative_error,
        finite_geometry_derivative_error=finite_error,frame_metric_covariance_error_cm=covariance_error,
        physical_density_relative_error=density_error)


def setup(source,output):
    surface=Surface(source,output/'build')
    examples=[(np.array([[1.14626943182921,0,0],[-1.14353866375614,0,0],[2.25017740511851,1.76538615686980,0],[2.25017740511851,-1.76538615686980,0]]),-3.173133649170268e-6),
        (np.array([[.261091317271915,.157858655988450,1.30195681218194],[-.404360431386852,-.0853229826693148,-1.19800478856791],[.829929059653008,-2.09299597299202,1.69920448167626],[2.47879475109462,1.56753783705641,1.81182417225238]]),.118666057409911)]
    errors=[abs(surface(x)-e) for x,e in examples]
    if max(errors)>1e-10:raise ValueError(('POTLIB documented energies fail',errors))
    checkpoint=output/'reference.json'
    if checkpoint.exists():
        record=json.loads(checkpoint.read_text())
        if record['source_sha256']!=surface.hashes:raise ValueError('completed reference belongs to a different analytic PES')
        return surface,record
    def expand(z):return np.array([z[0],z[1],z[1],z[2],z[2],0.])
    def energy(z):return surface(raw(expand(z))[0][0])*EH
    def gradient(z):return np.array([(energy(z+np.eye(3)[i]*2e-5)-energy(z-np.eye(3)[i]*2e-5))/4e-5 for i in range(3)])
    opt=minimize(energy,[2.29,2.08,2.13],jac=gradient,method='BFGS',options=dict(gtol=2e-5,maxiter=200))
    s0=expand(opt.x);field=MolecularField(surface,s0);h=1e-3;eye=np.eye(6);hess=np.empty((6,6))
    fun=lambda s:(surface(raw(s)[0][0])-field.e0)*EH
    for i in range(6):
        for j in range(6):
            hess[i,j]=(fun(s0+h*(eye[i]+eye[j]))-fun(s0+h*(eye[i]-eye[j]))-fun(s0+h*(-eye[i]+eye[j]))+fun(s0-h*(eye[i]+eye[j])))/(4*h*h)
    g=field(s0[None]).metric_cm[0,:6,:6];ev,u=np.linalg.eigh(g);sg=(u*np.sqrt(ev))@u.T
    harmonic=np.sqrt(np.linalg.eigvalsh(sg@hess@sg))
    result=dict(host=require_compute_host(),reference_internal_bohr_radian=s0.tolist(),reference_energy_hartree=field.e0,
        symmetric_stationary_gradient_cm=gradient(opt.x).tolist(),harmonic_frequencies_cm=harmonic.tolist(),
        source='WHB2017/POTLIB H2CO; DOI 10.1098/rsta.2016.0194',source_sha256=surface.hashes,
        source_example_errors_hartree=errors,qualification=qualify(field),
        scope='six-coordinate molecular kinetic/PES test; no DMS or new revDSD/3F12- IR prediction')
    checkpoint.write_text(json.dumps(result,indent=2)+'\n');return surface,result


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--total',type=int,default=4);p.add_argument('--power',type=int,default=16)
    p.add_argument('--seed',type=int,default=701);p.add_argument('--iterative',action='store_true');p.add_argument('--setup-only',action='store_true')
    p.add_argument('--normal-chart',action='store_true')
    p.add_argument('--pair-reference',action='store_true')
    p.add_argument('--expanded-box',action='store_true');p.add_argument('--grid',type=int,default=22)
    a=p.parse_args();require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
    surface,record=setup(a.source,a.output)
    print('QUALIFIED',record['harmonic_frequencies_cm'],flush=True)
    if a.setup_only:return
    name=('normal_' if a.normal_chart else '')+('pairs_' if a.pair_reference else '')+('wide_' if a.expanded_box else '')+(f'g{a.grid}_' if a.grid!=22 else '')+f'h2co_N{a.total}_p{a.power}_s{a.seed}';dest=a.output/(name+'.json')
    if dest.exists():print('RESUME',name,flush=True);return
    s0=np.array(record['reference_internal_bohr_radian']);field=MolecularField(surface,s0)
    widths=np.array([.45,.65,.65,.60,.60,.8])
    if a.normal_chart:
        field=NormalMolecularField(field,normal_chart(field,a.output));s0=np.zeros(6);widths=np.full(6,3.5)
        if a.expanded_box:widths=np.array([4.,3.6,3.6,3.6,4.,4.])
    axes=[lobatto(a.grid,(s0[i]-widths[i],s0[i]+widths[i])) for i in range(6)]
    start=time.monotonic();blocks,reference,reference_matrix=cut_modals(axes,s0,field,10,pair_reference=a.pair_reference)
    rows=product_configurations([10]*6,a.total);reference_rows=product_configurations([10]*6,2)
    ids,prob=sampled_product_rule(blocks,reference_rows,a.power,a.seed)
    rule=ContractedProductRule(blocks,rows,field,coordinate_id=field.coordinate_id,indices=ids,probabilities=prob,
        batch_size=512,maximum_points=2**21,maximum_workspace_bytes=32*1024**3)
    producer=FullMetricWeakForm(rule,reference_hamiltonian=reference_matrix(rows),reference_field=reference)
    print('START',name,'basis',len(rows),'samples',len(ids),'full grid',rule.diagnostics['full_tensor_points'],flush=True)
    states=producer.solve(10,iterative=a.iterative)
    result=dict(host=require_compute_host(),molecule='H2CO',vibrational_modes=6,total_quanta=a.total,
        sample_power=a.power,seed=a.seed,basis_count=len(rows),samples=len(ids),
        unsampled_tensor_grid_points=rule.diagnostics['full_tensor_points'],all_modes_participate=True,
        origins_cm=states.energies_cm.tolist(),ground_rotational_tensor_cm=states.rotational_cm[:,:,0,0].real.tolist(),
        diagnostics=states.diagnostics,seconds=time.monotonic()-start,
        scope=record['scope'],dipole_surface_supplied=False)
    result['chart']='curvilinear-normal' if a.normal_chart else 'valence'
    result.update(pair_potential_control_variate=a.pair_reference,grid_points_per_axis=a.grid,coordinate_half_widths=widths.tolist())
    np.savez_compressed(dest.with_suffix('.npz'),energies=states.energies_cm,coefficients=states.coefficients,
        coriolis=states.coriolis_cm,rotational=states.rotational_cm,configurations=rows,indices=ids,probabilities=prob)
    dest.write_text(json.dumps(result,indent=2)+'\n');print('DONE',name,result['origins_cm'],result['seconds'],flush=True)

if __name__=='__main__':main()
