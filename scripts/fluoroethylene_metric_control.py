"""Registered Eckart AD metric jets for an unbiased quadrature reference."""
from pathlib import Path
import hashlib
import inspect
import json
import numpy as np
from fluoroethylene_field import BOHR,SparsePolynomial
from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2,cartesian_internal_rotation_metric_grid
from matrix_dvr.eckart_jet import local_eckart_rotation_torch


class MetricPolynomial(SparsePolynomial):
    def __call__(self,q):
        q=np.atleast_2d(q);values=np.ones((len(q),len(self.powers)))
        for i in range(12):values*=q[:,i,None]**self.powers[None,:,i]
        return np.tensordot(values,self.coefficients,axes=(1,0))


def metric_control(campaign,field):
    root=Path(campaign);geometry=field.geometry;chart=field.chart
    owners=[Path(__file__),Path(inspect.getfile(type(geometry))),Path(inspect.getfile(local_eckart_rotation_torch)),Path(inspect.getfile(cartesian_internal_rotation_metric_grid))]
    fingerprints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in owners}
    signature=hashlib.sha256((root/'reference.json').read_bytes()+chart.encode()+json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
    cache=root/f'metric_control_{chart}_{signature[:12]}.npz';receipt=cache.with_suffix('.json')
    if cache.exists():
        if json.loads(receipt.read_text())['source_sha256']!=signature:raise ValueError('metric control checkpoint differs; preserve before replacement')
        data=np.load(cache);return MetricPolynomial([data[f'G{i}'] for i in range(3)]),data['ell0'],data['ell1']
    import torch
    from torch.func import jacfwd
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    mass=torch.tensor(geometry.masses);origin=torch.tensor(geometry.origin)
    tangent=torch.tensor(geometry.tangent);fixed=torch.tensor(geometry.native_to_reference)
    chart0=torch.tensor(geometry.chart_origin);normal=torch.tensor(geometry.normal_chart)
    def embedding(q):
        if chart=='rectilinear':return origin+torch.einsum('aik,k->ai',tangent,q)
        u=chart0+normal@q
        s=torch.cat((torch.exp(u[:5]),2*torch.atan(torch.exp(u[5:9])),u[9:]))
        z=s[0]*0;c=torch.stack((z,z,s[0]))
        def vector(r,a,p,sign):return r*torch.stack((torch.sin(a)*torch.cos(p),torch.sin(a)*torch.sin(p),sign*torch.cos(a)))
        x=torch.stack((torch.stack((z,z,z)),c,c+vector(s[3],s[7],s[10],-1),
            vector(s[1],s[5],z,1),vector(s[2],s[6],torch.pi+s[9],1),
            c+vector(s[4],s[8],torch.pi+s[10]+s[11],-1)))
        x=x-(mass[:,None]*x).sum(0)/mass.sum();x=x@fixed
        return x@local_eckart_rotation_torch(x,origin,mass)
    def metric(q):
        x=embedding(q)*BOHR;j=jacfwd(embedding)(q)*BOHR
        rotation=torch.linalg.cross(torch.eye(3)[:,None,:],x[None,:,:],dim=-1).permute(1,2,0)
        full=torch.cat((j,rotation),dim=2).reshape(18,15)
        cov=full.T@(torch.repeat_interleave(mass,3)[:,None]*full)
        result=KINETIC_CM_AMU_ANGSTROM2*torch.linalg.inv(cov)
        return .5*(result+result.T)
    zero=torch.zeros(12);point=metric(zero).detach().numpy()
    full_first=jacfwd(metric)(zero).detach().numpy()
    full_second=jacfwd(jacfwd(metric))(zero).detach().numpy()
    first=full_first[:12,:12];second=full_second[:12,:12]
    inverse0=np.linalg.inv(point)
    ell_ad=-.5*np.einsum('ab,bai->i',inverse0,full_first)
    ell1=.5*np.einsum('ab,bcj,cd,dai->ij',inverse0,full_first,inverse0,full_first,optimize=True)
    ell1-=.5*np.einsum('ab,baij->ij',inverse0,full_second)
    ell1=.5*(ell1+ell1.T)
    # The registered local rotation is differentiated only at its contracted
    # origin. Independent displaced values come from the value-only owner.
    error=float(np.max(abs(point-field(np.zeros((1,12))).metric_cm[0])))
    h=.001;eye=np.eye(12);center=field(np.zeros((1,12))).metric_cm[0,:12,:12]
    finite_error=0.
    density_error=float(np.max(abs(ell_ad-field(np.zeros((1,12))).log_density_gradient[0])))
    for k in range(12):
        pair=field(np.array([h*eye[k],-h*eye[k]])).metric_cm[:,:12,:12]
        finite_error=max(finite_error,float(np.max(abs((pair[0]-pair[1])/(2*h)-first[:,:,k]))))
        finite_error=max(finite_error,float(np.max(abs((pair[0]+pair[1]-2*center)/h**2-second[:,:,k,k]))))
        ell_pair=field(np.array([h*eye[k],-h*eye[k]])).log_density_gradient
        density_error=max(density_error,float(np.max(abs((ell_pair[0]-ell_pair[1])/(2*h)-ell1[:,k]))))
        for l in range(k):
            points=h*np.array([eye[k]+eye[l],eye[k]-eye[l],-eye[k]+eye[l],-eye[k]-eye[l]])
            values=field(points).metric_cm[:,:12,:12]
            finite=(values[0]-values[1]-values[2]+values[3])/(4*h**2)
            finite_error=max(finite_error,float(np.max(abs(finite-second[:,:,k,l]))))
    if error>1e-7 or finite_error>1e-3 or density_error>1e-6:
        raise ValueError(('metric/density control jet qualification failed',error,finite_error,density_error))
    arrays=[point[:12,:12],first,second]
    for value in arrays:value[abs(value)<1e-10]=0.
    ell=field(np.zeros((1,12))).log_density_gradient[0]
    np.savez_compressed(cache,**{f'G{i}':v for i,v in enumerate(arrays)},ell0=ell,ell1=ell1)
    receipt.write_text(json.dumps(dict(source_sha256=signature,implementation_sha256=fingerprints,
        registered_eckart_owner='matrix_dvr.eckart_jet.local_eckart_rotation_torch',
        maximum_independent_metric_value_error_cm=error,maximum_finite_jet_error_cm=finite_error,
        maximum_density_gradient_jet_error=density_error,
        coefficient_threshold_cm=1e-10,scope='reference/control only; actual full metric and density gradient remain unchanged',passed=True),indent=2)+'\n')
    return MetricPolynomial(arrays),ell,ell1
