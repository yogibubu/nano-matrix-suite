"""Published CBE functional form plus a frozen-data C3v geometry function.

The source Fortran is already the published global fitted analytic PES.
Evaluating it on generated DVR nodes is not a new electronic calculation.
No locally rejected surrogate is used. The 30-point geometry fit is improved
without changing any source electronic points or any CBE fit parameter.
"""
import json,hashlib
import numpy as np
from hch4_primary_surface import (
    CM_KCAL as CM_KCAL,
    DIRECTORY as DIRECTORY,
    MASSES as MASSES,
    REPORT as REPORT,
    SOURCE,
    prepare_geometry,
)
from matrix_dvr.hermite_kernel import fit_hermite_kernel_residual,HermiteKernelResidual
from qualify_public_pes import Surface
from scipy.interpolate import PchipInterpolator, CubicHermiteSpline


class FragmentGeometry:
    """Shape-preserving C1 geometry with exactly constant fragment limits.

    The joins are geometric asymptotic constraints, not additional PES points.
    A C1 coordinate map suffices for the weak Laplace--Beltrami operator.
    """
    def __init__(self, q, values, left, right):
        self.q = np.r_[q[0]-1.5, q, q[-1]+1.5]
        self.values = np.vstack([left, values, right])
        slopes = PchipInterpolator(self.q, self.values).derivative()(self.q)
        slopes[[0, -1]] = 0.
        self.spline = CubicHermiteSpline(self.q, self.values, slopes)

    def parameters(self, q, derivative=False):
        x = np.asarray(q, float)
        inside = np.clip(x, self.q[0], self.q[-1])
        result = self.spline(inside, nu=int(derivative))
        if derivative:
            result = np.where(((x <= self.q[0]) | (x >= self.q[-1]))[..., None], 0., result)
        return result


def geometry_function():
    base,q,_,data,slopes=prepare_geometry(return_observations=True)
    model = FragmentGeometry(q, data, base.left, base.right)
    maximum = 0.
    for i in [3,7,11,16,20,25]:
        keep = np.arange(len(q)) != i
        held = FragmentGeometry(q[keep], data[keep], base.left, base.right)
        maximum = max(maximum, float(np.max(abs(held.parameters(q[i])-data[i]))))
    r = dict(source='same thirty frozen C3v geometries; shape-preserving C1 Hermite geometry',
        maximum_geometry_holdout_error_A=maximum,
        maximum_geometry_training_error_A=float(np.max(abs(model.parameters(q)-data))),
        exact_constant_fragment_limits=True, endpoint_derivatives_zero=True,
        geometry_anchor_domain_A=[float(model.q[0]),float(model.q[-1])],
        CBE_source_sha256=hashlib.sha256((SOURCE/'ch52008.f').read_bytes()).hexdigest(),
        CBE_parameters_refitted=False,new_electronic_points=0)
    (DIRECTORY/'published_geometry_shape_preserving.json').write_text(json.dumps(r,indent=2)+'\n')
    return model,r


def rejected_kernel_geometry_function():
    """Archived experiment: rejected for unphysical exterior geometry excursions."""
    base,q,_,data,slopes=prepare_geometry(return_observations=True)
    record=DIRECTORY/'published_geometry_fit.json'
    if record.exists():
        r=json.loads(record.read_text());base.coefficients[:]=0.;base.kernels=tuple(HermiteKernelResidual.from_dict(k) for k in r['kernels'])
        return base,r
    # Independent physical fragment switch: no held-out geometry enters a fitted baseline.
    base.coefficients[:]=0.
    observations=[np.vstack([data[:,i]-base.parameters(q)[:,i],slopes[:,i]-base.parameters(q,True)[:,i]]) for i in range(2)]
    groups=[[i] for i in [3,7,11,16,20,25]];candidates=[]
    for length in [.2,.35,.5,.8,1.2]:
        kernels=[];maximum=0.;training=0.
        for observed in observations:
            fit,control=fit_hermite_kernel_residual(q[:,None],[(0,),(1,)],observed,
                lengthscales=[length],ridge=1e-10,derivative_weights=[1.,.1],groups=groups)
            kernels.append(fit)
            maximum=max(maximum,float(np.nanmax(abs(control['leave_group_out_errors'][0]))))
            training=max(training,float(np.max(abs(control['training_errors'][0]))))
        candidates.append((maximum,training,length,kernels))
    maximum,training,length,kernels=min(candidates,key=lambda p:p[0])
    if maximum>.005:raise ValueError(f'frozen geometry hold-out error {maximum:g} A exceeds the 0.005 A screening bound; electronic energies are checked separately at 10 cm^-1')
    base.kernels=tuple(kernels)
    r=dict(source='same thirty frozen C3v geometries and kinematic derivatives',
        maximum_geometry_holdout_error_A=maximum,maximum_geometry_training_error_A=training,
        kernel_length_A=length,kernels=[k.to_dict() for k in kernels],
        CBE_source_sha256=hashlib.sha256((SOURCE/'ch52008.f').read_bytes()).hexdigest(),
        CBE_parameters_refitted=False,new_electronic_points=0)
    record.write_text(json.dumps(r,indent=2)+'\n')
    return base,r


def smoothstep(x):
    t=np.clip(x,0.,1.);return t*t*t*(10+t*(-15+6*t))


def smoothstep_derivative(x):
    t=np.clip(x,0.,1.);return np.where((x>0)&(x<1),30*t*t*(1-t)**2,0.)


class PublishedPrimary:
    """Two physical stretches with C3v spectator relaxation and native metric."""
    def __init__(self):
        self.geometry,self.geometry_control=geometry_function()
        if hashlib.sha256((SOURCE/'ch52008.f').read_bytes()).hexdigest()!=self.geometry_control['CBE_source_sha256']:
            raise ValueError('published CBE parameter/source fingerprint changed')
        self.pes=Surface('ch52008');self.calls=0
        ref=json.loads((REPORT/'public_pes_stationary_checks.json').read_text())['models']['H_CH4']
        self.reference_kcal=ref['reactant_energy_kcal']
        self.fleft=-.75;self.fright=(1+(MASSES[1:5].sum())/(MASSES[:5].sum()))/2
        self.mu_left=(MASSES[1:5].sum())*(MASSES[0]+MASSES[5])/MASSES.sum()
        self.mu_right=MASSES[-1]*MASSES[:5].sum()/MASSES.sum()

    def mixing(self,q):
        return self.fleft+(self.fright-self.fleft)*smoothstep((q+2)/4)

    def mixing_derivative(self,q):
        return (self.fright-self.fleft)*smoothstep_derivative((q+2)/4)/4

    def q_of(self,s,v):
        s,v=np.broadcast_arrays(s,v)
        lo=np.minimum(s-self.fright*v,s-self.fleft*v)
        hi=np.maximum(s-self.fright*v,s-self.fleft*v)
        for _ in range(48):
            q=(lo+hi)/2;value=q+self.mixing(q)*v-s
            lo=np.where(value<0,q,lo);hi=np.where(value>=0,q,hi)
        return (lo+hi)/2

    def old_v(self,q,v):
        # Coordinate change only: outside 24 A the Jacobi asymptotes are exact.
        # The same published potential is evaluated at the same physical bonds.
        old=np.sqrt(q*q+1.4**2);switch=smoothstep((abs(q)-16)/8)
        return v-switch*(old-abs(q))

    def xyz(self,s,v):
        s,v=np.broadcast_arrays(s,v);q=self.q_of(s,v);ov=self.old_v(q,v)
        parameters=self.geometry.parameters(q);u=np.sqrt(q*q+1.4**2)+ov+.7
        r1=(u-q)/2;r2=(u+q)/2;angles=np.arange(3)*2*np.pi/3
        xyz=np.zeros(s.shape+(6,3));xyz[...,0,2]=r1;xyz[...,5,2]=r1+r2
        xyz[...,2:5,0]=parameters[...,0,None]*np.cos(angles)
        xyz[...,2:5,1]=parameters[...,0,None]*np.sin(angles)
        xyz[...,2:5,2]=parameters[...,1,None]
        return xyz

    def potential(self,s,v):
        s,v=np.broadcast_arrays(s,v);xyz=self.xyz(s,v)
        energy=np.array([(self.pes(a)-self.reference_kcal)*CM_KCAL for a in xyz.reshape(-1,6,3)])
        self.calls+=len(energy)
        return energy.reshape(s.shape)

    def metric(self,s,v):
        s,v=np.broadcast_arrays(s,v);q=self.q_of(s,v)
        self.geometry.parameters(q);der=self.geometry.parameters(q,True)
        old=np.sqrt(q*q+1.4**2);a=q/old
        sw=smoothstep((abs(q)-16)/8);dsw=smoothstep_derivative((abs(q)-16)/8)*np.sign(q)/8
        dvold=-dsw*(old-abs(q))-sw*(a-np.sign(q))
        dh=a+dvold
        J=np.zeros(s.shape+(6,3,2));J[...,0,2,0]=(dh-1)/2;J[...,5,2,0]=dh
        J[...,0,2,1]=.5;J[...,5,2,1]=1.
        angles=np.arange(3)*2*np.pi/3
        J[...,2:5,0,0]=der[...,0,None]*np.cos(angles)
        J[...,2:5,1,0]=der[...,0,None]*np.sin(angles)
        J[...,2:5,2,0]=der[...,1,None]
        qs=1/(1+self.mixing_derivative(q)*v);qv=-self.mixing(q)*qs
        original=J[...,0].copy();J[...,0]=original*qs[...,None,None]
        J[...,1]+=original*qv[...,None,None]
        mean=np.einsum('...iaj,i->...aj',J,MASSES)/MASSES.sum()
        J-=mean[...,None,:,:]
        return np.einsum('...iaj,i,...iak->...jk',J,MASSES,J)
