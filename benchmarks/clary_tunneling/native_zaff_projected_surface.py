"""Replay the same native observations with an orthogonal IRC weight label.

No reference PES or new observations. Old-model gradients at training knots
reproduce the frozen input gradients; four archived Hessians are transformed
with their nonstationary gradient terms. The source quartic anchors stay fixed.
"""
from functools import lru_cache
from types import SimpleNamespace
import json
import numpy as np
from scipy.interpolate import make_interp_spline
from qualify_irc_hessian_refinement import (ROOT,xyz,D,CM,ANG,PRIMITIVES,chart_observation)
from matrix_architect import (IRCZAFFBlend,IRCChartJet,IRCTransverseRefinedZAFF,
    ProtectedIRCCoefficientFunction)
from matrix_architect.irc_projection import ClosestIRCCoordinate
from matrix_chem.primitive_coordinates import primitive_b_matrix,eval_primitives
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
from bkmp3_collinear import metric,MASS_H


def bond_map(x):
    q=eval_primitives(PRIMITIVES,x)/ANG;b=primitive_b_matrix(PRIMITIVES,x);H=np.zeros((2,9,9))
    for k,p in enumerate(PRIMITIVES):
        item=SimpleNamespace(function='R',atoms=tuple(i+1 for i in p.atoms))
        for i,j,v in analytic_basic_primitive_second_derivative(item,x).entries:H[k,i,j]+=v*ANG
    return IRCChartJet(q,b,H)


class ProjectedReactionChart:
    def __init__(self,projection,trace,r0):
        self.projection,self.r0=projection,r0
        s=projection.positions;q=np.array([trace(v) for v in s])
        u=np.sum(r0*r0*(1/r0-1/q),axis=1)
        self.center=make_interp_spline(s,u,k=5)

    def bond_jet(self,q):
        s,g,H=self.projection.coordinate_jet(q);r0=self.r0
        u=float(np.sum(r0*r0*(1/r0-1/q)))
        ug=r0*r0/q**2;uH=np.diag(-2*r0*r0/q**3)
        return np.array([s,u-self.center(s)]),np.array([g,ug-self.center(s,1)*g]),np.array([
            H,uH-self.center(s,2)*np.outer(g,g)-self.center(s,1)*H])

    def __call__(self,x):
        c=bond_map(x);value,J,H=self.bond_jet(c.coordinates)
        return IRCChartJet(value,J@c.jacobian_per_bohr,
            np.einsum('ai,kab,bj->kij',c.jacobian_per_bohr,H,c.jacobian_per_bohr)
            +np.einsum('ki,ijl->kjl',J,c.hessians_per_bohr2))


def rebuild(raw,*,projection_labels=()):
    old=raw['model'];trace=raw['trace'];parents=old.parent.fields
    path=np.load(ROOT/'docs/reports/bkmp3_tunneling_20261024/path_fields.npz')['HHH_coords_bohr']
    ss=path[:,1]-path[:,0];np.argsort(ss)
    # A fixed finite geometric projection mesh; it acquires no PES data.
    mesh=np.unique(np.r_[np.linspace(ss.min(),ss.max(),65),0.,
        raw['coordinates'][:,1]-raw['coordinates'][:,0],np.asarray(projection_labels,float)])
    projection=ClosestIRCCoordinate(trace,mesh,bond_map,np.linalg.inv(metric([MASS_H]*3)))
    chart=ProjectedReactionChart(projection,trace,float(np.mean(trace(0.))))
    chart.center=old.chart.center  # same frozen on-path transverse origin
    baseline=IRCZAFFBlend(parents,old.parent.weights,projection)
    archive=json.loads((ROOT/'docs/reports/irc_zaff_hessian_refinement_20261025/qualification.json').read_text())
    s=np.array(archive['coefficient_positions']);np.array([trace(v) for v in s]);protected=s[[0,12,24]]
    @lru_cache(maxsize=8192)
    def coefficients(value):
        q=trace(value);_,J,H=chart.bond_jet(q);p=baseline(xyz(q))
        g,h=chart_observation(D.T@p.gradient_hartree_per_bohr,D.T@p.hessian_hartree_per_bohr2@D,J,H)
        w,wg,_=old.support.bond_jet(q);gz=np.linalg.solve(J.T,wg)
        frozen=old(xyz(q))
        gt,ht=chart_observation(D.T@frozen.gradient_hartree_per_bohr,
            D.T@frozen.hessian_hartree_per_bohr2@D,J,H)
        a=(gt[1]-g[1])/w
        b=(ht[1,1]-h[1,1]-2*gz[1]*a)/w
        return np.array([a]),np.array([[b]])
    kwargs=dict(protected_positions=protected,protection_radius=.1)
    result=IRCTransverseRefinedZAFF(baseline,chart,
        ProtectedIRCCoefficientFunction(lambda x:coefficients(x)[0],(1,),**kwargs),
        ProtectedIRCCoefficientFunction(lambda x:coefficients(x)[1],(1,1),**kwargs),old.support,transverse_radius=1.)
    return result,dict(coordinate='closest-point metric-normal IRC label',
        new_electronic_points=0,new_reference_Hessians=0,frozen_Hessians_reused=4,
        target_curve='reuse complete frozen resident gradient/Hessian curve in the new chart; no new Hessians',
        projection_metric='fixed reference H3 covariant bond metric')


def normal_slice_vpt2(field,q,B,*,radius=.4,return_field=False):
    """Freeze the IRC label, then transform that same slice into inverse R.

    A nonlinear primitive displacement must not move to a different IRC
    label. The metric-normal plane enforces this exactly. Its internal
    coordinate is the normalized inverse-distance transverse coordinate;
    kinetic derivatives and scalar are transformed with the potential.
    """
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    from matrix_gf.harmonic import HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,solve_sonic_vpt2
    q=np.array(q,float);shift=0.
    for _ in range(4):
        point=field(xyz(q));g=D.T@point.gradient_hartree_per_bohr;H=D.T@point.hessian_hartree_per_bohr2@D
        k=float(B@H@B)
        if k<=0:raise ValueError('unstable normal slice')
        step=float(-(g@B)/k)
        if abs(step)<1e-10:break
        if abs(shift+step)>.03:raise ValueError('normal relaxation exceeds declared 0.03 mass-weighted bohr tube')
        q+=B*step;shift+=step
    point=field(xyz(q));g=D.T@point.gradient_hartree_per_bohr;H=D.T@point.hessian_hartree_per_bohr2@D
    f2=float(B@H@B);w=np.sqrt(f2)*HESSIAN_EIGENVALUE_TO_CM
    length=radius*np.sqrt(kinetic_scale_cm()/w);nodes=np.linspace(-1.,1.,13)
    def residual(t):return field.energy(xyz(q+B*length*t))-point.energy_hartree-(g@B)*length*t-.5*f2*(length*t)**2
    y=np.array([residual(t) for t in nodes]);design=np.array([nodes**3,nodes**4]).T
    c=np.linalg.lstsq(design,y,rcond=None)[0];f3=6*c[0]/length**3;f4=24*c[1]/length**4
    # z=u(t)/u'(0); u(t)=sum [1/q_i-1/(q_i+B_i*t)].
    u1=np.sum(B/q**2);u2=-2*np.sum(B**2/q**3);u3=6*np.sum(B**3/q**4)
    if abs(u1)<1e-12:raise ValueError('singular inverse-distance transverse chart')
    a2=u2/u1;a3=u3/u1;t2=-a2;t3=3*a2*a2-a3
    C=f3+3*f2*t2;Q=f4+6*f3*t2+3*f2*t2*t2+4*f2*t3
    G1=-2*t2;G2=6*t2*t2-2*t3;U=kinetic_scale_cm()*(t3/4-5*t2*t2/8)
    source=SonicVPT2Input(np.array([[f2]]),np.full((1,)*3,C),np.full((1,)*4,Q),
        np.ones((1,1)),np.full((1,)*3,G1),np.full((1,)*4,G2),U,'complete')
    pt=solve_sonic_vpt2(source)
    cart=solve_sonic_vpt2(SonicVPT2Input(np.array([[f2]]),np.full((1,)*3,f3),np.full((1,)*4,f4),
        np.ones((1,1)),np.zeros((1,)*3),np.zeros((1,)*4),0.,'complete'))
    hold=np.linspace(-.94,.94,16);err=max(abs(np.array([residual(t) for t in hold])-c[0]*hold**3-c[1]*hold**4))*CM
    row=dict(zpe_cm=pt.zero_point_cm,frequency_cm=w,x_cm=pt.x_matrix_cm[0,0],fundamental_cm=pt.fundamentals_cm[0],
        holdout_error_cm=float(err),normal_shift=shift,relaxed_bonds_bohr=q,
        coordinate_zpe_difference_cm=float(pt.zero_point_cm-cart.zero_point_cm),
        scaled_f3_cm=f3*(kinetic_scale_cm()/w)**1.5*CM,scaled_f4_cm=f4*(kinetic_scale_cm()/w)**2*CM)

    return (row,source) if return_field else row


def native_mass_metric_irc(field,ts,masses,labels):
    """Integrate the fitted E/G surface only; sample fixed geometric labels."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    G=metric(masses);eg,U=np.linalg.eigh(G);root=(U*np.sqrt(eg))@U.T
    H=D.T@field(xyz(ts)).hessian_hartree_per_bohr2@D
    eig,V=np.linalg.eigh(root@H@root)
    if eig[0]>=0 or eig[1]<=0:raise ValueError('index-one native saddle required')
    t=root@V[:,0];t*=np.sign(t[1]-t[0]);limit=max(abs(np.array(labels)))
    branches={};eps=1e-5
    for sign in [-1,1]:
        evaluations=0
        def rhs(s,q):
            nonlocal evaluations
            evaluations+=1
            if evaluations>4000:raise RuntimeError('native IRC evaluation budget exceeded; no reintegrated-path claim')
            g=D.T@field(xyz(q)).gradient_hartree_per_bohr
            return -G@g/max(np.sqrt(g@G@g),1e-14)
        def endpoint(s,q):return sign*(q[1]-q[0])-limit
        endpoint.terminal=True;endpoint.direction=1
        sol=solve_ivp(rhs,(eps,12.),ts+sign*eps*t,rtol=2e-7,atol=2e-9,max_step=.04,
            events=endpoint,dense_output=True)
        if not sol.success or not len(sol.t_events[0]):raise ValueError('native IRC did not reach frozen channel boundary')
        branches[sign]=sol
    sgrid=[];points=[]
    for label in labels:
        if abs(label)<1e-13:sgrid.append(0.);points.append(ts);continue
        sign=1 if label>0 else -1;sol=branches[sign]
        f=lambda s:float(sol.sol(s)[1]-sol.sol(s)[0]-label)
        end=sol.t[-1]
        arc=end if abs(f(end))<1e-9 else brentq(f,eps,end,xtol=1e-11)
        sgrid.append(sign*arc);points.append(sol.sol(arc))
    order=np.argsort(sgrid)
    return np.array(sgrid)[order],np.array(points)[order],dict(
        path='mass-metric IRC reintegrated on native analytic fit',new_electronic_points=0,
        integration_rtol=2e-7,gradient_evaluations={str(sign):sol.nfev for sign,sol in branches.items()},
        mass_amu=np.array(masses).tolist())
