"""Adaptive integration of the existing VRC geometric and kinetic measure.

The PES remains the supplied qualified conservative field. These proposals
change sampling coordinates and exactly reweight the flux, not its physics.
"""
import hashlib,json
import numpy as np
from scipy.constants import Boltzmann
from scipy.stats import qmc
from .adaptive_sampling import HistogramTransport,adaptive_integrate
from .vrc_tst import HARTREE_J


def canonical_flux_function(engine, facets, temperatures_kelvin):
    facets = tuple(facets)
    t = np.asarray(temperatures_kelvin, float)
    if not facets or t.ndim!=1 or not len(t) or np.any(t<=0):
        raise ValueError('nonempty surface and positive temperatures required')
    for f in facets:
        engine.a.validate_pivot(f.pivot_a_angstrom)
        engine.b.validate_pivot(f.pivot_b_angstrom)
    def evaluate(points):
        points = np.asarray(points, float)
        if points.ndim!=2 or points.shape[1]!=6 or np.any((points<0) | (points>=1)):
            raise ValueError('facet selector and five uniform pose coordinates required')
        owner = np.minimum((points[:,0]*len(facets)).astype(int), len(facets)-1)
        result = np.zeros((len(points),len(t)))
        for index,f in enumerate(facets):
            mask = np.flatnonzero(owner==index)
            if not len(mask):continue
            center,rotation,inverse_mass,exposed,radius,normal,ta,tb = engine.surface_geometry(
                facets,index,points[mask,1:],kinematics=True)
            active = np.flatnonzero(exposed)
            if not len(active):continue
            if engine.relaxation is None:
                xa = np.broadcast_to(engine.a.coordinates_angstrom,(len(active),*engine.a.coordinates_angstrom.shape))
                xb = np.einsum('nij,aj->nai',rotation[active],engine.b.coordinates_angstrom)+center[active,None]
                xyz = np.concatenate((xa,xb),axis=1)
                energy = np.concatenate([np.asarray(engine.energy(xyz[k:k+engine.batch_size]),float)
                                         for k in range(0,len(xyz),engine.batch_size)])
            else:
                energy,g,_,_ = engine.relaxed_samples(active,center,rotation,normal,ta,tb)
                inverse_mass[active] = g
            log_value = (-np.asarray(energy)[:,None]*HARTREE_J/(Boltzmann*t[None])
                +.5*np.log(Boltzmann*t[None]*inverse_mass[active,None]/(2*np.pi))
                +np.log(len(facets)*4*np.pi*(radius[active,None]*1e-10)**2*1e6))
            with np.errstate(over='raise',invalid='raise'):
                result[mask[active]] = np.exp(log_value)
        if engine.normalization is not None:
            result *= engine.normalization.canonical_factor(t)
        return result
    return evaluate


def adaptive_canonical_flux(engine,facets,temperatures_kelvin,**settings):
    function = canonical_flux_function(engine,facets,temperatures_kelvin)
    result = adaptive_integrate(function,6,**settings)
    result.update(potential_id=engine.potential_id,temperatures_kelvin=list(temperatures_kelvin),
                  scope='same positive VRC flux; normalized independent adaptive production',
                  surface_region=engine.surface_region)
    return result


class ResolvedTransportDesign:
    def __init__(self, models):
        self.models=tuple(models)
        self.identity=hashlib.sha256(json.dumps([m.to_dict() for m in models],sort_keys=True).encode()).hexdigest()
    def __call__(self,stream,facet,power):
        return self.models[facet].sample((int(stream)+104729*facet)%(2**32),power)


def prepare_resolved_design(engine,facets,energy_J_targets,*,seed=0,power=10,bins=8):
    """Prepare proposals for several representative E,J cells, never one temperature only."""
    from scipy.constants import hbar,h,c,atomic_mass
    from .vrc_resolved import _rotational_measure
    targets=np.asarray(energy_J_targets,float)
    if (targets.ndim!=2 or targets.shape[1]!=2 or not len(targets)
            or not np.all(np.isfinite(targets)) or np.any(targets<0)):
        raise ValueError('finite representative energy/cm-1 and angular-momentum targets required')
    cm=h*c*100
    ma,mb=engine.a.masses_amu.sum(),engine.b.masses_amu.sum()
    mu=atomic_mass*ma*mb/(ma+mb)
    ia=np.linalg.pinv(engine.a.inverse_inertia,rcond=1e-12,hermitian=True)
    ib=np.linalg.pinv(engine.b.inverse_inertia,rcond=1e-12,hermitian=True)
    da,_=_rotational_measure(engine.a);db,_=_rotational_measure(engine.b)
    exponent=(3+da+db-4)/2
    models=[]
    for index,f in enumerate(facets):
        u=qmc.Sobol(7,scramble=True,seed=(seed+104729*index)%(2**32)).random_base2(power)
        center,rot,g,exposed,radius,*_=engine.surface_geometry(facets,index,u[:,:5],kinematics=True)
        rr=center*1e-10
        locked=ia+np.einsum('nij,jk,nlk->nil',rot,ib,rot)+mu*(np.sum(rr*rr,axis=1)[:,None,None]*np.eye(3)-np.einsum('ni,nj->nij',rr,rr))
        z=2*u[:,5]-1;phi=2*np.pi*u[:,6]
        direction=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
        centrifugal=.5*hbar*hbar/cm*np.einsum('ni,nij,nj->n',direction,np.linalg.inv(locked),direction)
        xa=np.broadcast_to(engine.a.coordinates_angstrom,(len(u),*engine.a.coordinates_angstrom.shape))
        xb=np.einsum('nij,aj->nai',rot,engine.b.coordinates_angstrom)+center[:,None]
        xyz=np.concatenate((xa,xb),axis=1)
        potential=np.concatenate([np.asarray(engine.energy(xyz[k:k+engine.batch_size]),float) for k in range(0,len(xyz),engine.batch_size)])*HARTREE_J/cm
        density=(radius[:,None]**2*np.sqrt(g[:,None]/np.linalg.det(locked)[:,None])
                 *np.maximum(targets[None,:,0]-potential[:,None]-centrifugal[:,None]*targets[None,:,1]**2,0.)**exponent)
        density[~exposed]=0.
        scales=np.maximum(density.mean(0),np.finfo(float).tiny)
        score=np.sqrt(np.mean((density/scales)**2,axis=1))
        if score.sum()==0:
            score=np.ones(len(u))
        models.append(HistogramTransport.fit(u,score,bins=bins,depth=1))
    return ResolvedTransportDesign(models)
