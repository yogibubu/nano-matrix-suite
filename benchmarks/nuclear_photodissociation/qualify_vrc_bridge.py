"""Reused VRC projection versus independently assembled nuclear radial channels."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
from scipy.constants import physical_constants
from matrix_kinetics.vrc_quantum import VRCChannelSurface
from matrix_sparks.nuclear_continuum import coupled_nuclear_radial_model
from matrix_sparks.nuclear_vrc import nuclear_continuum_from_vrc

cm=physical_constants['hartree-inverse meter relationship'][0]/100
thresholds=np.array([0.,.01,.3]);ells=np.array([0,2,5]);mu=5.;origin=2.
w,_=np.linalg.qr(np.array([[1.,.3,.2],[.2,1.,.4],[.3,.1,1.]]))
binding=SimpleNamespace(coordinate_id='analytic-frozen-fragment-map',original_atom_order=lambda x:x[:,::-1])
def geometry(r):
    x=np.zeros((len(r),3,2,3));x[:,:,1,0]=r[:,None];x[:,:,1,1]=np.arange(3)
    return x
def energy(x):return (.002+.001*x[:,0,1])*np.exp(-((x[:,0,0]-5)/.7)**2)
def transverse(r):
    diagonal=thresholds[None,:]+ells*(ells+1)/(2*mu*r[:,None]**2)
    return (w.T@np.array([np.diag(d) for d in diagonal])@w)*cm
surface=VRCChannelSurface(binding,energy,geometry,w*np.sqrt(3),np.ones(3)/3,transverse,
    w.T@np.diag(thresholds)@w*cm,w.T@np.diag(thresholds)@w*cm,
    'analytic-fragment-interaction','separated-fragments','rotated-angular-functions','flat_measure_complete')
def physical_source(r):return np.exp(-((r-4)/.5)**2)[:,None,None]*np.array([1.,.2,.1])[None,:,None]
def original_source(r):return np.einsum('ij,rjs->ris',w.T,physical_source(r))
knots=np.linspace(0,18,19)
prepared=nuclear_continuum_from_vrc(surface,original_source,knots,
    reduced_mass=mu,angular_momenta=ells,radial_origin=origin,coordinate_unit='bohr',order=8)
def potential(x):
    r=x+origin;d=thresholds[None,:]+np.exp(-((r-5)/.7)**2)[:,None]*np.array([.002,.003,.004])[None,:]
    return np.array([np.diag(v) for v in d])
reference=coupled_nuclear_radial_model(knots,potential,lambda x:physical_source(x+origin),
    reduced_mass=mu,thresholds=thresholds,angular_momenta=ells,radial_origin=origin,order=8,storage='sparse')
a=prepared.model.outgoing(method='sparse',radial_ordering=True,permutation='NATURAL')
b=reference.outgoing(method='sparse',radial_ordering=True,permutation='NATURAL')
errors=[]
for e in [.05,.2,.5]:
    x=a.evaluate(e);y=b.evaluate(e);errors.append(float(np.max(abs(abs(x.amplitudes)**2-abs(y.amplitudes)**2))))
assert max(errors)<1e-8
report=dict(status='passed',maximum_channel_strength_difference=max(errors),
    coordinate_id=prepared.coordinate_id,potential_id=prepared.potential_id,
    energy_zero_id=prepared.energy_zero_id,radial_mass=mu,physical_radial_origin_bohr=origin,
    reused_projection='matrix_kinetics.vrc_quantum.VRCChannelSurface',new_electronic_jobs=0)
Path('vrc_bridge_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
