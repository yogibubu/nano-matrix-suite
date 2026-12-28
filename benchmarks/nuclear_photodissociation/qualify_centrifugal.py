"""Centrifugal continuum and scalar-Jacobi angular regression checks."""
from pathlib import Path
import json
import numpy as np
from scipy.special import kve
from matrix_dvr.jacobi_bend import legendre_bend_dvr
from matrix_sparks.nuclear_continuum import coupled_nuclear_radial_model

bend=legendre_bend_dvr(16)
u=bend.modal_to_dvr;j=np.arange(16)
angular_error=float(np.max(abs(u.T@bend.angular_momentum_squared@u-np.diag(j*(j+1)))))
orthogonality=float(np.max(abs(u.T@u-np.eye(16))))
thresholds=np.array([0.,.01,.3]);ells=np.array([0,2,5]);origin=2.
def potential(r):
    v=np.broadcast_to(np.diag(thresholds),(len(r),3,3)).copy()
    v[:,0,1]=v[:,1,0]=.003*np.exp(-((r-3)/.7)**2)
    v[:,1,2]=v[:,2,1]=.002*np.exp(-((r-3)/.7)**2)
    return v
def source(r):return np.exp(-((r-2)/.5)**2)[:,None,None]*np.array([1.,.2,.1])[None,:,None]
models=[coupled_nuclear_radial_model(np.linspace(0,18,19),potential,source,reduced_mass=5.,
    thresholds=thresholds,angular_momenta=ells,radial_origin=origin,order=8,storage=storage)
    for storage in ['dense','sparse']]
a=models[0].outgoing(method='spectral');b=models[1].outgoing(method='sparse',radial_ordering=True,permutation='NATURAL')
errors=[];flux=[];closed=[]
for energy in [.01,.05,.3,.5]:
    x=a.evaluate(energy);y=b.evaluate(energy)
    errors.append(float(np.max(abs(x.amplitudes-y.amplitudes))))
    flux.append(float(np.max(abs(y.scattering.conj().T@y.scattering-np.eye(len(y.open_channels))))))
    _,_,opened,waves=b._channel_boundary(energy)
    for i in range(3):
        if energy<thresholds[i]:
            k=np.sqrt(2*5*(thresholds[i]-energy));r=20.;nu=ells[i]+.5
            exact=.5/r-k*.5*(kve(nu-1,k*r)+kve(nu+1,k*r))/kve(nu,k*r)
            closed.append(abs(waves.irregular_derivative[i]-exact))
        elif energy==thresholds[i]:closed.append(abs(waves.irregular_derivative[i]+ells[i]/20.))
report=dict(status='passed',angular_operator_error=angular_error,angular_orthogonality_error=orthogonality,
            maximum_amplitude_difference=max(errors),maximum_flux_error=max(flux),maximum_closed_logderivative_error=float(max(closed)))
assert max(errors)<1e-8 and max(flux)<1e-10 and max(closed)<1e-12
assert angular_error<1e-9 and orthogonality<1e-12
Path('centrifugal_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
