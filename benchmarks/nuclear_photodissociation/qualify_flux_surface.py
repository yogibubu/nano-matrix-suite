"""Current commutator, channel additivity and free-wave qualification."""
from pathlib import Path
import json
import numpy as np
from matrix_sparks.continuum.fedvr import FiniteElementDVR
from matrix_sparks.nuclear_continuum import RadialFluxSurface

rng=np.random.default_rng(818);r=np.arange(8.)+.2
t=rng.normal(size=(8,8));t=(t+t.T)/2
f=RadialFluxSurface(r,t,3.5,(3,))
q=rng.normal(size=(8,3))+1j*rng.normal(size=(8,3))
obs=f.observation@q.ravel();current=f.currents(obs)
theta=(r>=3.5).astype(float);full=1j*t*(theta[None,:]-theta[:,None])
exact=np.einsum('rc,rs,sc->c',q.conj(),full,q).real
error=float(np.max(abs(current[0]-exact)))
u=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))[0]
additivity=float(abs(f.currents(obs,channel_functions=u).sum()-exact.sum()))
b=FiniteElementDVR(np.arange(0,10.001,.25),order=10);mass=1800.;energy=.1
wave=np.sqrt(b.weights)*np.exp(1j*np.sqrt(2*mass*energy)*b.nodes)
surface=RadialFluxSurface(b.nodes,b.kinetic()/mass,5.,(1,))
free=float(surface.currents(surface.observation@wave.ravel())[0,0])
relative=abs(free/np.sqrt(2*energy/mass)-1)
rebuilt=FiniteElementDVR(np.arange(0,10.001,.25),order=10)
reproducible=np.array_equal(b.kinetic(),rebuilt.kinetic())
# The cardinal interpolant differentiates every representable polynomial.
x=b._reference_nodes
polynomial_derivative_error=float(max(np.max(abs(
 b._cardinal.derivative(x)@(x**k)-(k*x**(k-1) if k else np.zeros_like(x)))) for k in range(10)))
assert reproducible and polynomial_derivative_error<1e-11
report=dict(rebuilt_kinetic_bitwise_identical=reproducible,
 cardinal_polynomial_derivative_error=polynomial_derivative_error,dense_commutator_error=error,unitary_channel_additivity_error=additivity,free_wave_current_relative_error=relative)
Path('flux_surface_qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
assert error<1e-12 and additivity<1e-12 and relative<1e-5
