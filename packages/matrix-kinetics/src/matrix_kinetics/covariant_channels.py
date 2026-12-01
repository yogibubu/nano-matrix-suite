"""Positive covariant discretization for fitted channel surfaces and native metrics.

Potential and kinetic scalar/pseudopotential terms must already use the same
flat-measure nuclear convention. Geometric metric/connection callables do not
perform electronic evaluations. The positive link quadratic form retains
mixed transverse couplings and unitary intersite basis transport.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class CovariantChannelSurface:
    potential_surface: object
    kinetic_at: object
    connection_at: object
    left_kinetic_coefficient_cm: float
    right_kinetic_coefficient_cm: float
    kinetic_convention: str
    asymptotic_metric_relative_tolerance: float = 1e-5

    def __post_init__(self):
        if (not np.isfinite(self.asymptotic_metric_relative_tolerance) or self.asymptotic_metric_relative_tolerance<=0
                or self.kinetic_convention!='flat_measure_complete'
                or not callable(self.kinetic_at) or not callable(self.connection_at)
                or not np.isfinite(self.left_kinetic_coefficient_cm) or self.left_kinetic_coefficient_cm<=0
                or not np.isfinite(self.right_kinetic_coefficient_cm) or self.right_kinetic_coefficient_cm<=0):
            raise ValueError('complete flat-measure convention, native callables and positive asymptotic kinetic coefficients required')

    @property
    def left_matrix_cm(self):return self.potential_surface.left_matrix_cm

    @property
    def right_matrix_cm(self):return self.potential_surface.right_matrix_cm

    def operator_on_grid(self,grid):
        x=np.asarray(grid,float)
        if (x.ndim!=1 or len(x)<5 or x[1]<=x[0] or not np.all(np.isfinite(x))
                or not np.allclose(np.diff(x),x[1]-x[0],rtol=1e-8,atol=1e-12)):
            raise ValueError('uniform finite reactive coordinate required')
        onsite=np.array(self.potential_surface.evaluate(x),complex,copy=True)
        n=onsite.shape[1];dx=x[1]-x[0]
        endpoints=np.asarray(self.kinetic_at(x[[0,-1]]),complex)
        limits=np.array([self.left_kinetic_coefficient_cm,self.right_kinetic_coefficient_cm])[:,None,None]*np.eye(n)
        if endpoints.shape!=limits.shape or not np.all(np.isfinite(endpoints)) or not np.allclose(
                endpoints,limits,rtol=self.asymptotic_metric_relative_tolerance,atol=1e-12):
            raise ValueError('native asymptotic metric disagrees with declared physical leads')
        mid=(x[1:]+x[:-1])/2
        g=np.asarray(self.kinetic_at(mid),complex);a=np.asarray(self.connection_at(mid),complex)
        expected=(len(mid),n,n)
        if g.shape!=expected or a.shape!=expected or not all(np.all(np.isfinite(v)) for v in [g,a,onsite]):
            raise ValueError('one finite channel metric/connection matrix per link required')
        if (not np.allclose(g,g.swapaxes(1,2).conj(),rtol=0,atol=1e-9)
                or not np.allclose(a,a.swapaxes(1,2).conj(),rtol=0,atol=1e-9)
                or np.min(np.linalg.eigvalsh(g))<=0):
            raise ValueError('positive Hermitian kinetic coefficient and Hermitian connection required')
        half=np.array([expm(1j*matrix*dx/2) for matrix in a]);adj=half.swapaxes(1,2).conj()
        onsite[:-1]+=half@g@adj/dx**2
        onsite[1:]+=adj@g@half/dx**2
        hopping=-(half@g@half)/dx**2
        tl=self.left_kinetic_coefficient_cm/dx**2;tr=self.right_kinetic_coefficient_cm/dx**2
        onsite[0]+=tl*np.eye(n);onsite[-1]+=tr*np.eye(n)
        return dict(onsite_cm=onsite,hopping_cm=hopping,
            left_threshold_matrix_cm=self.left_matrix_cm,right_threshold_matrix_cm=self.right_matrix_cm,
            left_lead_hopping_cm=tl,right_lead_hopping_cm=tr)
