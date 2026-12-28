"""Residual kinetic callback when the native PES/DMS are integrated exactly.

Zero pointwise PES/DMS here means exact analytic matrix integration, not
omission of those operators. The complete physical kinetic field is retained.
"""
import numpy as np
from matrix_trinity import RovibPointField


class NativePolynomialKineticField:
    def __init__(self,source,order,control):
        if source.chart!='curvilinear' or source.polynomial_chart!='curvilinear':
            raise ValueError('matching native curvilinear polynomials required')
        if np.max(source.potential.powers.sum(axis=1))>4 or np.max(source.dipole.powers.sum(axis=1))>3:
            raise ValueError('higher native terms require their own exact matrix reference')
        self.source=source;self.order=np.asarray(order);self.control=control;self.n=control.n
        self.coordinate_id=control.coordinate_id
    def __call__(self,q):
        original=np.empty_like(q);original[:,self.order]=q
        _,g,ell=self.source.geometry.curvilinear(original)
        indices=np.r_[self.order,np.arange(self.n,self.n+3)]
        return RovibPointField(g['kinetic_cm'][:,indices][:,:,indices],ell[:,self.order],np.zeros(len(q)),np.zeros((len(q),3)),
            self.coordinate_id,'native PES/DMS integrated exactly in the matrix reference; full nonpolynomial kinetic field')
    def reference_field(self,q):
        control=self.control;g=np.zeros((len(q),self.n+3,self.n+3))
        g[:,:self.n,:self.n]=control.metric(q);g[:,self.n:,self.n:]=control.rot0
        return RovibPointField(g,control.ell0+q@control.ell1.T,np.zeros(len(q)),np.zeros((len(q),3)),
            self.coordinate_id,'same exact polynomial matrix reference with pointwise PES/DMS cancelled analytically')
