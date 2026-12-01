"""Closest-point IRC label in a declared constant positive coordinate metric.

A curve and a coordinate map are inputs; no molecule-specific bond choice or
reference electronic callback occurs here. The label is stationary along the
metric-normal planes. Analytic implicit derivatives retain its curvature.
"""
import numpy as np
from scipy.optimize import brentq
from .zaff_reactive import ReactionCoordinateJet


class ClosestIRCCoordinate:
    """Project coordinates onto a frozen curve, with analytic first/second jets.

    curve(s, nu) returns derivatives through nu=3 in the mapped coordinates.
    coordinate_map(x) returns an IRCChartJet (values, Jacobian, Hessians).
    metric is COVARIANT and constant in that mapped chart. This does not claim
    exact projection in a varying metric or across a self-intersecting IRC.
    A finite tubular domain and nearest stationary branch are explicit.
    """
    def __init__(self, curve, positions, coordinate_map, metric):
        s=np.asarray(positions,float);W=np.asarray(metric,float)
        if (s.ndim!=1 or len(s)<3 or not np.all(np.isfinite(s)) or np.any(np.diff(s)<=0)
                or W.ndim!=2 or W.shape[0]!=W.shape[1] or not np.all(np.isfinite(W))
                or not np.allclose(W,W.T,atol=1e-12) or np.min(np.linalg.eigvalsh(W))<=0
                or not callable(curve) or not callable(coordinate_map)):
            raise ValueError('ordered path knots, coordinate map and constant positive covariant metric required')
        self.curve,self.positions,self.coordinate_map,self.metric=curve,s.copy(),coordinate_map,W.copy()
        self.reference=np.array([curve(v) for v in s])
        if self.reference.shape!=(len(s),len(W)) or not np.all(np.isfinite(self.reference)):
            raise ValueError('curve dimensions must agree with metric')

    def coordinate_jet(self, value):
        q=np.asarray(value,float);W=self.metric
        if q.shape!=(len(W),) or not np.all(np.isfinite(q)):
            raise ValueError('finite mapped coordinates required')
        def station(s):return float(self.curve(s,1)@W@(self.curve(s)-q))
        # Bracket in the curve-knot cells; include the nearest knot for roundoff
        # on the IRC itself. Multiple local minima are compared, never blended.
        f=np.array([station(v) for v in self.positions]);roots=[]
        for a,b,fa,fb in zip(self.positions[:-1],self.positions[1:],f[:-1],f[1:]):
            if fa*fb<0:roots.append(brentq(station,a,b,xtol=1e-13))
        roots.extend(self.positions[abs(f)<1e-13])
        candidates=[*roots,self.positions[0],self.positions[-1]]
        def distance(s):
            d=self.curve(s)-q;return float(d@W@d)
        s=float(min(candidates,key=distance))
        nearest=float(self.positions[np.argmin(abs(self.positions-s))])
        # Recover a known normal-plane label exactly within root-solver
        # precision; otherwise roundoff defeats resident coefficient caches.
        if abs(nearest-s)<=2e-12 and abs(station(nearest))<=1e-11:
            s=nearest
        delta=self.curve(s)-q
        t,a,b=(np.asarray(self.curve(s,k),float) for k in (1,2,3))
        denominator=float(t@W@t+a@W@delta)
        if denominator<=1e-12*max(1.,float(t@W@t)):
            raise ValueError('closest IRC projection outside regular tubular neighborhood')
        # At a clamped exterior endpoint the coordinate is constant. At an
        # endpoint lying on the curve retain the interior geometric derivative.
        if ((s==self.positions[0] and station(s)>1e-12)
                or (s==self.positions[-1] and station(s)<-1e-12)):
            return s,np.zeros_like(q),np.zeros_like(W)
        gradient=W@t/denominator
        fss=float(b@W@delta+3*a@W@t);wa=W@a
        hessian=(np.outer(wa,gradient)+np.outer(gradient,wa)
                 -fss*np.outer(gradient,gradient))/denominator
        return s,gradient,hessian

    def __call__(self,x):
        c=self.coordinate_map(x);s,g,h=self.coordinate_jet(c.coordinates)
        J=np.asarray(c.jacobian_per_bohr);H=np.asarray(c.hessians_per_bohr2)
        return ReactionCoordinateJet(s,J.T@g,J.T@h@J+np.einsum('i,ijk->jk',g,H))
