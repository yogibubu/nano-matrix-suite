"""Reaction-adapted native exchange corrections with a protected TS four-jet.

Only a frozen native IRC curve and finite coupling E/G/H observations are
inputs. The source potential is never evaluated by this resident model.
"""
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq
from matrix_chem import BOHR_TO_ANGSTROM
from .native_pic_field import NativePicPoint
from .asymptotic_pic_hessian import NativeCorrectionHessianDesign


class NormalPlaneIRCCoordinate:
    """Frozen native curve with physical transverse planes supplied by SMITH.

    The implicit label solves n(s).(u-c(s))=0. Normal covectors, like curve
    geometries, are frozen geometric data. This retains a varying normal field
    without treating it as a constant coordinate metric.
    """
    def __init__(self, positions, values, normals):
        s,u,n=map(lambda x:np.asarray(x,float),(positions,values,normals))
        if (s.ndim!=1 or len(s)<6 or u.ndim!=2 or u.shape!=n.shape
                or len(u)!=len(s) or np.any(np.diff(s)<=0)
                or not all(np.all(np.isfinite(v)) for v in (s,u,n))):
            raise ValueError('ordered finite native IRC and aligned normal covectors required')
        self.positions=s.copy();self.curve=make_interp_spline(s,u,k=5)
        self.normals=make_interp_spline(s,n,k=5)
        orientation=np.einsum('ij,ij->i',n,self.curve(s,nu=1))
        if np.any(orientation<=1e-10):
            raise ValueError('normal covectors must orient a regular IRC tube consistently')

    def coordinate_jet(self,u):
        u=np.asarray(u,float)
        def station(s):return float(self.normals(s)@(u-self.curve(s)))
        f=np.array([station(s) for s in self.positions]);roots=list(self.positions[abs(f)<1e-12])
        for left,right,fl,fr in zip(self.positions[:-1],self.positions[1:],f[:-1],f[1:]):
            if fl*fr<0:roots.append(brentq(station,left,right,xtol=1e-14))
        if not roots:
            raise ValueError('geometry outside the finite regular IRC tube')
        s=float(min(roots,key=lambda x:np.linalg.norm(u-self.curve(x))))
        nearest=float(self.positions[np.argmin(abs(self.positions-s))])
        if abs(s-nearest)<2e-12 and abs(station(nearest))<1e-11:s=nearest
        n,n1,n2=(self.normals(s,nu=k) for k in range(3))
        r,r1,r2=(self.curve(s,nu=k) for k in range(3));delta=u-r
        fs=float(n1@delta-n@r1)
        if fs>=-1e-10:raise ValueError('singular or reversed normal-plane IRC projection')
        fss=float(n2@delta-2*n1@r1-n@r2)
        g=-n/fs
        h=-(np.outer(n1,g)+np.outer(g,n1)+fss*np.outer(g,g))/fs
        return s,g,h


class NativePathValenceCorrection:
    """Formation gate times a transverse quadratic with progress coefficients.

    Native progress is an explicit linear combination of inverse-power/native
    variables. The frozen C4 curve centers the transverse variables. A term of
    transverse degree d has a progress coefficient starting at order 5-d, so
    the complete correction has a zero TS four-jet. Gaussian localization in
    progress is fixed by the acquisition domain, not by validation data.
    """
    def __init__(self, amplitude, positions, native_values, progress_weights,
                 *, width, coefficients=None, projection=None):
        self.amplitude = amplitude
        self.atoms = amplitude.atoms
        self.positions = np.asarray(positions, float)
        self.values = np.asarray(native_values, float)
        self.weights = np.asarray(progress_weights, float)
        n = len(amplitude.parent.primitives)
        if (self.positions.ndim != 1 or len(self.positions) < 6
                or self.values.shape != (len(self.positions), n)
                or self.weights.shape != (n,) or np.any(np.diff(self.positions) <= 0)
                or not all(np.all(np.isfinite(v)) for v in (self.positions, self.values, self.weights))
                or not np.isfinite(width) or width <= 0
                or (projection is None and not np.allclose(self.values @ self.weights, self.positions, atol=1e-10))
                or np.count_nonzero(self.positions == 0.) != 1
                or not np.allclose(self.values[self.positions == 0.], 0., atol=1e-10)):
            raise ValueError('ordered native IRC through the zero TS and consistent progress weights required')
        self.width = float(width)
        self.projection = projection
        self.curve = make_interp_spline(self.positions, self.values, k=5) if projection is None else projection.curve
        self.centers = self.positions[self.positions != 0.]
        terms = [((i, 'native', 1, 1),) for i in range(n)]
        self.kernel = NativeCorrectionHessianDesign(amplitude.parent.primitives, amplitude.parent.field, terms)
        for i in self.kernel.alpha:
            if self.kernel.radial_parameters[i].form != 'inverse_power_stretch':
                raise ValueError('native path correction requires inverse-power radial variables')
            self.kernel.alpha[i] = 0.
        self.monomials = [()] + [(i,) for i in range(n)] + [(i, j) for i in range(n) for j in range(i, n)]
        self.term_count = len(self.monomials)*len(self.centers)
        self.coefficients = np.zeros(self.term_count) if coefficients is None else np.asarray(coefficients, float).copy()
        if self.coefficients.shape != (self.term_count,) or not np.all(np.isfinite(self.coefficients)):
            raise ValueError('one finite coefficient per reaction-adapted amplitude term required')

    def design(self, xyz):
        u, ju, hu = self.kernel.value(np.asarray(xyz, float))
        if self.projection is None:
            s, gs, hs_native = float(self.weights @ u), self.weights, np.zeros((len(u),len(u)))
        else:
            s, gs, hs_native = self.projection.coordinate_jet(u)
        r, r1, r2 = (self.curve(s, nu=k) for k in range(3))
        z = u-r
        js = ju @ gs
        hs = ju @ hs_native @ ju.T + np.einsum('i,iab->ab', gs, hu.transpose(2, 0, 1))
        jz = ju.T - r1[:, None]*js
        hz = hu.transpose(2, 0, 1) - r1[:, None, None]*hs - r2[:, None, None]*np.outer(js, js)
        d = len(js)
        e = np.zeros(self.term_count); g = np.zeros((d, self.term_count)); h = np.zeros((d, d, self.term_count))
        column = 0
        for axes in self.monomials:
            degree = len(axes); power = 5-degree
            if degree == 0:
                v, vg, vh = 1., np.zeros(d), np.zeros((d, d))
            elif degree == 1:
                i, = axes; v, vg, vh = z[i], jz[i], hz[i]
            else:
                i, j = axes
                v = z[i]*z[j]; vg = z[i]*jz[j]+z[j]*jz[i]
                vh = z[i]*hz[j]+z[j]*hz[i]+np.outer(jz[i], jz[j])+np.outer(jz[j], jz[i])
            for center in self.centers:
                polynomial = np.polynomial.Polynomial([0.]*power+[center**(-power)])
                delta = s-center; gaussian = np.exp(-.5*(delta/self.width)**2)
                p, p1, p2 = (polynomial.deriv(k)(s) for k in range(3))
                log1 = -delta/self.width**2; log2 = -1/self.width**2
                f = gaussian*p; f1 = gaussian*(p1+log1*p)
                f2 = gaussian*(p2+2*log1*p1+(log2+log1**2)*p)
                e[column] = f*v
                g[:, column] = f*vg+f1*v*js
                h[:, :, column] = (f*vh+f1*(np.outer(js, vg)+np.outer(vg, js)+v*hs)
                                      +f2*v*np.outer(js, js))
                column += 1
        g *= BOHR_TO_ANGSTROM; h *= BOHR_TO_ANGSTROM**2
        gate = self.amplitude.gate(xyz)
        w, wg, wh = gate.matrix[0, 1], gate.gradient[0, 1], gate.hessian[0, 1]
        return (w*e, w*g+wg[:, None]*e,
                w*h+wh[:, :, None]*e+np.einsum('i,jt->ijt', wg, g)+np.einsum('it,j->ijt', g, wg))

    def __call__(self, xyz):
        e, g, h = self.design(xyz)
        return NativePicPoint(float(e@self.coefficients), g@self.coefficients, h@self.coefficients)
