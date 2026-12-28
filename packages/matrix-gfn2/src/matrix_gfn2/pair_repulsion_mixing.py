"""Element-pair power means for the nuclear GFN2 repulsion.

Only the selected unlike-element pair changes. Atomic parameters, electronic
operators and D4 remain unchanged. The weight belongs to the first element;
its fitted value can differ for each element pair. Power zero gives a weighted
geometric mean. The native rule is recovered only at power zero, weight 0.5.
Lengths are in bohr and energies in hartree.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PairRepulsionMixing:
    first_number: int
    second_number: int
    power: float = 0.
    first_weight: float = .5

    def __post_init__(self):
        if (self.first_number == self.second_number
                or not all(isinstance(z, int) and 1 <= z <= 118
                           for z in (self.first_number, self.second_number))
                or not np.isfinite(self.power) or not np.isfinite(self.first_weight)
                or not 0 <= self.first_weight <= 1):
            raise ValueError('Require distinct atomic numbers, finite power and weight in [0,1]')

    @property
    def is_identity(self):
        return self.power == 0 and self.first_weight == .5

    def coefficient(self, left, right):
        if left <= 0 or right <= 0 or not np.isfinite([left, right]).all():
            raise ValueError('Repulsion exponents must be positive and finite')
        w = self.first_weight
        if w == 0:return float(right)
        if w == 1:return float(left)
        if self.power == 0:
            return float(np.exp(w*np.log(left)+(1-w)*np.log(right)))
        middle = .5 * (np.log(left) + np.log(right))
        difference = .5 * (np.log(left) - np.log(right))
        t = self.power * difference
        if abs(t) < 1e-4 and w == .5:
            log_ratio = self.power * difference**2 / 2 - self.power**3 * difference**4 / 12
        elif abs(t) < 1e-5:
            # Cumulants of a two-point distribution, stable at p -> 0.
            contrast = 2*difference
            log_ratio = ((2*w-1)*difference + self.power*w*(1-w)*contrast**2/2
                         + self.power**2*w*(1-w)*(1-2*w)*contrast**3/6)
        else:
            log_ratio = np.logaddexp(np.log(w)+t, np.log1p(-w)-t) / self.power
        return float(np.exp(middle + log_ratio))

    def pair_values(self, left_alpha, right_alpha, left_charge, right_charge):
        return self.coefficient(left_alpha, right_alpha), left_charge*right_charge

    def correction(self, numbers, coordinates_bohr, alpha, charges, *, direction=None,
                   radii_bohr=None):
        """Return changes to energy, Cartesian gradient and optional H v.

        The supplied alpha/charges are the current elemental repulsion values,
        including any calibrated metal factors. The native charge product and
        radial exponent (1.5, or 1 for two light atoms) are retained.
        """
        numbers = np.asarray(numbers)
        x = np.asarray(coordinates_bohr, dtype=float)
        alpha, charges = np.asarray(alpha), np.asarray(charges)
        if (x.shape != (len(numbers), 3) or alpha.shape != numbers.shape
                or charges.shape != numbers.shape or not np.isfinite(x).all()
                or not np.isfinite(alpha).all() or np.any(alpha <= 0)
                or not np.isfinite(charges).all() or np.any(charges <= 0)):
            raise ValueError('Invalid pair-repulsion geometry or atomic coefficients')
        v = None if direction is None else np.asarray(direction, dtype=float)
        if v is not None and (v.shape != x.shape or not np.isfinite(v).all()):
            raise ValueError('Invalid Cartesian Hessian direction')
        g = np.zeros_like(x)
        hv = None if v is None else np.zeros_like(x)
        energy = 0.
        if self.is_identity:
            return energy, g, hv
        for i in np.flatnonzero(numbers == self.first_number):
            for j in np.flatnonzero(numbers == self.second_number):
                delta = x[i] - x[j]
                r = float(np.linalg.norm(delta))
                if r <= 0:
                    raise ValueError('Distinct atoms cannot coincide')
                unit = delta / r
                k = 1. if max(numbers[i], numbers[j]) <= 2 else 1.5
                a0 = np.sqrt(alpha[i] * alpha[j])
                a1,z1 = self.pair_values(alpha[i], alpha[j], charges[i], charges[j])
                z = charges[i] * charges[j]
                def radial(a, charge_product):
                    e = charge_product / r * np.exp(-a * r**k)
                    slope = -1/r - a*k*r**(k-1)
                    return np.array([e, e*slope,
                        e*(slope*slope + 1/r**2 - a*k*(k-1)*r**(k-2))])
                e, first, second = radial(a1,z1) - radial(a0,z)
                energy += e
                g[i] += first * unit
                g[j] -= first * unit
                if hv is not None:
                    dv = v[i] - v[j]
                    value = first/r*dv + (second-first/r)*np.dot(unit, dv)*unit
                    hv[i] += value
                    hv[j] -= value
        return float(energy), g, hv


@dataclass(frozen=True)
class PairRepulsionOverride:
    """Independent positive repulsion Z_pair/R exp(-a_pair R**k).

    Parameters belong to this unlike-element pair. No elemental parameter or
    other pair is changed. a_pair is in bohr**(-k), Z_pair in native GFN2 units.
    """
    first_number: int
    second_number: int
    exponent_coefficient: float
    charge_product: float

    def __post_init__(self):
        PairRepulsionMixing(self.first_number,self.second_number)
        values=(self.exponent_coefficient,self.charge_product)
        if not np.isfinite(values).all() or min(values)<=0:
            raise ValueError('Require positive finite independent pair coefficients')

    @property
    def is_identity(self):
        return False

    def pair_values(self, left_alpha, right_alpha, left_charge, right_charge):
        return self.exponent_coefficient,self.charge_product

    def correction(self, numbers, coordinates_bohr, alpha, charges, *, direction=None,
                   radii_bohr=None):
        return PairRepulsionMixing.correction(self,numbers,coordinates_bohr,alpha,charges,
                                              direction=direction,radii_bohr=radii_bohr)


@dataclass(frozen=True)
class CoordinationPairRepulsionOverride(PairRepulsionOverride):
    """Environment-dependent coefficients of the existing pair repulsion.

    For a first-element atom with same-element GFN2 coordination c,
    a(c)=a(0) exp(exponent_slope*c), Z(c)=Z(0) exp(charge_slope*c).
    Coordination includes only first-element neighbours. Energy, gradient and
    Hessian products include its geometry dependence. Zero slopes reproduce
    PairRepulsionOverride exactly; unlike pairs alone contribute to the energy.
    """
    exponent_slope: float = 0.
    charge_slope: float = 0.
    cutoff_bohr: float = 24.

    def __post_init__(self):
        super().__post_init__()
        if (not np.isfinite([self.exponent_slope,self.charge_slope,
                             self.cutoff_bohr]).all() or self.cutoff_bohr<=0):
            raise ValueError('Require finite coordination slopes and positive cutoff')

    def correction(self, numbers, coordinates_bohr, alpha, charges, *, direction=None,
                   radii_bohr=None):
        # Retain exactly the existing validation and constant-pair correction.
        energy,g,hv=super().correction(numbers,coordinates_bohr,alpha,charges,
                                       direction=direction,radii_bohr=radii_bohr)
        if self.exponent_slope==0. and self.charge_slope==0.:
            return energy,g,hv
        numbers=np.asarray(numbers);x=np.asarray(coordinates_bohr,float)
        first=np.flatnonzero(numbers==self.first_number)
        second=np.flatnonzero(numbers==self.second_number)
        if len(first)==0 or len(second)==0:
            return energy,g,hv
        radii=np.asarray(radii_bohr,float)
        if (radii.shape!=numbers.shape or not np.isfinite(radii).all()
                or np.any(radii<=0)):
            raise ValueError('Coordinated pair repulsion requires positive atomic radii')
        from .kernels import gfn2_coordination_sparse
        from .gradients import (coordination_response_gradient_sparse,
            coordination_number_directional_derivative_sparse,
            coordination_response_hessian_vector_product_sparse)
        xx=x[first];rr=radii[first]
        cn,_=gfn2_coordination_sparse(xx,rr,cutoff_bohr=self.cutoff_bohr)
        v=None if direction is None else np.asarray(direction,float)
        cdot=(np.zeros_like(cn) if v is None else
            coordination_number_directional_derivative_sparse(xx,v[first],rr,
                cutoff_bohr=self.cutoff_bohr))
        dc=np.zeros_like(cn);dc_dot=np.zeros_like(cn)
        k=1. if max(self.first_number,self.second_number)<=2 else 1.5
        eta,zeta=self.exponent_slope,self.charge_slope
        for ii,i in enumerate(first):
            a=self.exponent_coefficient*np.exp(eta*cn[ii])
            z=self.charge_product*np.exp(zeta*cn[ii])
            if not np.isfinite([a,z]).all() or min(a,z)<=0:
                raise ValueError('Nonfinite coordination-dependent pair coefficient')
            for j in second:
                delta=x[i]-x[j];r=float(np.linalg.norm(delta));unit=delta/r
                def radial(aa,zz):
                    e=zz/r*np.exp(-aa*r**k)
                    u=-1/r-aa*k*r**(k-1)
                    return e,e*u,e*(u*u+1/r**2-aa*k*(k-1)*r**(k-2))
                e,er,err=radial(a,z)
                e0,er0,err0=radial(self.exponent_coefficient,self.charge_product)
                energy+=e-e0;g[i]+=(er-er0)*unit;g[j]-=(er-er0)*unit
                lc=zeta-eta*a*r**k
                ec=e*lc;erc=er*lc-e*eta*a*k*r**(k-1)
                ecc=e*(lc*lc-eta*eta*a*r**k)
                dc[ii]+=ec
                if hv is not None:
                    dv=v[i]-v[j];dr=float(unit@dv)
                    value=((er-er0)/r*(dv-dr*unit)
                           +((err-err0)*dr+erc*cdot[ii])*unit)
                    hv[i]+=value;hv[j]-=value
                    dc_dot[ii]+=erc*dr+ecc*cdot[ii]
        g[first]+=coordination_response_gradient_sparse(dc,xx,rr,
            cutoff_bohr=self.cutoff_bohr)
        if hv is not None:
            hv[first]+=(coordination_response_hessian_vector_product_sparse(
                dc,xx,v[first],rr,cutoff_bohr=self.cutoff_bohr)
                +coordination_response_gradient_sparse(dc_dot,xx,rr,
                    cutoff_bohr=self.cutoff_bohr))
        return float(energy),g,hv
