"""Cancellation-safe inverse-power potentials with a positive factored force."""
from dataclasses import dataclass
from math import comb, factorial, isfinite

import mpmath
import numpy as np

from .radial import RadialDerivatives, SignedInversePowerPotential, _validate_distance


@dataclass(frozen=True)
class PositiveForceInversePowerPotential:
    """V_y=A*y*(1-y)^(d-1)*[epsilon+(1-epsilon)*S(y)^2].

    y=1-reference/r. Positive A, d, epsilon enforce one minimum, a
    repulsive core and an attractive tail on the entire positive radius axis.
    A positive Gaussian sum integrates the polynomial exactly in energy;
    radial derivatives are analytic factored expressions.
    """

    reference: float
    asymptote: float
    scale: float
    decay: int
    epsilon: float
    coefficients: tuple[float, ...]

    def __post_init__(self):
        _validate_distance(self.reference)
        if (not all(isfinite(v) for v in (self.asymptote, self.scale, self.epsilon))
                or self.scale <= 0 or self.asymptote <= 0
                or not 0 < self.epsilon < 1 or isinstance(self.decay, bool)
                or not isfinite(float(self.decay))
                or int(self.decay) != self.decay or self.decay < 1):
            raise ValueError('positive-force field requires positive scale, depth, integer decay and 0<epsilon<1')
        coefficients = tuple(float(c) for c in self.coefficients)
        if not coefficients or coefficients[0] != 1 or not all(isfinite(c) for c in coefficients):
            raise ValueError('positive-force polynomial requires finite coefficients and S(0)=1')
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, 'decay', int(self.decay))
        mp = mpmath.mp.clone(); mp.dps = 70
        c = [mp.mpf(v) for v in coefficients]
        square = [mp.fsum(c[i]*c[n-i] for i in range(len(c)) if 0 <= n-i < len(c))
                  for n in range(2*len(c)-1)]
        bracket = [(1-mp.mpf(self.epsilon))*v for v in square]
        bracket[0] += mp.mpf(self.epsilon)
        # Integrate directly in y for stable evaluation near the minimum.
        force = [mp.mpf(0)]*(len(bracket)+self.decay)
        for i, value in enumerate(bracket):
            for j in range(self.decay):
                force[i+j+1] += mp.mpf(self.scale)*value*(-1)**j*comb(self.decay-1, j)
        energy = [mp.mpf(0)]+[v/(i+1) for i, v in enumerate(force)]
        depth = mp.fsum(energy)
        if abs(depth-self.asymptote) > mp.mpf('1e-8')*max(abs(self.asymptote), mp.mpf('1e-12')):
            raise ValueError('positive-force coefficients violate the fixed asymptote')
        # In x=reference/r, V=De-sum(tail[n]*x**(d+n)); use this in the far tail.
        transformed = [mp.fsum(v*(-1)**j*comb(i, j) for i, v in enumerate(bracket) if i >= j)
                       for j in range(len(bracket))]
        tail = []
        for j in range(len(transformed)+1):
            value = (transformed[j] if j < len(transformed) else 0)-(transformed[j-1] if j else 0)
            tail.append(mp.mpf(self.scale)*value/(self.decay+j))
        object.__setattr__(self, '_tail', tuple(float(v) for v in tail))
        object.__setattr__(self, '_integrated_asymptote', float(depth))
        nodes, weights = np.polynomial.legendre.leggauss(max(16, (self.decay+2*len(c)+2)//2))
        object.__setattr__(self, '_nodes', (nodes+1)/2)
        object.__setattr__(self, '_weights', weights/2)


    @staticmethod
    def _poly(coefficients, value, order=0):
        result = 0.
        for i in range(len(coefficients)-1, order-1, -1):
            result = result*value+coefficients[i]*factorial(i)/factorial(i-order)
        return result

    def jet(self, distance, maximum_order=4):
        r = _validate_distance(distance)
        if isinstance(maximum_order, bool) or not isinstance(maximum_order, int) or not 0 <= maximum_order <= 4:
            raise ValueError('positive-force derivative order must be an integer from zero to four')
        x = self.reference/r; y = (r-self.reference)/r
        # The integrand is a polynomial of degree d+2*degree(S); Gaussian
        # integration is exact and sums positive terms, avoiding expanded
        # coefficient cancellation in either the well or the far tail.
        if r > 2*self.reference:
            u = x*self._nodes
            ss = np.polynomial.polynomial.polyval(1-u, self.coefficients)
            energy = self.asymptote-self.scale*x**self.decay*float(np.dot(self._weights,
                (1-u)*self._nodes**(self.decay-1)*(self.epsilon+(1-self.epsilon)*ss*ss)))
        else:
            t = y*self._nodes
            ss = np.polynomial.polynomial.polyval(t, self.coefficients)
            energy = self.scale*y*y*float(np.dot(self._weights,
                self._nodes*(1-t)**(self.decay-1)*(self.epsilon+(1-self.epsilon)*ss*ss)))
        if maximum_order == 0:
            return (energy,)
        s = [self._poly(self.coefficients, y, n) for n in range(maximum_order)]
        bracket = [(1-self.epsilon)*sum(comb(n, j)*s[j]*s[n-j] for j in range(n+1))
                   for n in range(maximum_order)]
        bracket[0] += self.epsilon
        force_y = []
        for n in range(maximum_order):
            total = 0.
            for i in range(min(1, n)+1):
                for j in range(n-i+1):
                    if j > self.decay-1:
                        continue
                    k = n-i-j
                    factor = (factorial(n)/factorial(i)/factorial(j)/factorial(k)
                              *(y if i == 0 else 1)*(-1)**j
                              *factorial(self.decay-1)/factorial(self.decay-1-j)
                              *x**(self.decay-1-j))
                    total += factor*bracket[k]
            force_y.append(self.scale*total)
        y1, y2, y3, y4 = (x/r, -2*x/r**2, 6*x/r**3, -24*x/r**4)
        values = [energy, force_y[0]*y1]
        if maximum_order >= 2:
            values.append(force_y[1]*y1*y1+force_y[0]*y2)
        if maximum_order >= 3:
            values.append(force_y[2]*y1**3+3*force_y[1]*y1*y2+force_y[0]*y3)
        if maximum_order >= 4:
            values.append(force_y[3]*y1**4+6*force_y[2]*y1*y1*y2
                          +force_y[1]*(3*y2*y2+4*y1*y3)+force_y[0]*y4)
        return tuple(values)

    def derivative(self, distance, order=0):
        return self.jet(distance, order)[order]

    def energy(self, distance):
        return self.jet(distance, 0)[0]

    def derivatives(self, distance):
        return RadialDerivatives(*self.jet(distance, 3))

    def as_signed_inverse_power(self):
        active = [(float(self.decay+j), -value) for j, value in enumerate(self._tail) if value != 0.]
        return SignedInversePowerPotential(self.reference, self.asymptote,
            tuple(p for p, _ in active), tuple(c for _, c in active))

    def shape_audit(self, required_tail_power=None):
        tail = self.as_signed_inverse_power()
        accepted = required_tail_power is None or abs(required_tail_power-self.decay) <= 1e-12
        return dict(schema='matrix.zaff.signed_radial_shape.v1',
            method='positive_factored_force_identity', scope='global_positive_radius_analytic_check',
            arithmetic='positive-force identity on stored coefficients; 70-digit asymptote integration',
            accepted=accepted, reasons=[] if accepted else ['required_tail_power_mismatch'],
            asymptote=self.asymptote, integrated_asymptote=self._integrated_asymptote,
            tail_power=self.decay, tail_coefficient=tail.coefficients[0],
            core_power=tail.powers[-1], core_coefficient=tail.coefficients[-1],
            stationary_points=[dict(distance=self.reference, kind='minimum', curvature=self.derivative(self.reference, 2))])
