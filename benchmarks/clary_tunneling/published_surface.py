"""CH3+CH4 double-Morse surfaces transcribed from Remmert's Oxford thesis.

Tables 5.4--5.6, equation 5.4. The printed first Morse square is missing in
equation 5.4; the symmetric sum of two Morse functions is implemented and this
editorial ambiguity is explicitly retained in the provenance. Coefficients
are used as printed, without adjusting them to reproduce rates or barriers.
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq

SOURCE = ('https://ora.ox.ac.uk/objects/'
          'uuid:7f96405f-105c-4ca3-9b8a-06f77d84606a')
COEFFICIENTS = {
    'curvilinear_zpe': [14.566357, -.474389, -.484526, .332118,
        1.121871, 2.504157, -.086424, 11.311948, .279914, -.009328,
        8503.881320, 1882.029393, -37.722341, -.607851, 3.118215,
        -.046316, -2.972006, -82.423837],
    'rectilinear_zpe': [13.278464, -.248734, -.534803, .309091,
        .197754, 2.738426, -.094994, 11.297201, .284996, -.009161,
        8503.839979, 1882.063888, -37.737967, -.807658, 3.118229,
        -.039376, -2.996391, -82.280410],
}
H_MASS = 1.00782503223
C_MASS = 12.
FRAGMENT_MASS = C_MASS + 3*H_MASS
TOTAL_MASS = 2*FRAGMENT_MASS + H_MASS
M1 = (FRAGMENT_MASS+H_MASS)*FRAGMENT_MASS/TOTAL_MASS
M2 = FRAGMENT_MASS*H_MASS/(FRAGMENT_MASS+H_MASS)
M3 = C_MASS*(3*H_MASS)/FRAGMENT_MASS
MU = (M1*M2*M3)**(1/3)
DELTA_MAX = np.arctan(np.sqrt(H_MASS*TOTAL_MASS/FRAGMENT_MASS**2))
ENERGY_SHIFT = {'curvilinear_zpe': -80.1325592, 'rectilinear_zpe': -80.1316579}


def surface(rho, delta, variant='curvilinear_zpe'):
    """Hartree and bohr, angle radians; both ZPE fits are distinct PESs."""
    c = COEFFICIENTS[variant]
    f = (1+c[0]*rho**c[1]*np.exp(c[2]*rho))*c[3]
    g = c[4]+c[5]*rho+c[6]*rho*rho
    h = (c[7]+c[8]*rho+c[9]*rho*rho-np.log(c[10]+c[11]*rho+c[12]*rho*rho))
    h /= c[13]+c[14]*rho+c[15]*rho*rho
    a = 1-np.exp(g*(h-delta))
    b = 1-np.exp(g*(delta-(DELTA_MAX-h)))
    return f*(a*a+b*b-2*c[16])+c[17]-ENERGY_SHIFT[variant]


def saddle(variant='curvilinear_zpe'):
    derivatives = symbolic_derivatives(variant)
    rho = brentq(lambda r: derivatives([r, DELTA_MAX/2])[1][0], 8., 10., xtol=1e-12)
    return np.array([rho, DELTA_MAX/2])


@lru_cache(maxsize=2)
def symbolic_derivatives(variant='curvilinear_zpe'):
    """Analytic ordinary partial derivatives through order four."""
    import sympy as sp
    r, d = sp.symbols('r d', positive=True)
    c = [sp.Float(x, 17) for x in COEFFICIENTS[variant]]
    f = (1+c[0]*r**c[1]*sp.exp(c[2]*r))*c[3]
    g = c[4]+c[5]*r+c[6]*r*r
    h = (c[7]+c[8]*r+c[9]*r*r-sp.log(c[10]+c[11]*r+c[12]*r*r))
    h /= c[13]+c[14]*r+c[15]*r*r
    V = f*((1-sp.exp(g*(h-d)))**2+(1-sp.exp(g*(d-(DELTA_MAX-h))))**2-2*c[16])+c[17]
    V -= ENERGY_SHIFT[variant]
    orders = [(i, degree-i) for degree in range(5) for i in range(degree+1)]
    expressions = [sp.diff(V, r, i, d, j) for i, j in orders]
    function = sp.lambdify((r, d), expressions, modules='numpy', cse=True)
    def evaluate(point):
        values = dict(zip(orders, function(*point), strict=True))
        tensors = []
        for degree in range(1, 5):
            out = np.empty((2,)*degree)
            for key in np.ndindex(out.shape):
                out[key] = values[(degree-sum(key), sum(key))]
            tensors.append(out)
        return float(values[(0, 0)]), *tensors
    return evaluate


def metric(point):
    rho = point[0]
    G = np.diag([1/MU, 1/(MU*rho*rho)])
    g1 = np.zeros((2,)*3); g2 = np.zeros((2,)*4)
    g1[1, 1, 0] = -2/(MU*rho**3)
    g2[1, 1, 0, 0] = 6/(MU*rho**4)
    return G, g1, g2
