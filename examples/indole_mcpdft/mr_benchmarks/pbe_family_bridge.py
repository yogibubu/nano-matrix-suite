"""User-approved determinant-limit bridge for the research MC energy model.

One common-reference scalar chi sets b=1/(5-2 chi) and both PBE weights.
This is a post-CASSCF ansatz, not an exact AC correlation complement.
The legacy formula is unchanged in its original executable owners.
"""
import numpy as np

REFERENCE_ORDER = 5.
ANTIPARALLEL_ORDER_REDUCTION = 2.
A = 1./REFERENCE_ORDER
SCALE = 1.-1./(REFERENCE_ORDER-ANTIPARALLEL_ORDER_REDUCTION)
POWER = 6


def coefficients(descriptor, scale=SCALE):
    d, ref = float(descriptor), float(scale)
    if not np.isfinite(d) or d < 0 or not np.isfinite(ref) or ref <= 0:
        raise ValueError('Finite nonnegative index and positive scale required.')
    chi = min(1., (d/ref)**POWER)
    b = 1./(REFERENCE_ORDER-ANTIPARALLEL_ORDER_REDUCTION*chi)
    return dict(chi=chi, exchange=A, CAS_parallel=A, CAS_antiparallel=b,
                PBE_exchange=1-A, PBE_parallel=1-A*chi,
                PBE_antiparallel=1-b*chi)


def chi_derivative(descriptor, scale=SCALE):
    d, ref = float(descriptor), float(scale)
    coefficients(d, ref)
    if d == ref:
        raise ValueError('The capped law has distinct one-sided derivatives.')
    return POWER*(d/ref)**(POWER-1)/ref if d < ref else 0.


def average20(record):
    value = record.get('average20_energy', record.get('energies_hartree', {}).get('average20'))
    if value is None:
        raise ValueError('Missing qualified 20% average-hybrid reference energy.')
    return float(value)


def base_and_channels(record):
    """Hstar includes full PBE correlation and 20% parallel CAS cumulant."""
    kss,kos,css,cos=(float(record[key]) for key in ['Kss','Kos','Css','Cos'])
    base = average20(record)-A*kos+A*css+A*cos
    return base, kos, css, cos


def nonlinear_part(descriptor, kos, css, cos, scale=SCALE):
    c=coefficients(descriptor,scale);x,b=c['chi'],c['CAS_antiparallel']
    return b*np.asarray(kos)-A*x*np.asarray(css)-b*x*np.asarray(cos)


def state_energy(record, descriptor, scale=SCALE):
    base,kos,css,cos=base_and_channels(record)
    return float(base+nonlinear_part(descriptor,kos,css,cos,scale))


def partial_chi(record, descriptor, scale=SCALE):
    """Explicit energy derivative at frozen state densities and orbitals."""
    _,kos,css,cos=base_and_channels(record)
    x=coefficients(descriptor,scale)['chi']
    b=coefficients(descriptor,scale)['CAS_antiparallel']
    db=ANTIPARALLEL_ORDER_REDUCTION*b*b
    return db*kos-A*css-(b+x*db)*cos


def reference_counterterm(descriptors, kos, css, cos, scale=SCALE):
    """SCC for embedded fragment operators under this new nonlinear bridge.

    The old one-response SCC is insufficient because chi also changes the
    PBE-parallel weight. All operators share one prescribed product basis.
    """
    descriptors,kos,css,cos=(list(v) for v in [descriptors,kos,css,cos])
    if not descriptors or len({len(v) for v in [descriptors,kos,css,cos]}) != 1:
        raise ValueError('At least one fragment reference is required.')
    values=list(zip(descriptors,kos,css,cos))
    separate=sum((nonlinear_part(d,k,s,o,scale) for d,k,s,o in values))
    combined=nonlinear_part(sum(descriptors),sum(kos),sum(css),sum(cos),scale)
    return separate-combined
