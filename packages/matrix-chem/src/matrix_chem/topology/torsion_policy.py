"""Shared chemical rules used by ORACLE's frozen torsion records.

No geometry or topology is perceived here. All inputs are existing covalent
coordination, synthon descriptors, ring membership and electronic bond orders.
"""
from __future__ import annotations
import math

TORSION_CHEMICAL_POLICY_SCHEMA = 'matrix.oracle.torsion_chemical_rule.v1'
SOFT_EXOCYCLIC_MAYER_ORDER_LIMIT = 1.25


def saturated_torsion_center(coordination, electron_domains, pi_index):
    """Classify one frozen synthon; no coordinates or bond-order threshold."""
    if float(coordination)>=3.5:
        return True
    return float(pi_index)<.20 and float(electron_domains)>=2.5


def torsion_chemical_rule(atomic_numbers, coordination, electron_domains,
                         pi_indices, *, central_bond_order, ring_size=0):
    z=tuple(int(x) for x in atomic_numbers)
    cn=tuple(float(x) for x in coordination)
    domains=tuple(float(x) for x in electron_domains)
    pi=tuple(float(x) for x in pi_indices)
    order=float(central_bond_order);ring=int(ring_size)
    if (any(len(v)!=2 for v in (z,cn,domains,pi))
            or any(not math.isfinite(x) for v in (cn,domains,pi) for x in v)
            or not math.isfinite(order) or order < 0 or ring < 0
            or any(x < 1 for x in z) or any(x < 1 for x in cn)):
        raise ValueError('torsion rule requires two finite covalent synthon records')
    # Four covalent neighbours define a saturated centre directly. Electron
    # domains retain the existing lone-pair classification of N/O/S centres.
    saturated=tuple(saturated_torsion_center(c,d,p) for c,d,p in zip(cn,domains,pi))
    period=3 if all(saturated) else 1
    if ring in (3,4,5,6):period={3:1,4:6,5:6,6:3}[ring]
    elif all(saturated):
        pnictogens={7,15,33,51,83,115};chalcogens={8,16,34,52,84,116}
        if z[0] in pnictogens and z[1] in pnictogens:period=3
        elif ((z[0] in pnictogens and z[1] in chalcogens)
                or (z[1] in pnictogens and z[0] in chalcogens)
                or (z[0] in chalcogens and z[1] in chalcogens)):period=2
    pi_bond=min(max(order-1.,0.),1.)
    pi_weight=pi_bond*math.exp(-2.5*(1.24-pi_bond)**14) if pi_bond else 0.
    return dict(schema=TORSION_CHEMICAL_POLICY_SCHEMA,owner='MATRIX_SHARED_CHEMICAL_POLICY',
        central_atomic_numbers=list(z),central_coordination=list(cn),
        substituent_counts=[max(0,int(round(c))-1) for c in cn],
        saturated_centres=list(saturated),sigma_periodicity=period,pi_periodicity=2,
        central_bond_order=order,pi_weight=pi_weight,ring_size=ring,
        soft=ring==0 and order<SOFT_EXOCYCLIC_MAYER_ORDER_LIMIT,
        classification_source='FROZEN_COVALENT_COORDINATION_AND_SYNTHONS')
