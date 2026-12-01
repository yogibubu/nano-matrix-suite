"""Source-only SKIES perception with the agreed N/O/S/F HBF1 extension.

Reference: https://www.skies-village.it/webtools/bdpcs3_unified/
The website documents HBF1 for O-H. Applying its unchanged parameters to
N-H/S-H/F-H is an explicit extension, not a fitted element-specific model.
"""
import math
import numpy as np
from .chemistry import ELEMENTS

VDW = {'H': 1.20, 'N': 1.66, 'O': 1.50, 'F': 1.46, 'S': 1.89}
ALLOWED = frozenset(('N', 'O', 'S', 'F'))
HBF = dict(amplitude_A=-.032, sigma_A=.5, reference_scale=.81,
           vdw_scale=1., vdw_sigma_A=.5, minimum_angle_degree=90.,
           minimum_distance_A=.9, maximum_distance_floor_A=3.2,
           covalent_margin_A=.1, vdw_margin_A=.2,
           donors=sorted(ALLOWED), acceptors=sorted(ALLOWED), all_contacts=True)


def angle(x, donor, hydrogen, acceptor):
    u, v = x[donor]-x[hydrogen], x[acceptor]-x[hydrogen]
    return math.atan2(float(np.linalg.norm(np.cross(u, v))), float(u@v))


def contacts(symbols, x, bonds):
    x = np.asarray(x, dtype=float)
    neighbors = [set() for _ in symbols]
    for i, j in bonds:
        neighbors[i].add(j); neighbors[j].add(i)
    result = []
    for h, symbol in enumerate(symbols):
        if symbol != 'H': continue
        for d in sorted(neighbors[h]):
            if symbols[d] not in ALLOWED: continue
            for a, element in enumerate(symbols):
                if element not in ALLOWED or a in (h, d) or a in neighbors[h]: continue
                r = float(np.linalg.norm(x[h]-x[a]))
                lower = max(.9, ELEMENTS['H'][2]+ELEMENTS[element][2]-.1)
                upper = max(3.2, VDW['H']+VDW[element]+.2)
                theta = angle(x, d, h, a)
                if lower <= r <= upper and theta >= math.pi/2:
                    result.append(dict(donor=d, hydrogen=h, acceptor=a,
                        source_distance_A=r, source_angle_degree=math.degrees(theta)))
    return result


def hbf_delta(distance, theta, acceptor):
    radii = VDW['H']+VDW[acceptor]
    radial = math.exp(-((distance-.81*radii)/.5)**2)
    angular = .5*(1+math.cos(math.pi-theta))
    cutoff = .5*(1-math.erf((distance-radii)/.5))
    return -.032*radial*angular*cutoff
