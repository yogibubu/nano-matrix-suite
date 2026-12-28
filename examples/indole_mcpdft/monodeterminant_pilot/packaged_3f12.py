"""Read the canonical MATRIX 3F12- Gaussian orbital blocks without alteration.

Gaussian exclusion headers (-H 0 etc.) are stripped only in memory. ECP
blocks are not silently imported. The G2 comparison uses all-electron elements.
"""
import hashlib
import re

import numpy as np
from pyscf import gto
from pyscf.gto.basis import parse_gaussian

CANONICAL_SHA256='82ae7c0786a63b0cc3dad44c54894ff3afc2afcedac6b1afa8177fe9345c499a'


def load_basis(path):
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==CANONICAL_SHA256
    result={}
    for block in raw.decode().split('****'):
        lines=[line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        match=re.fullmatch(r'-?([A-Za-z]{1,2})\s+0',lines[0])
        if match is None:
            continue
        if len(lines)<2 or re.match(r'(?:SP|[SPDFGHI])\s+\d+\s+[-+\d.]',lines[1]) is None:
            continue  # ECP section, not an orbital-basis block.
        element=match[1].capitalize()
        if element in result:
            raise ValueError('Duplicate orbital block: '+element)
        result[element]=parse_gaussian.parse('\n'.join(lines[1:]),optimize=True)
    return result


def verify_basis(path,elements):
    basis=load_basis(path)
    details={}
    for element in elements:
        if element not in basis:
            raise ValueError('Canonical 3F12- has no '+element+' block; no fallback is permitted.')
        shells=basis[element]
        functions={str(l):sum(len(s[1])-1 for s in shells if s[0]==l) for l in range(5)}
        f=[s for s in shells if s[0]==3]
        matches=False
        if element in ['C','N','O','F']:
            reference=[s for s in gto.basis.load('cc-pvtz',element) if s[0]==3]
            assert len(f)==len(reference)==1
            assert f[0][0]==reference[0][0]
            np.testing.assert_allclose(f[0][1:],reference[0][1:],rtol=0,atol=1e-12)
            matches=True
        details[element]=dict(contracted_radial_functions_by_l=functions,f_shell=f,
                              cc_pVTZ_f_matches=matches)
    return dict(canonical_sha256=CANONICAL_SHA256,available_elements=sorted(basis),
                tested_elements=details,
                hydrogen_definition='The canonical resource contains 4s and 3p contracted radial functions for H, with no d/f shell. This actual library definition is retained, not reconstructed from a shorthand basis description.',
                second_row_definition='P,S,Cl retain the two f shells in the canonical resource, explicitly selected by the user after clarification.',
                ECP_policy='Only all-electron H,C,N,O,F,P,S,Cl blocks are used for this G2 subset.')
