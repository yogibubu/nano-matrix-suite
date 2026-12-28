"""User-approved completion: unchanged 3F12- plus full cc-pVTZ-F12 Li/Be/Na/Si."""
import hashlib
import json
from pathlib import Path

from pyscf.gto.basis import parse_gaussian
import packaged_3f12

SUPPLEMENT_SHA='7e80af6966745e579de25efe8e232bee1fd51b977a67d50b15a5288032126848'
JSON_SHA='76260203ac003d5e0a072b97fab92b4a4b209686bbf9354bf28f880e73bd967c'
ADDED={'Li':3,'Be':4,'Na':11,'Si':14}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contractions(shells):
    result=[]
    for shell in shells:
        l=shell[0]
        for column in range(1,len(shell[1])):
            entries=sorted([(float(row[0]),float(row[column])) for row in shell[1:] if float(row[column])!=0.],reverse=True)
            result.append((l,entries))
    return sorted(result)


def load_and_verify(canonical,elements):
    supplement=Path(__file__).parent/'basis_extension/cc-pVTZ-F12-Li-Be-Na-Si.gbs'
    metadata=supplement.with_suffix('.json')
    assert sha(supplement)==SUPPLEMENT_SHA and sha(metadata)==JSON_SHA
    original=packaged_3f12.load_basis(canonical)
    merged=dict(original)
    raw=json.loads(metadata.read_text())
    assert raw['name']=='cc-pVTZ-F12' and raw['version']=='0'
    details={}
    for element,z in ADDED.items():
        assert element not in original
        basis=parse_gaussian.load(str(supplement),element)
        expected=[]
        data=raw['elements'][str(z)]
        assert 'ecp_potentials' not in data
        for shell in data['electron_shells']:
            assert len(shell['angular_momentum'])==1
            expected.append([shell['angular_momentum'][0]]+[[float(e)]+[float(c[i]) for c in shell['coefficients']] for i,e in enumerate(shell['exponents'])])
        assert contractions(basis)==contractions(expected),element+' Gaussian/JSON mismatch'
        merged[element]=basis
        details[element]=dict(contracted_radial_functions_by_l={str(l):sum(len(s[1])-1 for s in basis if s[0]==l) for l in range(5)},
                              references=data['references'],gaussian_json_contractions_match=True)
    for element in original:
        assert merged[element]==original[element]
    assert set(elements)<=set(merged)
    manifest=dict(label='3F12-extended',canonical_sha256=packaged_3f12.CANONICAL_SHA256,
                  supplement_sha256=SUPPLEMENT_SHA,json_sha256=JSON_SHA,added_elements=details,
                  source='https://www.basissetexchange.org/api/basis/cc-pvtz-f12/format/gaussian94/?elements=3,4,11,14&version=0',
                  policy='Canonical blocks unchanged; full cc-pVTZ-F12 orbital blocks added only for Li,Be,Na,Si, explicitly authorized by user. No f-shell removal or ECP.',
                  canonical_loader_sha256=sha(Path(packaged_3f12.__file__)))
    return {e:merged[e] for e in elements},manifest
