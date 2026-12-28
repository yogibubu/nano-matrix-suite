"""Compact the saved full cascade eigensystem; perform no new calculation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import benzonitrile  # noqa: F401  # Configure the repository's local package imports.
from matrix_trinity.targeted_polyads import _decode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    content=gzip.decompress(a.input.read_bytes())
    sha=hashlib.sha256(content).hexdigest()
    raw=json.loads(content,object_hook=_decode);del content
    r=raw['result'];r.pop('resonances',None);r.pop('report',None)
    arrays={k:np.asarray(r[k]) for k in ('states','frequencies_cm','energies_cm','deperturbed_cm','zero_point_cm')}
    arrays['identity']=np.array(raw['identity']);arrays['original_json_sha256']=np.array(sha)
    arrays['block_count']=np.array(len(r['blocks']))
    for i,b in enumerate(r['blocks']):
        arrays[f'indices_{i}']=np.asarray(b['indices'],int)
        arrays[f'h_{i}']=np.asarray(b['hamiltonian_cm'],complex)
        arrays[f'c_{i}']=np.asarray(b['eigenvectors'],complex)[:,np.asarray(b['basis_to_root'],int)]
    np.savez_compressed(a.output,**arrays)
    print('states',len(arrays['states']),'blocks',len(r['blocks']),'original_sha256',sha,flush=True)


if __name__=='__main__':main()
