"""Archive compact, unrenormalized camphor profiles and qualification."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=True)
    files=['summary.json','qualification.json','TI-FCHT.json','model.npz']
    for name in files:shutil.copyfile(a.source/name,a.destination/name)
    for label in ('zero','room','room-fine'):
        for approximation in ('FC','FCHT'):
            name=label+'-'+approximation
            with np.load(a.source/(name+'.npz')) as z:
                x=z['wavenumbers_cm'];keep=(x>=24000)&(x<=50000)
                np.savez_compressed(a.destination/(name+'.npz'),wavenumbers_cm=x[keep],
                    densities=z['densities'][:,keep],dissymmetry=z['dissymmetry'][keep],
                    dissymmetry_valid=z['dissymmetry_valid'][keep],sum_rules=z['sum_rules'])
    with np.load(a.source/'TI-FCHT.npz') as z:
        selection=np.argsort(abs(z['strengths'][2]))[-40:][::-1]
        np.savez_compressed(a.destination/'TI-top-rotatory-lines.npz',
            wavenumbers_cm=z['wavenumbers_cm'][selection],strengths=z['strengths'][:,selection],
            initial_quanta=z['initial_quanta'][selection],final_quanta=z['final_quanta'][selection])
    metadata=dict(schema='sati.camphor.publication.v1',code_commit='dd87f156',
        provenance='Approved B3LYP electronic campaign and LINK/APOC recovery; compact profile window only, no rescaling',
        full_source_files={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(a.source.glob('*')) if f.suffix in ('.npz','.json')})
    (a.destination/'source-manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (a.destination/'README.md').write_text('''# Camphor ECD, 1 November 2026

Adiabatic harmonic (1S,4S)-camphor, 75 modes, B3LYP-D3(BJ)/def2-TZVP.
Spectra retain absolute strengths and the sign of E1/M1 interference.
Profiles are cropped to 24000–50000 cm-1 for compact publication replay;
the full FFT-grid integral checks are in qualification.json.
TI-top-rotatory-lines.npz contains only the 40 largest signed lines from
the finite TI control. The 500000-transition control captures 14.6936% of
the positive E1+M1 bank norm; the published continuous profiles are complete
analytic TD results. This TI control is not a complete ECD line list.

General implementation: matrix_trinity.vibronic_gaussian and
matrix_trinity.vibronic_optical. Electronic executables are not redistributed.
The source manifest records hashes of the full remote results. Original
checkpoints remain on Oracle and are not duplicated in this compact archive.
''')


if __name__=='__main__':main()
