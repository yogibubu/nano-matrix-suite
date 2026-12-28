"""G2-1 common subset supported by the unmodified canonical MATRIX 3F12-."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

from ase import Atoms
from ase.data import g2,g2_1

import run_g2_subset as pilot
from packaged_3f12 import load_basis,verify_basis


def main():
    p=argparse.ArgumentParser()
    p.add_argument('basis',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    available=load_basis(args.basis)
    molecules=[]
    omitted=[]
    for name in g2_1.molecule_names:
        missing=sorted(set(Atoms(g2.data[name]['symbols']).get_chemical_symbols())-set(available))
        if missing: omitted.append(dict(molecule=name,missing_elements=missing))
        else: molecules.append(name)
    atoms=sorted({e for n in molecules for e in Atoms(g2.data[n]['symbols']).get_chemical_symbols()})
    assert set(atoms)=={'H','C','N','O','F','P','S','Cl'}
    manifest=dict(wrapper_sha256=pilot.sha(Path(__file__)),pipeline_sha256=pilot.sha(pilot.__file__),
                  basis_validation=verify_basis(args.basis,atoms),molecules=molecules,omitted=omitted,
                  policy='Canonical resource unchanged, explicitly selected by user. No missing-element substitution; both models retain 100% PBE correlation.')
    args.output.mkdir(parents=True,exist_ok=True)
    identity=args.output/'basis_subset_manifest.json'
    if identity.exists(): assert json.loads(identity.read_text())==manifest
    else: identity.write_text(json.dumps(manifest,indent=2))
    print('Canonical 3F12- common subset:',len(molecules),'molecules;',len(omitted),'omitted for missing elements.',flush=True)
    pilot.MOLECULES=tuple(molecules)
    pilot.ATOMS=tuple(atoms)
    pilot.MODELS={m:pilot.MODELS[m] for m in ['PBE0','PBE20_C100']}
    sys.argv=[pilot.__file__,str(args.basis),str(args.output),'--basis-label','3F12-']
    pilot.main()


if __name__=='__main__':
    main()
