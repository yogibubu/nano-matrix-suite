"""Expand the demonstrated SCF pipeline to the complete 55-molecule G2-1 set.

Only original PBE0 and 20% HF exchange/full PBE correlation are compared.
Reuse identical qualified points and verification from the seven-molecule pilot.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from ase import Atoms
from ase.data import g2,g2_1

import run_g2_subset as pilot


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('basis',type=Path)
    p.add_argument('previous',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    molecules=tuple(g2_1.molecule_names)
    assert len(molecules)==55 and len(set(molecules))==55
    elements=tuple(sorted({e for name in molecules for e in Atoms(g2.data[name]['symbols']).get_chemical_symbols()}))
    previous=json.loads((args.previous/'result.json').read_text())
    assert sha(args.basis)==previous['request']['basis_sha256']
    assert sha(Path(pilot.__file__).with_name('spin_pbe_scf.py'))==previous['request']['functional_sha256']
    models={name:pilot.MODELS[name] for name in ['PBE0','PBE20_C100']}
    assert all(m['parallel']==1. and m['antiparallel']==1. for m in models.values())
    args.output.mkdir(parents=True,exist_ok=True)
    reused=[]
    for species in elements+molecules:
        for model in models:
            old=args.previous/species/model
            if not (old/'result.json').exists():
                continue
            result=json.loads((old/'result.json').read_text())
            assert result['converged'] and result['parameters']==models[model]
            assert g2.data[species]==previous['request']['geometry_and_thermochemistry_records'][species]
            assert sha(old/'scf.chk')==result['checkpoint_sha256']
            dest=args.output/species/model
            dest.mkdir(parents=True,exist_ok=True)
            for name in ['result.json','scf.chk']:
                target=dest/name
                if target.exists(): assert sha(target)==sha(old/name)
                else: shutil.copy2(old/name,target)
            reused.append(dict(species=species,model=model,source=str(old),
                               result_sha256=sha(old/'result.json'),checkpoint_sha256=sha(old/'scf.chk')))
    verification=args.previous/'verification.json'
    if not (args.output/'verification.json').exists():
        shutil.copy2(verification,args.output/'verification.json')
    manifest=dict(wrapper_sha256=sha(Path(__file__)),pipeline_sha256=sha(pilot.__file__),
                  dataset='ASE G2-1 complete molecule list',molecules=list(molecules),atoms=list(elements),
                  ASE_G2_1_source_sha256=sha(inspect.getsourcefile(g2_1)),
                  parameters_fixed=True,models=models,reused_points=reused,
                  prior_verification_sha256=sha(verification))
    identity=args.output/'expansion_manifest.json'
    if identity.exists(): assert json.loads(identity.read_text())==manifest
    else: identity.write_text(json.dumps(manifest,indent=2))
    print('G2-1 expansion: 55 molecules,',len(elements),'atoms;',len(reused),'qualified SCF points reused.',flush=True)
    pilot.MOLECULES=molecules
    pilot.ATOMS=elements
    pilot.MODELS=models
    sys.argv=[pilot.__file__,str(args.basis),str(args.output)]
    pilot.main()


if __name__=='__main__':
    main()
