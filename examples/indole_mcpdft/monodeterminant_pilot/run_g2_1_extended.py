"""Complete the G2-1 comparison, reusing every canonical 3F12- point."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from ase import Atoms
from ase.data import g2,g2_1
import run_g2_subset as pilot
from extended_3f12 import load_and_verify


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('canonical',type=Path)
    parser.add_argument('previous',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    molecules=tuple(g2_1.molecule_names)
    atoms=tuple(sorted({e for n in molecules for e in Atoms(g2.data[n]['symbols']).get_chemical_symbols()}))
    basis,validation=load_and_verify(args.canonical,atoms)
    previous=json.loads((args.previous/'result.json').read_text())
    assert previous['request']['basis']=='3F12-'
    assert previous['request']['basis_sha256']==validation['canonical_sha256']
    assert len(previous['statistics_common_molecules'])==42
    assert previous['request']['functional_sha256']==pilot.sha(Path(pilot.__file__).with_name('spin_pbe_scf.py'))
    models={m:pilot.MODELS[m] for m in ['PBE0','PBE20_C100']}
    assert models==previous['request']['models']
    args.output.mkdir(parents=True,exist_ok=True)
    reused=[]
    for model,points in previous['scf_results'].items():
        for name,point in points.items():
            assert point['converged'] and point['parameters']==models[model]
            assert previous['request']['geometry_and_thermochemistry_records'][name]==g2.data[name]
            assert not (set(Atoms(g2.data[name]['symbols']).get_chemical_symbols()) & {'Li','Be','Na','Si'})
            old=args.previous/name/model
            assert pilot.sha(old/'scf.chk')==point['checkpoint_sha256']
            assert json.loads((old/'result.json').read_text())==point
            dest=args.output/name/model
            dest.mkdir(parents=True,exist_ok=True)
            for filename in ['scf.chk','result.json']:
                target=dest/filename
                if target.exists(): assert pilot.sha(target)==pilot.sha(old/filename)
                else: shutil.copy2(old/filename,target)
            reused.append(dict(name=name,model=model,checkpoint_sha256=point['checkpoint_sha256']))
    assert len(reused)==100
    verification=args.previous/'verification.json'
    dest=args.output/'verification.json'
    if dest.exists(): assert pilot.sha(dest)==pilot.sha(verification)
    else: shutil.copy2(verification,dest)
    manifest=dict(wrapper_sha256=pilot.sha(Path(__file__)),pipeline_sha256=pilot.sha(pilot.__file__),
                  previous_result_sha256=pilot.sha(args.previous/'result.json'),basis_validation=validation,
                  reused_points=reused,molecules=molecules,atoms=atoms,
                  new_scf_points=34,policy='Only 13 additional molecules and four added atomic fragments, two fixed models. All previous points preserved.')
    identity=args.output/'extension_manifest.json'
    if identity.exists(): assert json.loads(identity.read_text())==json.loads(json.dumps(manifest))
    else: identity.write_text(json.dumps(manifest,indent=2))
    print('Reused 100 qualified SCF points; 34 new SCF points planned.',flush=True)
    pilot.MOLECULES=molecules
    pilot.ATOMS=atoms
    pilot.MODELS=models
    sys.argv=[pilot.__file__,str(args.canonical),str(args.output),'--basis-label','3F12-extended']
    pilot.main()


if __name__=='__main__':
    main()
