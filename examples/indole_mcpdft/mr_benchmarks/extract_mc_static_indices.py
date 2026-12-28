"""Occupation diagnostics from preserved MC wavefunctions; no SCF or CASSCF."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import fci,lib
from natural_static_measure import indices,fixtures
import natural_static_measure


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser()
    for name in ['atoms','molecules','indole','output']:p.add_argument(name,type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    states={}
    def extract(key,ci,ncas,nelec,ne_total,record,wave):
        before=sha(wave)
        np.testing.assert_allclose(np.vdot(ci,ci),1,rtol=0,atol=1e-8)
        dm=fci.direct_spin1.make_rdm1s(ci,ncas,nelec)
        for d,count in zip(dm,nelec):np.testing.assert_allclose(np.trace(d),count,rtol=0,atol=1e-7)
        core=(ne_total-sum(nelec))//2
        assert 2*core+sum(nelec)==ne_total
        d=indices(dm,core=core)
        np.testing.assert_allclose(sum(d['spin_electron_counts']),ne_total,rtol=0,atol=1e-7)
        # Independent trace form of nonidempotency, before diagonalization.
        independent=.5*sum(np.trace(x-x@x).real for x in dm)
        np.testing.assert_allclose(d['I_ND'],independent,rtol=0,atol=1e-10)
        states[key]=dict(descriptor=d,ncas=ncas,nelecas=list(nelec),core=core,nelectrons=ne_total,
                         wavefunction_sha256=before,energy_record=record)
        assert sha(wave)==before
    for path in sorted(args.atoms.glob('*/*/*/result.json')):
        record=read(path);assert record['converged'];folder=path.parent;wave=folder/'wavefunction.npz'
        assert sha(wave)==record['wavefunction_sha256']
        mol=lib.chkfile.load_mol(str(folder/'scf.chk'));data=np.load(wave)
        extract('atomic/'+str(folder.relative_to(args.atoms)),data['ci'],record['ncas'],tuple(record['nelecas']),mol.nelectron,record,wave)
    for path in sorted(args.molecules.glob('*/*/result.json')):
        record=read(path);assert record['converged'];folder=path.parent
        mol=lib.chkfile.load_mol(str(folder.parent/'rhf.chk'))
        if 'shared_SA_wavefunction_sha256' in record:
            wave=folder.parent/'SA2/wavefunction.npz';assert sha(wave)==record['shared_SA_wavefunction_sha256']
            data=np.load(wave);ci=data['ci'][0 if folder.name=='A1' else 1]
        else:
            wave=folder/'wavefunction.npz';assert sha(wave)==record['wavefunction_sha256'];data=np.load(wave);ci=data['ci']
        extract('molecular/'+str(folder.relative_to(args.molecules)),ci,record['ncas'],tuple(record['nelecas']),mol.nelectron,record,wave)
    prior=read(args.indole/'spin_20_30_jun/result.json');spin=read(args.indole/'spin_pbe_controls_jun/result.json');channels=read(args.indole/'independent_spin_scaling_jun/result.json')
    reference=args.indole/'mc25_basis_active/junccpvtz';wave=reference/'wavefunction.npz'
    assert sha(wave)==prior['request']['reference_sha256'];data=np.load(wave);mol=lib.chkfile.load_mol(str(reference/'rhf.chk'))
    for i,name in enumerate(['S0','Lb','La']):
        k=spin['spin_interaction_diagnostics'][i];c=channels['on_top_channels'][i]
        record=dict(average20_energy=prior['native_average_energies_hartree'][i],Kss=k['same_spin_cumulant_interaction_hartree'],Kos=k['opposite_spin_cumulant_interaction_hartree'],Css=c['PBE_parallel'],Cos=c['PBE_antiparallel'])
        extract('indole/'+name,data['ci'][i],9,(5,5),mol.nelectron,record,wave)
    result=dict(request=dict(driver_sha256=sha(Path(__file__)),measure_sha256=sha(Path(natural_static_measure.__file__)),DOI='10.1039/C6CP03072F',primary_descriptor='I_ND/(I_ND+I_D)',
                orbital_optimization=False,source_atomic_sha256=sha(args.atoms/'result.json'),source_molecular_sha256=sha(args.molecules/'result.json')),
                host=platform.node(),fixtures=fixtures(),states=states)
    assert len(states)==31
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'occupations.json').write_text(json.dumps(result,indent=2))
    for key,s in states.items():print(key,s['descriptor']['I_ND'],s['descriptor']['static_fraction'],flush=True)


if __name__=='__main__':main()
