"""Evaluate final DH33/0 on saved full-PBEc hybrid20 orbitals and MP2 data."""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
from pyscf import dft,lib
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha,HA_KCAL
from fit_dh_zero_opposite import statistics


def read(path):return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('benchmark',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    previous_file=args.benchmark/'dh_20_36_3f12/result.json';previous=read(previous_file)
    source_file=args.benchmark/'g2_1_3f12_extended/result.json';source=read(source_file)
    assert previous['request']['source_result_sha256']==sha(source_file)
    mp_checks=read(previous_file.parent/'independent_mp2_checks.json')
    assert mp_checks['status']=='PASS'
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),functional_helper_sha256=sha(Path(__file__).with_name('spin_pbe_scf.py')),
                 source_sha256=sha(source_file),MP2_source_sha256=sha(previous_file),HF_exchange=.33,MP2_parallel=.33,MP2_antiparallel=0.,
                 PBE_exchange=.67,PBE_parallel=.67,PBE_antiparallel=1.,generating_HF_exchange=.20,generating_PBE_correlation=1.,
                 orbital_optimization=False,parameter_fitting=False,basis=source['request']['basis'],grid_level=4,threads=8,
                 orbital_source='Reused qualified hybrid20/full-PBEc orbitals, eigenvalues and their matching conventional MP2 data')
    identity=args.output/'request.json'
    if identity.exists():assert read(identity)==request
    else:identity.write_text(json.dumps(request,indent=2)+'\n')
    points={}
    for name,old in previous['points'].items():
        chk=args.benchmark/'g2_1_3f12_extended'/name/'PBE20_C100/scf.chk'
        assert sha(chk)==old['source_checkpoint_sha256']
        output=args.output/(name+'.json')
        if output.exists():
            record=read(output);assert record['checkpoint_sha256']==sha(chk);points[name]=record;continue
        mol=lib.chkfile.load_mol(str(chk));mol.verbose=0
        mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True;mf.grids.level=4;mf.xc='0.2*HF+0.8*GGA_X_PBE,GGA_C_PBE'
        dm=mf.make_rdm1();parent=float(mf.energy_tot(dm=dm))
        np.testing.assert_allclose(parent,old['PBE20_energy_hartree'],rtol=0,atol=1e-8)
        vj,k=mf.get_jk(mol,dm)
        xhf=float(-.5*np.einsum('sij,sji->',k,dm)) if mol.spin else float(-.25*np.einsum('ij,ji->',k,dm))
        xpbe=float((mf._numint.nr_uks if mol.spin else mf._numint.nr_rks)(mol,mf.grids,'GGA_X_PBE',dm)[1])
        expected=parent+(.33-.20)*(xhf-xpbe)+.33*(old['MP2_ss']-old['PBE_ss'])
        mf.define_xc_(make_eval_xc(.33,.67,1.),xctype='GGA',hyb=.33)
        native=float(mf.energy_tot(dm=dm))+.33*old['MP2_ss']
        np.testing.assert_allclose(native,expected,rtol=0,atol=1e-8)
        assert sha(chk)==old['source_checkpoint_sha256']
        record=dict(name=name,energy_hartree=native,HF_exchange_energy=xhf,PBE_exchange_energy=xpbe,
                    native_error_hartree=abs(native-expected),checkpoint_sha256=sha(chk))
        output.write_text(json.dumps(record,indent=2)+'\n');points[name]=record
        print('HF20 ORBITAL CONTROL COMPLETE',name,flush=True)
    rows=[];records=source['request']['geometry_and_thermochemistry_records']
    for old in previous['atomization_rows']:
        name=old['molecule'];d=records[name];elements=re.findall(r'[A-Z][a-z]?',d['symbols'])
        de=(sum(points[e]['energy_hartree'] for e in elements)-points[name]['energy_hartree'])*HA_KCAL
        correction=d['ZPE']+d['thermal correction']-sum(records[e]['thermal correction'] for e in elements)
        hf=sum(records[e]['enthalpy'] for e in elements)-de+correction
        error=hf-d['enthalpy']
        np.testing.assert_allclose(error,-(de-old['reference_atomization_kcal_mol']),rtol=0,atol=1e-9)
        rows.append(dict(molecule=name,DeltaHf=hf,error_kcal_mol=error))
    result=dict(request=request,host=platform.node(),status='PASS',points=points,rows=rows,
                statistics=statistics(np.array([r['error_kcal_mol'] for r in rows])),native_max_error_hartree=max(p['native_error_hartree'] for p in points.values()),
                limitation='Final DH33/0 energy on existing self-consistent full-PBEc hybrid20 orbitals, with their matching saved MP2 amplitudes/denominators. Orbitals are not optimized for the final spin-scaled energy. No parameter refit or independent external test.')
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(result['statistics'],flush=True)


if __name__=='__main__':main()
