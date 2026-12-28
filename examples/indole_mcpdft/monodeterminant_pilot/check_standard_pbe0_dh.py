"""Standard PBE0-DH reference control on the already established G2-1 setup.

50% HF exchange, 50% PBEx, 87.5% PBEc in the orbital SCF;
12.5% total MP2 correlation on those orbitals. This checks the published
functional on our basis/geometries, not an exact reproduction of its paper.
Previous production model and checkpoints are unchanged.
"""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
import pyscf
from pyscf import dft,lib,mp
from run_g2_subset import sha,HA_KCAL

XC='0.5*HF+0.5*GGA_X_PBE,0.875*GGA_C_PBE'


def main():
    p=argparse.ArgumentParser();p.add_argument('previous',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    old=json.loads((args.previous/'result.json').read_text());assert len(old['statistics_common_molecules'])==55
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),source_result_sha256=sha(args.previous/'result.json'),basis=old['request']['basis'],
                 xc=XC,MP2_coefficient=.125,functional_DOI='10.1063/1.3604569',SCF_tolerance=1e-10,max_scf_cycles=100,
                 grid_level=4,threads=8,pyscf_version=pyscf.__version__,frozen_core=0,
                 scope='Standard PBE0-DH control, same G2-1 basis/geometries/reference/spins; not an exact paper replication. Old PBE20 density is an initial guess only.')
    identity=args.output/'request.json'
    if identity.exists():assert json.loads(identity.read_text())==request
    else:identity.write_text(json.dumps(request,indent=2))
    points={}
    for name,prior in old['scf_results']['PBE20_C100'].items():
        folder=args.output/name;folder.mkdir(parents=True,exist_ok=True)
        pointfile=folder/'result.json';source=args.previous/name/'PBE20_C100/scf.chk'
        assert sha(source)==prior['checkpoint_sha256']
        if pointfile.exists():
            point=json.loads(pointfile.read_text());assert point['converged'];points[name]=point;continue
        mol=lib.chkfile.load_mol(str(source));mol.max_memory=16000
        mol.output=str(folder/'native.log');mol.stdout=open(mol.output,'w');mol.verbose=4
        reference=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        reference.__dict__.update(lib.chkfile.load(str(source),'scf'))
        seed=reference.make_rdm1()
        mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.xc=XC;mf.conv_tol=1e-10;mf.max_cycle=100;mf.grids.level=4;mf.chkfile=str(folder/'scf.chk')
        if Path(mf.chkfile).exists():
            reference.__dict__.update(lib.chkfile.load(mf.chkfile,'scf'));seed=reference.make_rdm1()
        energy=float(mf.kernel(dm0=seed));assert mf.converged
        dm=mf.make_rdm1();s=mf.get_ovlp();f=mf.get_fock(dm=dm)
        residual=max(np.linalg.norm(x@y@s-s@y@x) for x,y in zip(f,dm)) if mol.spin else np.linalg.norm(f@dm@s-s@dm@f)
        assert residual<1e-4
        count=float(np.einsum('ij,ji->',dm.sum(axis=0) if mol.spin else dm,s));np.testing.assert_allclose(count,mol.nelectron,rtol=0,atol=1e-7)
        perturbation=mp.MP2(mf);perturbation.max_memory=16000;perturbation.kernel()
        ss=float(perturbation.e_corr_ss);os=float(perturbation.e_corr_os)
        np.testing.assert_allclose(ss+os,perturbation.e_corr,rtol=0,atol=1e-10)
        final=energy+.125*(ss+os)
        point=dict(name=name,SCF_energy_hartree=energy,MP2_ss=ss,MP2_os=os,energy_hartree=final,converged=True,
                   fock_commutator_norm=float(residual),electrons=count,checkpoint_sha256=sha(Path(mf.chkfile)),spin_2Ms=mol.spin,
                   seed_checkpoint_sha256=sha(source))
        assert sha(source)==prior['checkpoint_sha256']
        pointfile.write_text(json.dumps(point,indent=2));points[name]=point
        print('STANDARD PBE0-DH COMPLETE',name,final,flush=True)
    rows=[]
    for row in old['atomization_rows']:
        name=row['molecule'];elements=re.findall(r'[A-Z][a-z]?',old['request']['geometry_and_thermochemistry_records'][name]['symbols'])
        atomization=(sum(points[e]['energy_hartree'] for e in elements)-points[name]['energy_hartree'])*HA_KCAL
        rows.append(dict(molecule=name,atomization_kcal_mol=atomization,reference_atomization_kcal_mol=row['reference_atomization_kcal_mol'],
                         error_kcal_mol=atomization-row['reference_atomization_kcal_mol']))
    errors=np.asarray([r['error_kcal_mol'] for r in rows])
    stats=dict(MAE_kcal_mol=float(np.mean(abs(errors))),RMSE_kcal_mol=float(np.sqrt(np.mean(errors**2))),bias_kcal_mol=float(np.mean(errors)),maximum_kcal_mol=float(np.max(abs(errors))))
    result=dict(request=request,host=platform.node(),points=points,rows=rows,statistics=stats)
    (args.output/'result.json').write_text(json.dumps(result,indent=2));print('STANDARD PBE0-DH BENCHMARK COMPLETE',json.dumps(stats),flush=True)


if __name__=='__main__':main()
