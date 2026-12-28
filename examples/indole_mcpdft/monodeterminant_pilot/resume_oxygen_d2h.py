"""User-authorized D2h resumption of O; preserve all completed pilot points."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import dft,gto,lib,scf
from spin_pbe_scf import make_eval_xc

HA_KCAL=627.5094740631


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('pilot',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    parent_file=args.pilot/'result.json'
    parent=json.loads(parent_file.read_text())
    checkpoint=args.pilot/'O/PBE20_C80SS_100OS/scf.chk'
    original=lib.chkfile.load_mol(str(checkpoint))
    stored=lib.chkfile.load(str(checkpoint),'scf')
    args.output.mkdir(parents=True,exist_ok=True)
    request=dict(driver_sha256=sha(Path(__file__)),functional_sha256=sha(Path(__file__).with_name('spin_pbe_scf.py')),
                 parent_report_sha256=sha(parent_file),resumed_checkpoint_sha256=sha(checkpoint),
                 authorized_change='User explicitly approved D2h symmetry for O; all other model/basis/grid/convergence settings unchanged.',
                 symmetry='D2h',grids_level=4,scf_conv_tol=1e-10,max_scf_cycles=100)
    assert request['functional_sha256']==parent['request']['functional_sha256']
    identity=args.output/'request.json'
    if identity.exists(): assert json.loads(identity.read_text())==request
    else: identity.write_text(json.dumps(request,indent=2))
    mol=gto.M(atom='O 0 0 0',basis=original.basis,spin=2,charge=0,symmetry='D2h',
              max_memory=16000,verbose=4,output=str(args.output/'native.log'))
    np.testing.assert_allclose(mol.intor('int1e_ovlp'),original.intor('int1e_ovlp'),rtol=0,atol=1e-14)
    mf=dft.UKS(mol)
    mf.xc='HF'
    mf.define_xc_(make_eval_xc(.2,.8,1.),xctype='GGA',hyb=.2)
    mf.grids.level=4
    mf.conv_tol=1e-10
    mf.max_cycle=100
    mf.chkfile=str(args.output/'scf.chk')
    point_file=args.output/'oxygen_result.json'
    if point_file.exists():
        oxygen=json.loads(point_file.read_text())
        assert oxygen['converged']
    else:
        initial=scf.uhf.make_rdm1(stored['mo_coeff'],stored['mo_occ'])
        energy=mf.kernel(dm0=initial)
        assert mf.converged,'Retain D2h checkpoint; do not aggregate an unconverged atom.'
        dm=mf.make_rdm1()
        overlap=mf.get_ovlp()
        electron_count=float(np.einsum('ij,ji->',dm.sum(axis=0),overlap))
        np.testing.assert_allclose(electron_count,8,rtol=0,atol=1e-7)
        fock=mf.get_fock(dm=dm)
        residual=max(np.linalg.norm(f@d@overlap-overlap@d@f) for f,d in zip(fock,dm))
        assert residual<1e-4
        oxygen=dict(name='O',model='PBE20_C80SS_100OS',parameters=parent['request']['models']['PBE20_C80SS_100OS'],
                    custom=False,energy_hartree=float(energy),converged=True,electrons=electron_count,
                    spin_2Ms=2,spin_square=float(mf.spin_square()[0]),fock_commutator_norm=float(residual),
                    basis_functions=mol.nao_nr(),checkpoint_sha256=sha(mf.chkfile),checkpoint_path=mf.chkfile,
                    symmetry='D2h',resumption_request=request)
        point_file.write_text(json.dumps(oxygen,indent=2))
    report=copy.deepcopy(parent)
    assert report['scf_results']['PBE20_C80SS_100OS']['O'] is None
    report['scf_results']['PBE20_C80SS_100OS']['O']=oxygen
    for row in report['atomization_rows']:
        name=row['molecule']
        record=report['request']['geometry_and_thermochemistry_records'][name]
        from ase import Atoms
        elements=Atoms(record['symbols']).get_chemical_symbols()
        for model in report['request']['models']:
            atomic=sum(report['scf_results'][model][e]['energy_hartree'] for e in elements)
            atomization=(atomic-report['scf_results'][model][name]['energy_hartree'])*HA_KCAL
            row[model]=dict(atomization_kcal_mol=atomization,error_kcal_mol=atomization-row['reference_atomization_kcal_mol'])
    for model in report['request']['models']:
        errors=np.array([r[model]['error_kcal_mol'] for r in report['atomization_rows']])
        report['statistics'][model]=dict(MAE_kcal_mol=float(np.mean(abs(errors))),RMSE_kcal_mol=float(np.sqrt(np.mean(errors**2))),
                mean_signed_error_kcal_mol=float(np.mean(errors)),max_absolute_error_kcal_mol=float(np.max(abs(errors))))
    report['statistics_common_molecules']=list(report['planned_molecules'])
    report['oxygen_resumption']=request
    report['limitation']+=' The modified-correlation O atom alone used user-approved D2h symmetry; AO basis, grid and convergence criteria were unchanged.'
    assert sha(checkpoint)==request['resumed_checkpoint_sha256']
    (args.output/'result_with_d2h_oxygen.json').write_text(json.dumps(report,indent=2))
    print('D2h O complete',oxygen['energy_hartree'],oxygen['fock_commutator_norm'],flush=True)
    print('Complete seven-molecule statistics',json.dumps(report['statistics']),flush=True)


if __name__=='__main__':
    main()
