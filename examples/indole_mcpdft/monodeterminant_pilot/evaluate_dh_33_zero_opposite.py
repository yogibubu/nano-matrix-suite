"""User-selected 33% HF/MP2 SS, zero MP2 OS on the verified frozen orbitals."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import dft,lib
from fit_dh_zero_opposite import statistics
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha


def main():
    p=argparse.ArgumentParser();p.add_argument('benchmark',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    source=args.benchmark/'dh_equal_exchange_parallel_fit/result.json'
    joint=json.loads(source.read_text());prior=json.loads((args.benchmark/'dh_x50_ss50_enthalpy/result.json').read_text())
    check=json.loads((source.parent/'native_validation.json').read_text())
    assert check['status']=='PASS' and check['fit_sha256']==sha(source)
    a=.33;predictions=[]
    for r in joint['rows']:
        value=r['baseline_DeltaHf']+a*r['response_DeltaHf'][0]
        predictions.append(dict(molecule=r['molecule'],DeltaHf=value,error_kcal_mol=value-r['target_DeltaHf']))
    errors=np.array([r['error_kcal_mol'] for r in predictions]);checks=[]
    for name in ['N','H2O','N2']:
        point=joint['points'][name];old=prior['points'][name]
        chk=args.benchmark/'standard_pbe0_dh_control'/name/'scf.chk'
        assert sha(chk)==point['checkpoint_sha256']
        mol=lib.chkfile.load_mol(str(chk));mol.verbose=0
        mf=dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.__dict__.update(lib.chkfile.load(str(chk),'scf'));mf.converged=True;mf.grids.level=4;mf.xc='HF'
        mf.define_xc_(make_eval_xc(a,1-a,1.),xctype='GGA',hyb=a)
        native=float(mf.energy_tot(dm=mf.make_rdm1()))+a*old['MP2_ss']
        expected=point['baseline_a0_b0_hartree']+a*point['response_hartree'][0]
        np.testing.assert_allclose(native,expected,rtol=0,atol=1e-8)
        assert sha(chk)==point['checkpoint_sha256']
        checks.append(dict(species=name,error_hartree=abs(native-expected),checkpoint_unchanged=True))
    result=dict(request=dict(driver_sha256=sha(Path(__file__)),joint_sha256=sha(source),
                             statistics_helper_sha256=sha(Path(__file__).with_name('fit_dh_zero_opposite.py')),
                             HF_exchange=.33,MP2_parallel=.33,MP2_antiparallel=0.,PBE_exchange=.67,PBE_parallel=.67,PBE_antiparallel=1.,
                             selected_by='Explicit user instruction: use 33%',orbital_source=joint['request']['orbital_source'],
                             orbital_optimization=False,parameter_fitting=False,no_MC_training=True),
                host=platform.node(),statistics=statistics(errors),predictions=predictions,native_checks=checks,
                native_max_error_hartree=max(c['error_hartree'] for c in checks),status='PASS',
                limitation='Final energy coefficients fixed at the requested 33/0; generating orbitals remain the previously verified 50%-HF standard-PBE0-DH orbitals. This is not a self-consistent 33% orbital calculation. No external validation.')
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(statistics=result['statistics'],native_max_error_hartree=result['native_max_error_hartree']),indent=2))


if __name__=='__main__':main()
