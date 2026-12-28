"""Set MP2 OS=0/PBE OS=1; optionally refit tied HF/MP2 SS on frozen orbitals."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import dft,lib
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha


def statistics(error):
    return dict(n=len(error),MAE_kcal_mol=float(np.mean(abs(error))),RMSE_kcal_mol=float(np.sqrt(np.mean(error**2))),
                bias_kcal_mol=float(np.mean(error)),max_abs_kcal_mol=float(max(abs(error))))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('benchmark',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    lib.num_threads(8)
    path=args.benchmark/'dh_equal_exchange_parallel_fit/result.json'
    joint=json.loads(path.read_text());validation=json.loads((path.parent/'native_validation.json').read_text())
    assert validation['status']=='PASS' and validation['fit_sha256']==sha(path)
    previous=json.loads((args.benchmark/'dh_x50_ss50_enthalpy/result.json').read_text())
    rows=joint['rows'];base=np.array([r['baseline_DeltaHf'] for r in rows]);target=np.array([r['target_DeltaHf'] for r in rows]);response=np.array([r['response_DeltaHf'][0] for r in rows])
    optimum=float(response@(target-base)/(response@response));bounded=float(np.clip(optimum,0,1));fits=[]
    for label,a in [('fixed50',.5),('refit_free',optimum),('refit_bounded',bounded)]:
        prediction=base+a*response;error=prediction-target
        result=dict(label=label,HF_exchange=a,MP2_parallel=a,MP2_antiparallel=0.,PBE_exchange=1-a,PBE_parallel=1-a,PBE_antiparallel=1.,
                    statistics=statistics(error),predictions=[dict(molecule=r['molecule'],DeltaHf=float(v),error_kcal_mol=float(e)) for r,v,e in zip(rows,prediction,error)])
        if label=='refit_free':
            np.testing.assert_allclose(response@error,0,rtol=0,atol=1e-7)
            leverage=response**2/(response@response);result['leave_one_out_statistics']=statistics(error/(1-leverage))
        fits.append(result)
    checks=[]
    for a in sorted(set([.5,bounded])):
        for name in ['N','H2O','N2']:
            point=joint['points'][name];old=previous['points'][name]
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
            checks.append(dict(HF_exchange=a,species=name,error_hartree=abs(native-expected),checkpoint_unchanged=True))
    result=dict(request=dict(driver_sha256=sha(Path(__file__)),joint_sha256=sha(path),HF_equals_MP2_parallel=True,MP2_antiparallel=0.,
                             PBE_antiparallel=1.,criterion='Same 55 formation enthalpies, equal-weight squared errors',
                             orbital_source=joint['request']['orbital_source'],orbital_optimization=False,no_MC_training=True),
                host=platform.node(),fits=fits,native_checks=checks,native_max_error_hartree=max(c['error_hartree'] for c in checks),status='PASS',
                comparison_joint_fit=joint['fits'][0],
                limitation='Frozen-orbital constrained DH energy comparison. Antiparallel correlation is retained in PBE; only its MP2 component is zero. No independent external validation or refitted orbitals.')
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    for f in fits:print(f['label'],f['HF_exchange'],f['statistics'],f.get('leave_one_out_statistics'),flush=True)


if __name__=='__main__':main()
