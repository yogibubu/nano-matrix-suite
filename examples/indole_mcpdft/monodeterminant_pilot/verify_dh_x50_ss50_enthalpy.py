"""Native spin-DFA energy checks at the fitted HF50/SS50 OS coefficient."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from pyscf import dft, lib
from spin_pbe_scf import make_eval_xc
from run_g2_subset import sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('benchmark',type=Path)
    args = parser.parse_args()
    assert platform.system() == 'Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip() == 'Mac15,14'
    lib.num_threads(8)
    path = args.benchmark/'dh_x50_ss50_enthalpy/result.json'
    result = json.loads(path.read_text())
    b = result['fits'][0]['MP2_antiparallel']; checks = []
    for name in ['N','H2O','N2']:
        point = result['points'][name]
        chk = args.benchmark/'standard_pbe0_dh_control'/name/'scf.chk'
        before = sha(chk)
        assert before == point['checkpoint_sha256']
        mol = lib.chkfile.load_mol(str(chk)); mol.verbose = 0
        mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
        mf.__dict__.update(lib.chkfile.load(str(chk),'scf'))
        mf.converged = True; mf.grids.level = 4; mf.xc = 'HF'
        mf.define_xc_(make_eval_xc(.5,.5,1-b),xctype='GGA',hyb=.5)
        native = float(mf.energy_tot(dm=mf.make_rdm1()))+.5*point['MP2_ss']+b*point['MP2_os']
        expected = point['baseline_bos0_hartree']+b*point['response_hartree']
        np.testing.assert_allclose(native,expected,rtol=0,atol=1e-8)
        assert sha(chk) == before
        checks.append(dict(species=name,spin_2Ms=mol.spin,error_hartree=abs(native-expected),checkpoint_unchanged=True))
    out = dict(status='PASS',driver_sha256=sha(Path(__file__)),fit_sha256=sha(path),host=platform.node(),
               checks=checks,max_error_hartree=max(c['error_hartree'] for c in checks),orbital_optimization=False)
    (path.parent/'native_validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
