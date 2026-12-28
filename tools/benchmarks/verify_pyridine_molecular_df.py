"""Match the isolated response kernel to the contact calculation, without SCF."""
import json
from pathlib import Path
import platform
import time

import numpy as np


def main(folder):
    if platform.node() not in {'oracle.sns.it', 'neo.sns.it'}:
        raise RuntimeError('Electronic response requires an authorized remote host')
    from pyscf import dft, lib, scf
    from matrix_pyscf.damped_response import PySCFIterativePolarizability
    lib.num_threads(4)
    reference = json.loads((folder/'reference.json').read_text())
    for band in reference['wilson']:
        for side in ('minus', 'plus'):
            source = folder/'molecule'/f'{band}-{side}'
            target = folder/'molecule-native-df'/f'{band}-{side}'
            target.mkdir(parents=True, exist_ok=True)
            if (target/'response.json').exists():
                continue
            start = time.monotonic()
            checkpoint = source/'scf.chk'
            mol = scf.chkfile.load_mol(str(checkpoint))
            values = scf.chkfile.load(str(checkpoint), 'scf')
            geometry = json.loads((source/'geometry.json').read_text())
            if np.max(abs(mol.atom_coords(unit='Angstrom')
                          - geometry['coordinates_angstrom'])) > 1e-10:
                raise ValueError('The preserved molecular SCF has a different geometry')
            mol.verbose = 0
            mol.max_memory = 12000
            mf = dft.RKS(mol).density_fit()
            mf.xc = 'CAM-B3LYP'
            mf.grids.level = 4
            mf.small_rho_cutoff = 0
            mf.__dict__.update(values)
            mf.converged = True
            mf.grids.build(with_non0tab=True)
            evaluator = PySCFIterativePolarizability(mf, tolerance=1e-9)
            response = evaluator.record(laser_nm=reference['laser_nm'],
                                        damping_hartree=reference['damping_hartree'])
            previous = json.loads((source/'response.json').read_text())
            old = np.asarray(previous['tensor_au'])
            new = np.asarray(response['tensor_au'])
            relative = float(np.linalg.norm(new-old)/np.linalg.norm(old))
            response.update(energy_hartree=float(mf.e_tot), resumed_scf=True,
                            scf_cycles=0, electronic_contact=False,
                            elapsed_seconds=time.monotonic()-start,
                            conventional_kernel_relative_difference=relative)
            temp = target/'response.json.tmp'
            temp.write_text(json.dumps(response, indent=2)+'\n')
            temp.replace(target/'response.json')
            print(band, side, 'MOLECULAR_NATIVE_DF_COMPLETE', relative,
                  response['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    import sys
    main(Path(sys.argv[1]))
