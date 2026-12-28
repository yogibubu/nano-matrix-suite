"""Finite, restart-safe S2 low-window basis-control sequence on Oracle.

Wait for the two already launched controls, then reuse their checkpoints.
This is a bounded dependency chain, not a recurring monitor. All numerical
operations call the existing case drivers and shared nano-MATRIX owners.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028')
FIT=ROOT/'complete-conditional-bath-v4'


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    start=time.monotonic()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
    def run(launcher,*args):
        subprocess.run([sys.executable,str(ROOT/launcher),*args],env=env,check=True)
    def wait_record(directory,name):
        path=FIT/directory/(name+'.json')
        while not path.exists():
            if time.monotonic()-start>3600:raise TimeoutError('One-hour prerequisite wait budget exceeded')
            time.sleep(15)
        row=json.loads(path.read_text())
        if max(row['original_operator_residuals_cm'])>.001:
            raise ValueError('Prerequisite original Hamiltonian residual failed')
    def optical(directory,total):
        run('launch-complete-optical.py','--bath-total',str(total),
            '--input-directory',directory,'--maximum-HO-degree','64')
        report=json.loads((FIT/f'optical-bath{total}-{directory}'/'result.json').read_text())
        if not all(case['passed'] for case in report['cases']):
            raise ValueError('Optical transfer failed')
    wait_record('basis-contracted32-bath4-v1','active32-bath4')
    optical('basis-contracted32-bath4-v1',4)
    wait_record('basis-weighted-q5-E3000-v1','active24-bath5')
    optical('basis-weighted-q5-E3000-v1',5)
    for label in ('q6-E3000','q6-E4000'):
        run('launch-complete-vci.py','--weighted-extension',label)
        optical('basis-weighted-'+label+'-v1',6)
        run('check_s2_basis_convergence.py')
    run('check_s2_basis_convergence.py')
    print('Finite basis-control sequence completed; inspect basis-convergence.json for criteria.',flush=True)


if __name__=='__main__':main()
