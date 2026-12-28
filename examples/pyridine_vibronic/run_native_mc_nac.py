#!/usr/bin/env python3
"""Qualify the four-state GDV reference before its native response jobs.

CI symmetry and spin determine the state assignment. The native response
jobs retain the full four-state average; no lower-root truncation is made.
"""
import hashlib
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks
from native_sa_reference import read_native_state,native_orbital_irreps,ci_symmetry_probabilities


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--reference',default='reference_matched')
    args=parser.parse_args();root=args.root
    if socket.getfqdn()!='oracle.sns.it':
        raise RuntimeError('Electronic production is restricted to the verified compute host')
    gdv=Path('/home/enzo/gaussian_versions/gdv.j32/gdv')
    reference=root/args.reference;statusfile=root/'pipeline_status.json'
    def status(value,**details):
        temp=statusfile.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(status=value,pid=os.getpid(),**details),indent=2)+'\n')
        temp.replace(statusfile)
    def run(folder,input_name,log_name):
        logfile=folder/log_name
        if logfile.exists():
            if 'Normal termination'not in logfile.read_text():
                raise RuntimeError(f'Preserve and inspect the existing native job: {logfile}')
            return
        (folder/'scratch').mkdir(exist_ok=True)
        env=dict(os.environ,GAUSS_SCRDIR=str(folder/'scratch'))
        with (folder/input_name).open('rb') as inp,logfile.open('wb') as log:
            child=subprocess.Popen(['/home/enzo/matrix/bin/matrix-gdv'],stdin=inp,stdout=log,
                stderr=subprocess.STDOUT,cwd=folder,env=env)
            (folder/'launch.json').write_text(json.dumps(dict(pid=child.pid,host=socket.getfqdn(),
                input_sha256=sha(folder/input_name)),indent=2)+'\n')
            code=child.wait()
        if code or 'Normal termination'not in logfile.read_text():
            raise RuntimeError(f'Native job requires inspection: {logfile}')
    try:
        status('WAITING_FOR_FOUR_STATE_REFERENCE')
        while True:
            text=(reference/'reference.log').read_text()
            if 'Error termination'in text:
                raise RuntimeError('Reference stopped; preserve its checkpoint')
            if 'Normal termination'in text:break
            time.sleep(15)
        controls=re.findall(r'MATRIX MC energies state=\s*(\d+)\s+tPBE/tPBE0/ours=([^\n]+)',text)
        energies={int(number):[float(x)for x in values.split()]for number,values in controls}
        if sorted(energies)!=[1,2,3,4] or any(len(v)!=3 for v in energies.values()):
            raise RuntimeError('Four individually evaluated MC states are required')
        records=[read_native_state(reference/f'matrix_mc_state_{i:03d}.dat')for i in range(1,5)]
        for i,r in enumerate(records,1):
            if (r['state'],r['nstates'],r['ncas'],r['ne'])!=(i,4,7,4):
                raise RuntimeError('The CAS(8,7) four-state reference must remain unchanged')
            if abs(r['weight']-.25)>1e-14:
                raise RuntimeError('The four-state common weights have changed')
            np.testing.assert_allclose(r['mo'],records[0]['mo'],atol=1e-12,rtol=0)
        # This native Guess=Only pass labels existing orbitals; it performs
        # neither SCF iterations nor a new CAS optimization.
        symmetry=root/'orbital_symmetry_full';symmetry.mkdir(exist_ok=True)
        inp=f'''%OldChk={reference}/SA.chk
%Chk=symmetry.chk
%NProcShared=4
%Mem=4GB
#p HF/ChkBasis Geom=AllCheck Guess=(Read,Only) Int=NoBasisTransform IOp(4/9=104)

'''
        path=symmetry/'job.gjf'
        if path.exists()and path.read_text()!=inp:raise RuntimeError('Preserve the previous symmetry pass')
        path.write_text(inp);status('QUALIFYING_NATIVE_STATE_SYMMETRIES')
        run(symmetry,'job.gjf','job.log')
        fchk=symmetry/'symmetry.fchk'
        if not fchk.exists():
            subprocess.run([str(gdv/'formchk'),str(symmetry/'symmetry.chk'),str(fchk)],check=True,
                capture_output=True,text=True)
        blocks=_read_fchk_blocks(fchk);n=records[0]['n']
        mo=np.array(blocks['Alpha MO coefficients']).reshape(n,n,order='F')
        np.testing.assert_allclose(mo,records[0]['mo'],atol=5e-8,rtol=1e-8)
        labels=native_orbital_irreps((symmetry/'job.log').read_text(),n)
        active=labels[17:24];assignment={};details={}
        for r in records:
            p=ci_symmetry_probabilities(r['ci'],r['strings'],active)
            name=max(p,key=p.get)
            if p[name]<.9999 or name in assignment:
                raise RuntimeError('Distinct symmetry-pure target roots are required; do not infer them from energy order')
            assignment[name]=r['state']
            details[r['state']]=dict(symmetry_probabilities=p,CAS_energy_hartree=r['energy_hartree'],
                MC_energy_hartree=energies[r['state']][2],spin_squared=r['s2'])
        if set(assignment)!={'A1','B1','A2','B2'}or assignment['A1']!=1:
            raise RuntimeError('The reference does not contain the four requested electronic states')
        report=dict(status='SPIN_AND_CI_SYMMETRY_VERIFIED',root_by_irrep=assignment,
            states=details,active_orbital_irreps=active,reference_checkpoint_sha256=sha(reference/'SA.chk'),
            reference_log_sha256=sha(reference/'reference.log'),
            state_export_sha256={f'{i:03d}':sha(reference/f'matrix_mc_state_{i:03d}.dat')for i in range(1,5)},
            nuclear_field='H20 VG; common S0 harmonic field, no excited Hessian replacement')
        (root/'reference_qualification.json').write_text(json.dumps(report,indent=2)+'\n')
        control=root/'MC_VG_control/comparison.json'
        if not control.exists():
            status('PREPARING_MATCHED_MC_VG_CONTROL',reference=report)
            subprocess.run([sys.executable,str(root/'recenter_vg_control.py'),str(root),
                '/local/scratch/home/enzo/pyridine-gdv-h20-vibronic-20261225/analysis_exports'],check=True)
        # Native L1003 uses IState both for its selected state and the upper
        # bound of the state-average response. Keep it at four. Lowering it
        # to three would omit the fourth state's orbital response.
        if assignment['A2']!=4:
            raise RuntimeError('The native highest-root response does not provide both requested A2 pairs')
        jobs=[]
        for other in [assignment['B1'],assignment['B2']]:
            folder=root/f'nac_{other}_4';folder.mkdir(exist_ok=True)
            text=f'''%OldChk={reference}/SA.chk
%Chk=NAC.chk
%Rwf=NAC.rwf
%NProcShared=16
%Mem=128GB
#p CAS(8,7,NRoot=4,StateAverage,FullDiag,Conver=8,MaxCycles=60)/ChkBasis Geom=AllCheck Guess=Read NoSymm Int=NoBasisTransform Force IOp(10/10={100005+1000*other},10/28=4)

0.25 0.25 0.25 0.25

'''
            path=folder/'job.gjf'
            if path.exists()and path.read_text()!=text:raise RuntimeError('Preserve the existing response input')
            path.write_text(text)
            route='#p '+text.split('#p ',1)[1].split('\n\n',1)[0]
            check=subprocess.run([str(gdv/'testrt'),route],capture_output=True,text=True)
            (folder/'route.log').write_text(check.stdout+check.stderr)
            if check.returncode or 'Error termination'in check.stdout:raise RuntimeError('Native route rejected')
            jobs.append((other,folder))
        status('NATIVE_A2_NACS_RUNNING',pairs=[[i,4]for i,_ in jobs],reference=report)
        with ThreadPoolExecutor(max_workers=2)as executor:
            completed=list(executor.map(lambda job:run(job[1],'job.gjf','job.log'),jobs))
        for other,folder in jobs:
            if 'Derivative Coupling'not in (folder/'job.log').read_text():
                raise RuntimeError('Native derivative coupling was not written')
        status('REQUESTED_A2_NATIVE_PAIRS_COMPLETE',reference=report,
            pairs=[[i,4]for i,_ in jobs],
            spectrum_ready=False,reason='Native units, signs and nuclear spectral convergence require analysis',
            direct_B1_B2_pair_included=False)
    except Exception as exc:
        status('PRESERVED_FOR_INSPECTION',error=str(exc));raise


if __name__=='__main__':main()
