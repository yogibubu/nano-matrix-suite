"""Finite authorized revDSD/3F12- fluoroethylene reference on MAC-STUDIO.

No laptop execution. Subsequent finite acquisition requires a full-rank,
frozen Hermite design; no electronic DVR sampling or automatic enrichment.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_core import (CalculationResources,build_calculation_launch_plan,
    authorize_calculation_launch,write_calculation_authorization_bundle)

BASIS_SHA256='82ae7c0786a63b0cc3dad44c54894ff3afc2afcedac6b1afa8177fe9345c499a'
METHOD='#p revDSDPBEP86D3 Gen Pseudo=Read SCF=(Conver=10) Int=SuperFineGrid'
ATOMS=('C','C','F','H','H','H')


def write_frozen(path,value):
    text=json.dumps(value,sort_keys=True,indent=2)+'\n'
    if path.exists() and path.read_text()!=text:raise ValueError('frozen plan changed: '+str(path))
    path.write_text(text)


def execute(root,name,route,geometry='',old=None,*,prepared_input=None,authorized_by=None):
    require_compute_host()
    import fcntl
    lock=(root/(name+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    basis=(root/'3F12red.gbs').read_text()
    if hashlib.sha256((root/'3F12red.gbs').read_bytes()).hexdigest()!=BASIS_SHA256:
        raise ValueError('packaged 3F12- basis fingerprint changed')
    inp=root/(name+'.gjf');chk=root/(name+'.chk');log=root/(name+'.log');fchk=root/(name+'.fchk')
    normal=log.exists() and 'Normal termination of Gaussian' in log.read_text(errors='replace')[-4000:]
    if normal:
        if not fchk.exists():
            subprocess.run(['/Users/vincenzobarone/Documents/gdv.j32+/formchk',str(chk),str(fchk)],check=True,stdout=subprocess.DEVNULL)
        print('RESUME completed',name,flush=True);return chk
    if log.exists() and chk.exists():
        raise RuntimeError('unfinished Gaussian checkpoint preserved; inspect before explicit checkpoint continuation: '+name)
    header=(f'%oldchk={old}\n' if old else '')+f'%chk={chk}\n%nprocshared=8\n%mem=16GB\n'
    separator='\n' if old and not geometry else '\n\n'
    text=header+route+'\n\nFluoroethylene HW H31 finite molecular campaign\n\n0 1\n'+geometry+separator+basis+'\n'
    if prepared_input is not None:
        text=Path(prepared_input).read_text()
    if inp.exists() and inp.read_text()!=text:raise ValueError('existing input changed: '+name)
    inp.write_text(text)
    plan=build_calculation_launch_plan(backend='gdv',input_path=inp,
        command=['/Users/vincenzobarone/bin/matrix-gdv'],
        resources=CalculationResources(process_count=1,threads_per_process=8,memory_per_job_gb=16),
        workdir=root,host=platform.node())
    auth=authorize_calculation_launch(plan,approved_plan_sha256=plan.sha256,
        authorized_by=authorized_by or 'Vincenzo Barone: procedi col fluoroetilene, 20 November 2026; preceding revDSD/3F12- MAC-STUDIO instruction')
    bundle=write_calculation_authorization_bundle(root/(name+'.authorization.json'),plan,auth)
    scratch=root/'scratch'/name;scratch.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'MATRIX_CALCULATION_AUTHORIZATION_BUNDLE':str(bundle),'GAUSS_SCRDIR':str(scratch)}
    status=dict(name=name,status='running',host=require_compute_host(),launch_plan_sha256=plan.sha256,
        input=str(inp),log=str(log),checkpoint=str(chk),frozen_campaign_plan='campaign_plan.json')
    state=root/(name+'.status.json');state.write_text(json.dumps(status,indent=2)+'\n')
    start=time.monotonic();print('START',name,flush=True)
    with inp.open() as source,log.open('w') as output:
        result=subprocess.run(plan.command,stdin=source,stdout=output,stderr=subprocess.STDOUT,cwd=root,env=env)
    normal='Normal termination of Gaussian' in log.read_text(errors='replace')[-4000:]
    status.update(status='completed' if result.returncode==0 and normal else 'failed',
        returncode=result.returncode,seconds=time.monotonic()-start)
    state.write_text(json.dumps(status,indent=2)+'\n')
    if status['status']!='completed':raise RuntimeError('Gaussian job failed; checkpoint preserved: '+name)
    subprocess.run(['/Users/vincenzobarone/Documents/gdv.j32+/formchk',str(chk),str(fchk)],check=True,stdout=subprocess.DEVNULL)
    print('COMPLETED',name,status['seconds'],flush=True)
    return chk


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host()
    if platform.system()!='Darwin':raise SystemExit('native Gaussian reference currently requires verified MAC-STUDIO')
    root=a.campaign.resolve();root.mkdir(parents=True,exist_ok=True)
    policy=dict(schema='matrix.fluoroethylene.finite_field_campaign.v1',date='2026-11-20',
        molecule='CH2=CHF',atoms=ATOMS,normal_modes=12,host=host,hardware_model='Mac15,14',
        method='revDSDPBEP86D3',basis='3F12-',basis_sha256=BASIS_SHA256,
        user_instruction='procedi col fluoroetilene',compute_policy='Oracle or MAC-STUDIO only',
        protocol='dvr-sparse-analytic-fit.v1',maximum_reference_jobs=4,
        maximum_displaced_frequency_jobs=96,maximum_heldout_force_jobs=8,maximum_total_Gaussian_jobs=108,
        acquisition_design=dict(directions=24,antipodal=True,dimensionless_steps=[.16,.08],
            field='complete symmetry-allowed quartic PES and cubic vector DMS, using energies/gradients/Hessians/dipole Jacobians',
            gate='prove scaled Hermite design ranks and qualification before displaced acquisition'),
        maximum_simultaneous_jobs=4,threads_per_job=8,memory_gb_per_job=16,
        no_electronic_DVR_nodes=True,automatic_QM_enrichment=False,
        fit_failure='stop and report; no added points without an explicitly approved revised finite plan',
        checkpoint_policy='reuse completed jobs; preserve incomplete checkpoints',
        stage='reference optimization/frequency first; displaced point plan frozen after mode qualification')
    write_frozen(root/'campaign_plan.json',policy)
    # CCSD(T)/cc-pVQZ geometry, thesis Table 8.5; only the initial seed.
    cc=1.3253;cf=1.3428;hc=1.0801;ht=1.0790;hg=1.0809
    ac,at,bf,bg=np.deg2rad([121.39,118.93,121.91,125.32])
    xyz=np.array([[0,0,0],[0,0,cc],[cf*np.sin(bf),0,cc-cf*np.cos(bf)],
        [hc*np.sin(ac),0,hc*np.cos(ac)],[-ht*np.sin(at),0,ht*np.cos(at)],
        [-hg*np.sin(bg),0,cc-hg*np.cos(bg)]])
    geometry='\n'.join(atom+' '+' '.join(f'{v:.12f}' for v in row) for atom,row in zip(ATOMS,xyz))
    chk=execute(root,'vinyl_opt',METHOD+' Opt=(CalcHFFC,VeryTight)',geometry)
    execute(root,'vinyl_freq',METHOD+' Freq Density=Current Geom=Checkpoint Guess=Read',old=chk)
    print('REFERENCE COMPLETE',flush=True)


if __name__=='__main__':main()
