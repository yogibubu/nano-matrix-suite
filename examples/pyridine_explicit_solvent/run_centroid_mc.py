#!/usr/bin/env python3
"""Sequential native GDV MC-PBE queue, preserving solute active spaces.

MATRIX/APOC provides AO conventions, integral overlaps and state tracking;
PySCF is used only for these integral/algebra operations, not electronic solves.
HF and state-averaged CASSCF/MC-DFT production are native GDV jobs.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
import numpy as np
from scipy.linalg import cholesky,qr,solve_triangular
from pyscf import gto,fci
from matrix_apoc.state import electronic_state_from_gaussian_fchk
from matrix_apoc.population import pyscf_molecule_from_electronic_state
from matrix_gaussian.fchk import _read_fchk_blocks
from matrix_gaussian.scf_checkpoint import read_gaussian_binary_arrays
from matrix_smith.curvilinear_tunneling import mass_eckart_align
from native_sa_reference import read_native_state
from prepare_gdv_sacas_reference import replace_array

BACKEND=str(Path.home()/'bin/gdv')
GDV_SOURCE_COMMIT='4c93f36e47dd3fc6318767acb5dd08bfcb351723'


def qualified_gdv():
    """Use the activated enhanced launcher and its matching native utilities."""
    record=json.loads(subprocess.check_output([BACKEND,'--installation'],text=True))
    if record.get('status')!='INSTALLED' or record.get('source_commit')!=GDV_SOURCE_COMMIT:
        raise RuntimeError('the activated enhanced GDV runtime is required')
    if record.get('host')!=socket.getfqdn():
        raise RuntimeError('GDV installation metadata belongs to a different host')
    return Path(record['base'])
EV=27.211386245988


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)


def admit():
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    return available>320*1024**3 and os.getloadavg()[0]<.75*os.cpu_count()


def native(work,source,logname,memory):
    log=work/logname
    if log.exists():
        if 'Normal termination' in log.read_text():return
        raise RuntimeError('preserve partial native job: '+str(work))
    qualified_gdv()
    from matrix_core import (CalculationResources,build_calculation_launch_plan,
                             require_calculation_launch_or_parent_authorization)
    plan=build_calculation_launch_plan(backend='gdv',input_path=source,
        command=(BACKEND,),resources=CalculationResources(1,8,memory),workdir=work)
    require_calculation_launch_or_parent_authorization(plan,None)
    while not admit():time.sleep(30)
    scratch=work/'scratch';scratch.mkdir(exist_ok=True)
    env=dict(os.environ,GAUSS_SCRDIR=str(scratch),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1')
    with source.open('rb') as inp,log.open('wb') as out:
        child=subprocess.Popen([BACKEND],stdin=inp,stdout=out,stderr=subprocess.STDOUT,cwd=work,env=env)
        save(work/(logname+'.launch.json'),dict(pid=child.pid,input_sha256=sha(source),host=socket.getfqdn(),memory_gb=memory))
        code=child.wait()
    if code or 'Normal termination' not in log.read_text():raise RuntimeError('native calculation incomplete: '+str(work))


def ao_context(fchk):
    """Use the demonstrated APOC signed AO-convention conversion."""
    state=electronic_state_from_gaussian_fchk(fchk);mol=pyscf_molecule_from_electronic_state(state)
    data=_read_fchk_blocks(fchk);n=int(data['Number of basis functions'])
    native=np.asarray(data['Alpha MO coefficients']).reshape(n,n,order='F')
    converted=state.mo_coefficients[0]
    transform=np.linalg.solve(native.T,converted.T).T
    permutation=np.argmax(abs(transform),axis=1)
    remainder=transform.copy();remainder[np.arange(n),permutation]=0
    if len(set(permutation))!=n or np.max(abs(remainder))>1e-7:raise ValueError('unsupported AO conversion')
    return mol,transform,data


def packet(folder,fchk):
    mol,transform,data=ao_context(fchk)
    records=[read_native_state(folder/f'matrix_mc_state_{i:03d}.dat') for i in (1,2,3)]
    first=records[0];canonical=fci.cistring.make_strings(range(first['ncas']),first['ne'])
    lookup={int(x):j for j,x in enumerate(first['strings'])};order=[lookup[int(x)] for x in canonical]
    ci=[r['ci'][np.ix_(order,order)] for r in records]
    active=transform@first['mo'][:,first['ncore']:first['ncore']+first['ncas']]
    transitions=[sum(fci.direct_spin1.trans_rdm1s(ci[0],ci[j],first['ncas'],(first['ne'],)*2)) for j in (1,2)]
    return dict(molecule=mol,active=active,transitions=transitions,records=records)


def reference_in_frame(reference,target,molecule,archived):
    old=reference['molecule'].copy();xyz=old.atom_coords();count=len(xyz)
    permutation=[0,1,4,5,2,3,10,8,9,6,7] if molecule=='pyridine' and archived else list(range(count))
    wanted=target.atom_coords()[:count][permutation];masses=old.atom_mass_list()
    aligned,rotation=mass_eckart_align(xyz,wanted,masses,return_rotation=True)
    coefficients=gto.ao_rotation_matrix(old,rotation)@reference['active']
    old.set_geom_(aligned,unit='Bohr')
    residual=np.max(abs(coefficients.T@old.intor_symmetric('int1e_ovlp')@coefficients-np.eye(coefficients.shape[1])))
    if residual>2e-6:raise ValueError('AO rotation failed independent metric covariance')
    return old,coefficients


def initial_orbitals(overlap,occupied,active,ncore):
    eigen,vectors=np.linalg.eigh(active.T@overlap@active)
    if min(eigen)<1e-8:raise ValueError('projected active space lost rank')
    active=active@vectors@np.diag(1/np.sqrt(eigen))@vectors.T
    rest=occupied-active@(active.T@overlap@occupied)
    values,u=np.linalg.eigh(rest.T@overlap@rest);selected=np.argsort(values)[-ncore:]
    if min(values[selected])<1e-8:raise ValueError('inactive occupied space lost rank')
    core=rest@u[:,selected]/np.sqrt(values[selected])
    chol=cholesky(overlap,lower=True);q,_=qr(chol.T@np.column_stack([core,active]),mode='full')
    initial=solve_triangular(chol.T,q)
    initial[:,ncore:ncore+active.shape[1]]=active
    residual=float(np.max(abs(initial.T@overlap@initial-np.eye(len(initial)))))
    if residual>1e-7:raise ValueError('initial orbitals are not metric-orthonormal')
    return initial,dict(active_projection_gram_minimum=float(min(eigen)),metric_orthonormality_residual=residual)


def prepare_initial(work,reference,molecule,archived,cas):
    GDV=qualified_gdv()
    checkpoint=work/'hf.chk';fchk=work/'hf.fchk'
    if not fchk.exists():subprocess.run([str(GDV/'formchk'),'-3',str(checkpoint),str(fchk)],check=True,capture_output=True,text=True)
    mol,transform,data=ao_context(fchk)
    faf=work/'hf.faf'
    if not faf.exists():subprocess.run([str(GDV/'formchk'),'-faf',str(checkpoint),str(faf)],check=True,capture_output=True,text=True)
    arrays=read_gaussian_binary_arrays(faf,labels=['ALPHA MO COEFFICIENTS'])
    n=mol.nao;c_native=arrays['ALPHA MO COEFFICIENTS'].values.reshape(n,n).T
    c=transform@c_native;s=mol.intor_symmetric('int1e_ovlp')
    if np.max(abs(c.T@s@c-np.eye(n)))>2e-6:raise ValueError('native MO/integral metric mismatch')
    old,active=reference_in_frame(reference,mol,molecule,archived)
    cross=gto.intor_cross('int1e_ovlp',mol,old)
    projected=np.linalg.solve(s,cross@active)
    ncore=(mol.nelectron-cas[0])//2
    initial,report=initial_orbitals(s,c[:,:mol.nelectron//2],projected,ncore)
    gaussian=np.linalg.solve(transform,initial)
    target=work/'initial.fchk';target.write_text(replace_array(fchk.read_text(),'Alpha MO coefficients',gaussian.ravel(order='F')))
    subprocess.run([str(GDV/'unfchk'),str(target),str(work/'initial.chk')],check=True,capture_output=True,text=True)
    report.update(source='completed native HF checkpoint; projected solute MC active space; native GDV checkpoint utilities',new_PySCF_electronic_solves=0)
    save(work/'initial_qualification.json',report)


def assign(reference,target,molecule,archived):
    old,active=reference_in_frame(reference,target['molecule'],molecule,archived)
    cross=active.T@gto.intor_cross('int1e_ovlp',old,target['molecule'])@target['active']
    scores=np.empty((2,2))
    for i,a in enumerate(reference['transitions']):
        for j,b in enumerate(target['transitions']):
            transformed=cross@b@cross.T
            scores[i,j]=abs(np.vdot(a,transformed))/np.sqrt(np.vdot(a,a).real*np.vdot(b,b).real)
    best=max(itertools.permutations(range(2)),key=lambda order:sum(scores[i,j] for i,j in enumerate(order)))
    margins=[float(scores[i,j]-scores[i,1-j]) for i,j in enumerate(best)]
    accepted=all(scores[i,j]>=.70 and margins[i]>=.05 for i,j in enumerate(best))
    return best,dict(scores=scores.tolist(),margins=margins,accepted=accepted)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('MC production is assigned to Oracle only')
    previous=root/'MC_queue.json'
    if previous.exists():
        saved=json.loads(previous.read_text())
        if saved.get('pid') and saved.get('status') in {'RUNNING','HF_OR_MC_RUNNING'}:
            try:
                command=subprocess.check_output(['ps','-p',str(saved['pid']),'-o','args='],text=True)
                if 'run_centroid_mc.py' in command:
                    print('A matching MC coordinator is already running; preserve it.',flush=True);return
            except subprocess.CalledProcessError:pass
    plan=json.loads((root/'campaign_plan.json').read_text());status=root/'MC_queue.json'
    cases=[]
    for molecule in ('pyridine','indole'):
        first=next(x for x in plan['cases'] if x['molecule']==molecule)
        cases.append(dict(first,id=molecule+'_vacuum',region='vacuum',cluster='',QM_water_count=0))
    cases+=plan['cases'];done=[];failures=[];references={}
    for molecule in ('pyridine','indole'):
        source=root/'references'/(molecule+'_exact')
        references[molecule]=packet(source,source/'carrier.iodata.fchk')
    for row in cases:
        work=root/row['molecule']/row['region']
        if row['cluster']:work/=row['cluster']
        work/= 'MC';work.mkdir(parents=True,exist_ok=True)
        try:
            source=work.parent/'tda_h20.gjf'
            hf=work/'hf.gjf';text=source.read_text();body=text.split('\n0 1\n',1)[1]
            # Reuse the same coordinates, all outer charges and complete basis.
            hf.write_text('%Chk=hf.chk\n%Rwf=hf.rwf\n%NProcShared=8\n%Mem=64GB\n#p HF/Gen 5D 7F NoSymm Int=NoBasisTransform SCF=(Conver=10,MaxCycle=100)'+(' Charge' if row['region']!='vacuum' else '')+'\n\nNative HF starting orbitals for the fixed MC region\n\n0 1\n'+body)
            save(status,dict(status='HF_OR_MC_RUNNING',pid=os.getpid(),case=row['id'],completed=len(done),planned=len(cases)))
            native(work,hf,'hf.log',64)
            archived=row['region']=='vacuum';reference=references[row['molecule']]
            if not (work/'initial.chk').exists():prepare_initial(work,reference,row['molecule'],archived,row['CAS'])
            inp=work/'mc.gjf'
            route=f'#p CAS({row["CAS"][0]},{row["CAS"][1]},NRoot=3,StateAverage,NoFullDiag,Conver=8,MaxCycles=60)/Gen 5D 7F Guess=Read NoSymm Int=(Grid=199974,NoBasisTransform) ExtraLink=L608'+(' Charge' if row['region']!='vacuum' else '')+' IOp(3/74=10009,5/39=1,5/105=10,5/106=1,5/299=1,6/128=104,6/299=1)'
            inp.write_text(f'%OldChk=initial.chk\n%Chk=state.chk\n%Rwf=state.rwf\n%NProcShared=8\n%Mem=256GB\n'+route+'\n\nMatched fixed-geometry MC-PBE\n\n0 1\n'+body.rstrip()+'\n\n0.33333333333333331 0.33333333333333331 0.33333333333333331\n\n')
            native(work,inp,'mc.log',256)
            target=packet(work,work/'hf.fchk');order,assignment=assign(reference,target,row['molecule'],archived)
            matches=re.findall(r'MATRIX MC energies state=\s*(\d+) tPBE/tPBE0/ours=\s*([-0-9.DEded+]+)\s+([-0-9.DEded+]+)\s+([-0-9.DEded+]+)',(work/'mc.log').read_text())
            if len(matches)!=3:raise ValueError('three completed native MC energies required')
            energies=np.array([float(x[-1].replace('D','E')) for x in matches]);labels=['npi','pipi'] if row['molecule']=='pyridine' else ['Lb','La']
            excitation={name:float((energies[j+1]-energies[0])*EV) for name,j in zip(labels,order)}
            result=dict(status='PASS' if assignment['accepted'] else 'ASSIGNMENT_REVIEW_REQUIRED',id=row['id'],excitation_energies_ev=excitation,total_energies_hartree=energies.tolist(),assignment=assignment,input_sha256=sha(inp),HF_checkpoint_sha256=sha(work/'hf.chk'),MC_checkpoint_sha256=sha(work/'state.chk'))
            if archived:
                if not assignment['accepted']:raise ValueError('vacuum state identities require review')
                references[row['molecule']]=target
                # Store the packet in physical state order for every later match.
                references[row['molecule']]['transitions']=[target['transitions'][j] for j in order]
            else:
                vacuum=json.loads((root/row['molecule']/'vacuum/MC/result.json').read_text())
                result['solvent_shifts_ev']={s:excitation[s]-vacuum['excitation_energies_ev'][s] for s in labels}
            save(work/'result.json',result);done.append(result)
        except Exception as exc:
            failures.append(dict(id=row['id'],error=str(exc)));save(work/'failure.json',failures[-1])
            if row['region']=='vacuum':
                save(status,dict(status='VACUUM_QUALIFICATION_REQUIRED',failures=failures,completed=len(done),planned=len(cases)));raise
        save(status,dict(status='RUNNING',pid=os.getpid(),completed=len(done),planned=len(cases),failures=failures))
    save(status,dict(status='COMPLETE' if not failures else 'COMPLETED_WITH_REVIEW_REQUIRED',completed=len(done),planned=len(cases),failures=failures,results=done))


if __name__=='__main__':main()
