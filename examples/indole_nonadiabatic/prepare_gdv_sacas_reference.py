#!/usr/bin/env python3
"""Prepare native GDV SA-CAS at the frozen molecular vibronic S0 geometry.

The qualified archived MC orbitals supply the initial active space. Only
native Gaussian checkpoint utilities perform the transfer; no electronic
calculation is performed by this preparation script.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess

import numpy as np
from matrix_gaussian.fchk import _read_fchk_blocks


def replace_array(text,name,values):
    lines=text.splitlines(keepends=True)
    start=next(i for i,line in enumerate(lines)if line[:43].strip()==name)
    count=int(lines[start].split('N=')[1]);assert len(values)==count
    end=start+1;read=0
    while read<count:
        read+=len(lines[end].split());end+=1
    assert read==count
    rows=[''.join(f'{v:16.8E}'for v in values[i:i+5])+'\n'for i in range(0,count,5)]
    return ''.join(lines[:start+1]+rows+lines[end:])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--molecule',choices=['indole','pyridine'],default='indole')
    args=parser.parse_args()
    assert socket.getfqdn()=='oracle.sns.it'
    r=args.output
    assert not r.exists() or not any(r.iterdir()),'preserve the existing reference'
    r.mkdir(parents=True,exist_ok=True)
    molecule=args.molecule
    source=Path(f'/local/scratch/home/enzo/gdv-mcrs-20261225/references/{molecule}_exact')
    if molecule=='indole':
        ground=Path('/local/scratch/home/enzo/indole-gdv-vg-20261225/analysis_exports/S0.fchk')
        basis_source=Path('/local/scratch/home/enzo/indole-gdv-h20-20261224/assignment/state_assignment.gjf')
        expected=(449,26,9,3,5);electrons=10;requested_states=3
        labels=['S0','Lb','La']
    else:
        ground=Path('/local/scratch/home/enzo/pyridine-gdv-h20-vibronic-20261225/analysis_exports/S0_H20.fchk')
        basis_source=Path('/local/scratch/home/enzo/pyridine-gdv-h20-vibronic-20261225/S0/job.gjf')
        expected=(304,17,7,3,4);electrons=8;requested_states=4
        labels=['S0(A1)','npi(B1)','npi(A2)','pipi(B2)']
    carrier=source/'carrier.fchk';old=_read_fchk_blocks(carrier);s0=_read_fchk_blocks(ground)
    np.testing.assert_array_equal(old['Atomic numbers'],s0['Atomic numbers'])
    for key in ['Shell types','Shell to atom map']:
        np.testing.assert_array_equal(old[key],s0[key])
    def shells(fields):
        offset=0;rows={}
        for atom,angular,count in zip(fields['Shell to atom map'],fields['Shell types'],fields['Number of primitives per shell']):
            count=int(count);e=np.array(fields['Primitive exponents'][offset:offset+count])
            c=np.array(fields['Contraction coefficients'][offset:offset+count])
            keep=c!=0
            rows.setdefault((int(atom),int(angular)),[]).append(np.column_stack((e[keep],c[keep])))
            offset+=count
        return rows
    # General and segmented contractions may use different radial functions
    # spanning the identical AO space. Qualify both spans, not shell labels.
    first,second=shells(old),shells(s0);basis_errors=[]
    for key in first:
        exponents=sorted(set(float(e)for shell in first[key]+second[key]for e in shell[:,0]))
        def radial(columns):
            matrix=np.zeros((len(exponents),len(columns)))
            for j,shell in enumerate(columns):
                for exponent,coefficient in shell:
                    matrix[exponents.index(float(exponent)),j]+=coefficient
            return matrix
        x,y=radial(first[key]),radial(second[key])
        for left,right in [(x,y),(y,x)]:
            fit=np.linalg.lstsq(left,right,rcond=None)[0]
            error=np.linalg.norm(left@fit-right)/np.linalg.norm(right)
            basis_errors.append(float(error))
    with (source/'matrix_mc_state_001.dat').open()as stream:
        n,ncore,ncas,nstates,_,ne,_=map(int,stream.readline().split());stream.readline()
        values=[]
        while len(values)<n*n:
            values.extend(float(x)for x in stream.readline().split())
    assert (n,ncore,ncas,nstates,ne)==expected
    mo=np.array(values).reshape(n,n)
    seedf=r/'mc_orbital_guess.fchk';seedf.write_text(replace_array(carrier.read_text(),'Alpha MO coefficients',mo.ravel(order='F')))
    seed=r/'mc_orbital_guess.chk'
    gdv=Path('/home/enzo/gaussian_versions/gdv.j32/gdv')
    result=subprocess.run([str(gdv/'unfchk'),str(seedf),str(seed)],capture_output=True,text=True)
    (r/'unfchk.log').write_text(result.stdout+result.stderr);assert result.returncode==0
    replay=r/'mc_orbital_guess_replay.fchk'
    subprocess.run([str(gdv/'formchk'),str(seed),str(replay)],check=True,capture_output=True,text=True)
    reread=_read_fchk_blocks(replay)
    np.testing.assert_allclose(np.array(reread['Alpha MO coefficients']).reshape(n,n,order='F'),mo,atol=5e-8,rtol=1e-8)
    xyz=np.array(s0['Current cartesian coordinates']).reshape(-1,3)
    permutation=list(range(len(xyz)))
    if molecule=='pyridine':
        # The archived carrier and H20 geometry use different labels for
        # equivalent C/H atoms. Match the fixed geometries before native
        # orbital projection; a relabeling changes neither geometry nor CAS.
        permutation=[0,1,4,5,2,3,10,8,9,6,7]
        previous=np.array(old['Current cartesian coordinates']).reshape(-1,3)
        before=np.linalg.norm(previous[:,None]-previous[None,:],axis=2)
        xyz=xyz[permutation]
        after=np.linalg.norm(xyz[:,None]-xyz[None,:],axis=2)
        np.testing.assert_array_equal(np.array(s0['Atomic numbers'])[permutation],old['Atomic numbers'])
        if np.max(abs(before-after))>.05:
            raise ValueError('The preserved pyridine atom correspondence no longer matches these geometries')
    symbols={1:'H',6:'C',7:'N'}
    source_body=basis_source.read_text().split('\n0 1\n',1)[1].splitlines()
    natoms=len(s0['Atomic numbers'])
    assert not source_body[natoms].strip()
    basis_text='\n'.join(source_body[natoms+1:]).strip()+'\n\n'
    build=Path('/local/scratch/home/enzo/gdv-mcpdft-20261225/build')
    title=('Indole SA-CASSCF S0/Lb/La at the frozen vibronic S0 geometry'if molecule=='indole'
           else 'Pyridine shared SA-CASSCF reference at the frozen vibronic S0 geometry')
    inp=f'''%Subst L510 {build}/
%Subst L608 {build}/
%OldChk={seed}
%Chk=SA.chk
%Rwf=SA.rwf
%NProcShared=16
%Mem=128GB
#p CAS({electrons},{ncas},NRoot={requested_states},StateAverage,NoFullDiag,Conver=8,MaxCycles=60)/Gen 5D 7F Guess=Read NoSymm Units=Bohr Int=(Grid=199974,NoBasisTransform) ExtraLink=L608 IOp(3/74=10009,5/39=1,5/105=10,5/106=1,5/299=1,6/128=104,6/299=1)

{title}

0 1
'''+''.join(f'{symbols[int(z)]} {x[0]:.16e} {x[1]:.16e} {x[2]:.16e}\n'for z,x in zip(s0['Atomic numbers'],xyz))+'\n'+basis_text+' '.join(f'{1/requested_states:.17e}'for _ in range(requested_states))+'\n\n'
    (r/'reference.gjf').write_text(inp)
    route=' '.join(inp.split('#p ',1)[1].split('\n\n',1)[0].splitlines())
    trial=subprocess.run([str(gdv/'testrt'),'#p '+route],capture_output=True,text=True)
    (r/'reference_route.log').write_text(trial.stdout+trial.stderr)
    assert trial.returncode==0 and 'Error termination'not in trial.stdout
    report=dict(status='PREPARED',host=socket.getfqdn(),molecule=molecule,
        CAS=[electrons,ncas],weights=[1/requested_states]*requested_states,
        intended_states=labels,state_assignment='pending native CI-character verification; energy order is not an assignment',
        basis='jun-cc-pVTZ',geometry='frozen common S0 vibronic geometry',
        source_ground_fchk_sha256=hashlib.sha256(ground.read_bytes()).hexdigest(),
        source_state_file_sha256=hashlib.sha256((source/'matrix_mc_state_001.dat').read_bytes()).hexdigest(),
        seed_checkpoint_sha256=hashlib.sha256(seed.read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(inp.encode()).hexdigest(),
        guess_basis_span_maximum_relative_residual=max(basis_errors),
        target_basis_source_sha256=hashlib.sha256(basis_source.read_bytes()).hexdigest(),
        target_basis_text_sha256=hashlib.sha256(basis_text.encode()).hexdigest(),
        source_to_target_atom_index_zero_based=permutation,
        basis_transfer='native Guess=Read projection from archived MC guess to the explicit, unchanged H20 basis',
        convergence=1e-8,CI_coefficient_convergence=1e-10,maximum_cycles=60,
        optimized_geometry=False,electronic_backend='GDV only',
        initial_orbitals='qualified archived MC orbitals; native GDV projects them to the new geometry',
        MC_energy_stage='qualified L510/L608 PBE rational bridge, unchanged coefficients')
    if molecule=='indole':
        report['state_labels']=labels
    (r/'preparation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    main()
