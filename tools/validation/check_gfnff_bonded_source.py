"""Remote-only source parity check against the unmodified upstream rab routine.

Usage: python check_gfnff_bonded_source.py REPOSITORY WORK_DIRECTORY
WORK_DIRECTORY must contain the pinned gfnff_rab.f. Requires gfortran and numpy.
Writes source-parity.json and keeps the compiled reference for reproducibility.
"""
import ctypes, hashlib, json, platform, re, socket, subprocess, sys
from pathlib import Path
if platform.system()=='Darwin':assert subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()=='Mac Studio di Vincenzo'
else:assert socket.gethostname()=='oracle.sns.it'
root=Path(sys.argv[1]);work=Path(sys.argv[2]);sys.path.insert(0,str(root/'packages/matrix-zaff/src'))
from matrix_zaff.gfnff_bonded_parameters import bonded_bond_parameters,_payload,BOHR,_element,_metal_type
assert hashlib.sha256((work/'gfnff_rab.f').read_bytes()).hexdigest()==_payload()[0]['sources']['gfnff_rab.f']['sha256']
source=(work/'gfnff_rab.f').read_text();source=source[:source.index('      subroutine gfnffrab')]
(work/'rab.f').write_text(source)
(work/'accuracy.f90').write_text('module xtb_mctc_accuracy\ninteger,parameter::wp=kind(1.d0)\nend module\n')
subprocess.run(['gfortran','-shared','-fPIC','-O0','-ffixed-line-length-none','accuracy.f90','rab.f','-o','librab.so'],cwd=work,check=True)
import numpy as np
routine=ctypes.CDLL(str(work/'librab.so')).gfnffdrab_
ptr=lambda a:a.ctypes.data_as(ctypes.c_void_p)
n=np.array([2],np.int32);npair=np.array([1],np.int32);pairs=np.array([[1],[2],[1]],np.int32,order='F')
zero=np.zeros((3,2,2),order='F');g=np.zeros((3,2,1),order='F');dcn=np.zeros((2,1),order='F')
maximum=0.;cases=0
for zi in range(1,104):
 for zj in [1,8,9,17,26,57,71,103]:
  for ci in [1,3,6,9,12]:
   cj=2.;a,b=_element(zi),_element(zj);ti,tj=_metal_type(a),_metal_type(b)
   # Independent shift construction, passed to the actual upstream rab routine.
   shift=-.110
   if ti or tj:
    shift+=sum({0:0,1:.2,2:.2,3:.05,4:.15}[v] for v in (ti,tj))
   elif 1 in (zi,zj):shift-=.05
   if min(zi,zj)>10:shift-=.11+.11*sum(z>18 for z in (zi,zj))+.06*sum(z>36 for z in (zi,zj))
   rab=np.array([shift]);at=np.array([zi,zj],np.int32);cn=np.array([ci,cj],float)
   routine(ptr(n),ptr(at),ptr(cn),ptr(zero),ptr(npair),ptr(pairs),ptr(rab),ptr(g),ptr(dcn))
   model=bonded_bond_parameters(zi,zj,ci,cj,charge_i=.8,charge_j=-.4)
   error=abs(model['r0_angstrom']-rab[0]*BOHR);maximum=max(maximum,error);cases+=1
   assert error<1.e-6,(zi,zj,ci,error)
report={'host':socket.gethostname(),'source_commit':_payload()[0]['source_commit'],'source_data_sha256':_payload()[1],
 'fortran_source_cases':cases,'maximum_r0_error_angstrom':maximum,'tolerance_angstrom':1.e-6,
 'note':'Unmodified upstream rab routine; default-real Fortran source literals round before promotion; JSON retains printed decimals.'}
(work/'source-parity.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
