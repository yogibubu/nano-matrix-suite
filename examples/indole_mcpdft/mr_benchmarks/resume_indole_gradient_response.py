"""Resume the approved indole qualification with a larger adjoint budget.

Functional equations and source files stay unchanged. Completed S0/Lb records
are reused by the original qualifier; only missing responses are evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np


def configure_response_iterations(owner,maximum,record_directory):
    record_directory.mkdir(exist_ok=True,parents=True)
    originals={name:getattr(owner,name) for name in ['_FrozenCoefficientGradient','_PropertyGradient']}
    for name,parent in originals.items():
        def make_class(parent,label):
            class ExtendedResponse(parent):
                def __init__(self,*args,**kwargs):
                    super().__init__(*args,**kwargs)
                    self.max_cycle=maximum
                def get_init_guess(self,bvec,Adiag,Aop,precond):
                    state=getattr(self,'state','unknown');kind=getattr(self,'kind','energy')
                    path=record_directory/f'{label}_{state}_{kind}.npz'
                    if path.exists():
                        with np.load(path,allow_pickle=False) as saved:
                            same=(saved['Lvec'].shape==bvec.shape and
                                  np.allclose(saved['rhs'],bvec,rtol=1e-10,atol=1e-12) and
                                  np.allclose(saved['diagonal'],Adiag,rtol=1e-10,atol=1e-12))
                            if same:
                                print('RESPONSE_INITIAL_GUESS',str(path),flush=True)
                                return saved['Lvec'].copy()
                    return super().get_init_guess(bvec,Adiag,Aop,precond)
                def solve_lagrange(self,*args,**kwargs):
                    result=super().solve_lagrange(*args,**kwargs)
                    converged,vector,rhs,_,diagonal=result
                    state=getattr(self,'state','unknown');kind=getattr(self,'kind','energy')
                    path=record_directory/f'{label}_{state}_{kind}.npz'
                    temporary=path.with_suffix('.building.npz')
                    np.savez_compressed(temporary,Lvec=vector,rhs=rhs,diagonal=diagonal,converged=bool(converged),max_cycle=maximum)
                    temporary.replace(path)
                    return result
            return ExtendedResponse
        setattr(owner,name,make_class(parent,name))
    return originals


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--driver',type=Path,required=True);parser.add_argument('--record',type=Path,required=True);parser.add_argument('--max-cycle',type=int,default=240)
    args,remaining=parser.parse_known_args()
    assert args.max_cycle==240, 'Use the explicitly approved response budget'
    driver=args.driver.resolve();sys.path.insert(0,str(driver.parent))
    owner=importlib.import_module('mc_pbe_gradients')
    from verify_mc_pbe_gradients import host_check
    host=host_check()
    configure_response_iterations(owner,args.max_cycle,args.record.parent/'response_vectors')
    args.record.parent.mkdir(exist_ok=True,parents=True)
    args.record.write_text(json.dumps(dict(host=host,maximum_response_iterations=args.max_cycle,functional_owner_sha256=hashlib.sha256(Path(owner.__file__).read_bytes()).hexdigest(),functional_and_tolerances_unchanged=True,reference_and_completed_state_records_preserved=True,driver=str(driver),arguments=remaining),indent=2)+'\n')
    sys.argv=[str(driver)]+remaining
    runpy.run_path(str(driver),run_name='__main__')


if __name__=='__main__':main()
