#!/usr/bin/env python3
"""Reproducible Fourier/J,K benchmark on an unequal two-rotor model."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import platform
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import (
    InternalRotorLAM, MultiTopRAMParameters, ram_multi_top_surface,
    solve_lam_basis, solve_lam_rotation, prepare_lam_rotation_workspace,
    GeneralLAMOperatorManifest, GeneralLAMOperatorTerm,
)
from matrix_rovib.lam_fit import track_lam_rotation_states


def measured(call):
    started=time.perf_counter(); value=call()
    return value,time.perf_counter()-started


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--grid',type=int,default=39)
    parser.add_argument('--lam-states',type=int,default=401)
    parser.add_argument('--J',type=int,default=12)
    parser.add_argument('--roots',type=int,default=100)
    parser.add_argument('--k-states',type=int,nargs='+',default=[6,12,18,50])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    parameters=MultiTopRAMParameters(10000.,6000.,4000.,(
        InternalRotorLAM('rotor-1',100000.,(.18,.04,0.),300000.),
        InternalRotorLAM('rotor-2',80000.,(.09,-.05,0.),150000.)))
    surface=ram_multi_top_surface(parameters,grid_sizes=(args.grid,)*2)
    manifest=GeneralLAMOperatorManifest({'VJ':.1,'pJ3':.001},(
        GeneralLAMOperatorTerm('V-J2','VJ',harmonics=(3,0),functions=('one_minus_cos','constant'),rotation_word=(0,0)),
        GeneralLAMOperatorTerm('p-J3','pJ3',harmonics=(0,0),functions=('constant','constant'),momentum_axes=(1,),rotation_word=(0,1,1)),))
    with threadpool_limits(limits=1):
        dvr,tdvr=measured(lambda:solve_lam_basis(surface,state_count=args.lam_states,primitive_basis='dvr'))
        fourier,tfourier=measured(lambda:solve_lam_basis(surface,state_count=args.lam_states))
        common=min(len(dvr.energies_MHz),len(fourier.energies_MHz))
        workspace,tworkspace=measured(lambda:prepare_lam_rotation_workspace(surface,lam_state_count=args.lam_states,operator_manifest=manifest))
        def solve(**kwargs):
            return solve_lam_rotation(surface,j_values=(args.J,),lam_state_count=args.lam_states,
                level_count=args.roots,operator_manifest=manifest,workspace=workspace,**kwargs)
        reference,tref=measured(solve)
        _,tref2=measured(solve)
        checks=[]
        for count in args.k_states:
            candidate,tprepare=measured(lambda:solve(k_contraction_states=count))
            reused,tfit=measured(lambda:solve(k_contraction_states=count,k_contractions=candidate.k_contractions))
            _,tfit2=measured(lambda:solve(k_contraction_states=count,k_contractions=candidate.k_contractions))
            mapping,diagnostic=track_lam_rotation_states(reference,candidate)
            actual=np.asarray([candidate.blocks[args.J].energies_MHz[mapping[args.J][i]] for i in range(len(reference.blocks[args.J].energies_MHz))])
            shift=actual-reference.blocks[args.J].energies_MHz
            item={'states_per_k_per_sector':count,'preparation_and_solve_seconds':tprepare,
                'frozen_solve_seconds':float(np.median([tfit,tfit2])),
                'frozen_speedup':float(np.median([tref,tref2])/np.median([tfit,tfit2])),
                'rms_eigenvalue_difference_MHz':float(np.sqrt(np.mean(shift**2))),
                'maximum_eigenvalue_difference_MHz':float(np.max(np.abs(shift))),
                'frozen_reuse_difference_MHz':float(np.max(np.abs(reused.blocks[args.J].energies_MHz-candidate.blocks[args.J].energies_MHz))),
                'overlap_diagnostics':diagnostic,'contraction':candidate.k_contractions[args.J].diagnostics}
            checks.append(item); print(json.dumps(item),flush=True)
    import matrix_rovib.lam_fourier as fourier_module
    import matrix_rovib.lam_rotation as rotation_module
    import matrix_rovib.lam_k_contraction as k_module
    import matrix_rovib.general_lam_operator as operator_module
    import matrix_rovib._iterative_roots as iterative_module
    import matrix_numerics.diagonalizer as diagonalizer_module
    import scipy
    from dataclasses import asdict
    sources=[Path(__file__),Path(fourier_module.__file__),Path(rotation_module.__file__),
        Path(k_module.__file__),Path(operator_module.__file__),Path(iterative_module.__file__),
        Path(diagonalizer_module.__file__)]
    payload={'schema':'matrix.lock.fourier_k_contraction_benchmark.v1','model':'synthetic unequal two-rotor model',
        'grid_shape':list(surface.grid_shape),'J':args.J,'requested_roots':args.roots,'requested_lam_states':args.lam_states,
        'parameters':asdict(parameters),'operator_manifest':manifest.to_dict(),
        'runtime':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
            'platform':platform.platform(),'blas_threads':1},
        'primitive':{'dvr_seconds':tdvr,'fourier_seconds':tfourier,'speedup':tdvr/tfourier,
            'maximum_eigenvalue_difference_MHz':float(np.max(np.abs(dvr.energies_MHz[:common]-fourier.energies_MHz[:common]))),
            'dvr_retained_count':len(dvr.energies_MHz),'fourier_retained_count':len(fourier.energies_MHz),
            'fourier_diagnostics':fourier.diagnostics},
        'workspace_seconds':tworkspace,'reference_cached_solve_seconds':float(np.median([tref,tref2])),
        'reference_product_dimension':len(reference.basis.energies_MHz)*(2*args.J+1),
        'checks':checks,'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'timing_note':'One BLAS thread, median of two cached solves; other host workloads may affect absolute timings. No molecular or observed-frequency adjustments.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({'primitive':payload['primitive'],'reference_cached_solve_seconds':payload['reference_cached_solve_seconds']}),flush=True)

if __name__=='__main__': main()
