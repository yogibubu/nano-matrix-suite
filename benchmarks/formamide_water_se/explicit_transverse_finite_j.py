"""Checkpointed native finite-J=1 extraction in the complete saved product.

No contraction to the few reported vibrational states. The same retained VPT2
minus matched model counterterm is added as a fixed rotational tensor.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--shared-cache',type=Path,required=True)
    args=parser.parse_args()
    if os.uname().nodename not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):
        raise RuntimeError('Authorized remote compute host required')
    root=Path(os.environ['IA_CAMPAIGN_ROOT']);sys.path.insert(0,str(root))
    import run_normal_parent_active as base
    import matrix_trinity
    matrix_trinity.__path__.insert(0,str(Path(__file__).parent/'runtime/matrix_trinity'))
    import matrix_trinity.coupled_bath_galerkin as cb
    importlib.reload(cb)
    from matrix_trinity.rotational_product import product_rotation_operator
    from matrix_rovib.native_rotor import angular_momentum_operators
    from scipy.sparse.linalg import lobpcg,LinearOperator
    out=args.case/'finite_J1';out.mkdir(exist_ok=True)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    provenance=dict(case_request_sha256=sha(args.case/'request.json'),states_sha256=sha(args.case/'states.npz'),
        reference_sha256=sha(args.shared_cache/'reference.npz'),operator_sha256=sha(args.case/'coupled_operator.pkl'),
        driver_sha256=sha(__file__),new_QM=0)
    if (out/'request.json').exists() and json.loads((out/'request.json').read_text())!=provenance:
        raise ValueError('Finite-J checkpoint provenance changed')
    base.save(out/'request.json',provenance)
    if (out/'result.json').exists():return
    with (args.case/'coupled_operator.pkl').open('rb') as stream:coupled=pickle.load(stream)
    state=np.load(args.case/'states.npz');psi=state['vectors'][:,0];energy=state['energies'][0]
    ref=np.load(args.shared_cache/'reference.npz')
    fixed=ref['full_retained_tensor_MHz']-ref['counterterm_tensor_MHz']
    full=product_rotation_operator(coupled,angular_momentum_operators(1),fixed_quadratic=fixed/29979.2458)
    checkpoint=out/'states.npz'
    X=np.load(checkpoint)['vectors'] if checkpoint.exists() else np.einsum('v,rk->vrk',psi,np.eye(3)).reshape(-1,3)
    diagonal=np.maximum(np.real(full.diagonal_values)-energy,1.)
    pre=LinearOperator(full.shape,matvec=lambda x:x/diagonal,
        matmat=lambda x:x/diagonal[:,None],dtype=complex)
    for batch in range(20):
        levels,X=lobpcg(full,X,M=pre,largest=False,tol=1e-9,maxiter=100)
        order=np.argsort(levels);levels,X=levels[order],X[:,order]
        residual=np.linalg.norm(full@X-X*levels,axis=0)
        np.savez_compressed(checkpoint,vectors=X,energies_cm=levels,residuals_cm=residual)
        progress=dict(stage='finite_J1',batch=batch,residual_cm=residual.tolist(),new_QM=0)
        base.save(out/'status.json',progress);print(json.dumps(progress),flush=True)
        if residual.max()<1e-8:break
    if residual.max()>=1e-8:raise RuntimeError('Resume saved finite-J checkpoint')
    gaps=(levels-energy)*29979.2458;lo,mid,hi=gaps
    abc=np.array([mid+hi-lo,lo+hi-mid,lo+mid-hi])/2
    Be=np.linalg.eigvalsh(ref['equilibrium_tensor_MHz'])[::-1]
    overlap=np.sum(abs(np.einsum('v,vrk->rk',psi.conj(),X.reshape(len(psi),3,3)))**2,axis=0)
    quadratic=json.loads((args.case/'result.json').read_text())
    report=dict(ABC_MHz=abc,DeltaVib_MHz=abc-Be,J1_gaps_MHz=gaps,
        J1_residual_cm=residual,parent_vibrational_band_weights=overlap,
        finite_J_minus_quadratic_MHz=abc-np.array(quadratic['ABC_MHz']),new_QM=0,final_DeltaVib_ready=False,
        scope='Full saved vibrational product, J=1; no fitted spectroscopic offset',
        limitations=quadratic['limitations'])
    base.save(out/'result.json',report);print(json.dumps(report,default=lambda x:x.tolist()),flush=True)


if __name__=='__main__':main()
