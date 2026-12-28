"""Independent tensor-contraction regression for the finite mixed-jet fit."""
from pathlib import Path
from itertools import permutations
import argparse
import json
import numpy as np
from full_metric_benchmark_common import require_compute_host
from complete_fluoroethylene_field import solve


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign
    plan=json.loads((root/'proposed_mixed_completion.json').read_text())
    quartics=plan['unknown_all_distinct_quartics'];cubics=plan['unknown_all_distinct_dipole_cubics']
    rng=np.random.default_rng(2177);full4=np.zeros((12,)*4);full3=np.zeros((3,12,12,12))
    for ids in quartics:
        value=rng.normal()
        for perm in permutations(ids):full4[perm]=value
    for component,character in enumerate((1,1,-1)):
        for ids in cubics[str(character)]:
            value=rng.normal()
            for perm in permutations(ids):full3[(component,*perm)]=value
    h=plan['step_dimensionless']
    plus=np.array([point['q'] for point in plan['points'][1::2]])
    # These full symmetric contractions independently supply both factorials
    # and index ordering, rather than using the fit's monomial design.
    rh=.5*np.einsum('ijkl,pk,pl->pij',full4,plus,plus)/h**2
    rj=.5*np.einsum('aijk,pj,pk->pai',full3,plus,plus)/h**2
    fit4,fit3,records=solve(plus/h,quartics,cubics,rh,rj)
    errors=dict(F4=float(np.max(abs(fit4-full4))),D3=float(np.max(abs(fit3-full3))))
    if max(errors.values())>1e-11:raise AssertionError(errors)
    # An unacquired mixed term is invisible to every old single-axis stencil.
    axes=np.eye(12)*h
    invisible=float(np.max(abs(np.einsum('ijkl,pk,pl->pij',full4,axes,axes))))
    if invisible!=0.:raise AssertionError('mixed tensor is not null on the old stencil')
    result=dict(host=host,passed=True,maximum_tensor_recovery_error=errors,
        original_single_axis_null_response=invisible,fit=records,
        scope='algebraic factorial/index/rank verification, not an electronic-field accuracy test')
    (root/'mixed_recovery_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
