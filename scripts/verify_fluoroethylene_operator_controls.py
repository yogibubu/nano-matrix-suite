"""Independent finite tensor-rule checks for the larger-molecule controls."""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from full_metric_benchmark_common import require_compute_host
from matrix_trinity import ContractedQuadratureBlock,ContractedProductRule,FullMetricWeakForm,RovibPointField
from analyze_fluoroethylene_ir import h31_operator
from rovib_pair_dipole_control import PairDipoleControl


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',type=Path,required=True)
    args=parser.parse_args();host=require_compute_host()
    x,w=leggauss(5);b=np.column_stack((np.ones(5)/np.sqrt(2),x*np.sqrt(3/2)))*np.sqrt(w[:,None])
    db=np.column_stack((np.zeros(5),np.ones(5)*np.sqrt(3/2)))*np.sqrt(w[:,None])
    blocks=[ContractedQuadratureBlock(x[:,None],b,db[:,None,:]) for _ in range(2)]
    rows=np.array(list(product(range(2),repeat=2)),int)
    rng=np.random.default_rng(551);hessian=rng.normal(size=(2,3,2,2))*.02
    hessian=.5*(hessian+hessian.swapaxes(-1,-2))
    class Field:
        def dipole_values(self,q):
            return np.column_stack((.3+.02*q[:,0]-.01*q[:,0]*q[:,1]**2,
                -.2+.04*q[:,1]+.01*q[:,0]**2*q[:,1],.1+.03*q[:,0]*q[:,1]))
        def __call__(self,q):
            g=np.broadcast_to(np.eye(5),(len(q),5,5)).copy()
            mixed=.5*np.einsum('iakl,pk,pl->pia',hessian,q,q)
            g[:,:2,2:]=mixed;g[:,2:,:2]=mixed.swapaxes(-1,-2)
            return RovibPointField(g,np.zeros_like(q),np.zeros(len(q)),self.dipole_values(q),
                'synthetic:operator-check','exact two-mode polynomial check; not molecular data')
    field=Field();axes=[(x,w,None) for _ in range(2)]
    exact=FullMetricWeakForm(ContractedProductRule(blocks,rows,field,coordinate_id='synthetic:operator-check')).project()
    bare=h31_operator(blocks,rows,hessian)
    h31_error=float(np.max(abs(bare-exact['coriolis_cm'])))
    control=PairDipoleControl(field,axes,blocks,rows)
    dipole_error=float(np.max(abs(control.matrix-exact['dipole_debye'])))
    points=np.array(list(product(x,repeat=2)))
    residual=float(np.max(abs(control(points).dipole_debye)))
    if max(h31_error,dipole_error,residual)>1e-12:
        raise AssertionError((h31_error,dipole_error,residual))
    result=dict(host=host,passed=True,bare_H31_versus_full_metric_coriolis_error_cm=h31_error,
        pair_control_versus_exact_tensor_dipole_error_D=dipole_error,
        two_mode_point_residual_D=residual,
        scope='independent exact finite tensor-rule operator regression; not a molecular convergence claim')
    (args.campaign/'operator_control_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
