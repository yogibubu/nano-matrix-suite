"""Exact tensor-rule regression of polynomial controls and full weak form."""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
from numpy.polynomial.legendre import leggauss
from full_metric_benchmark_common import require_compute_host
from matrix_trinity import ContractedQuadratureBlock,ContractedProductRule,FullMetricWeakForm,RovibPointField
from rovib_polynomial_control import PolynomialControl,polynomial_matrix
from rovib_kinetic_polynomial_control import KineticPolynomialControl


class Polynomial:
    def __init__(self,powers,coefficients):
        self.powers=np.array(powers,int);self.coefficients=np.array(coefficients,float)
        self.components=self.coefficients.shape[1:]
    def __call__(self,q):
        values=np.prod(np.asarray(q)[:,None,:]**self.powers[None,:,:],axis=2)
        return np.tensordot(values,self.coefficients,axes=(1,0))


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();x,w=leggauss(6)
    b=np.column_stack((np.ones(len(x))/np.sqrt(2),x*np.sqrt(3/2)))*np.sqrt(w[:,None])
    db=np.column_stack((np.zeros(len(x)),np.ones(len(x))*np.sqrt(3/2)))*np.sqrt(w[:,None])
    blocks=[ContractedQuadratureBlock(x[:,None],b,db[:,None,:]) for _ in range(2)]
    rows=np.array(list(product(range(2),repeat=2)),int)
    potential=Polynomial([[0,0],[2,0],[0,2],[2,1],[1,2],[2,2]],[.7,1.1,.9,.12,-.07,.04])
    dipole=Polynomial([[0,0],[1,0],[0,1],[2,1],[1,2]],[[.3,-.2,.1],[.1,.02,0],[0,.08,.01],[.01,-.02,.03],[-.02,.01,.02]])
    def actual(q):
        g=np.broadcast_to(np.eye(5),(len(q),5,5)).copy()
        g[:,0,0]+=.03*np.sin(q[:,1]);g[:,1,1]+=.02*np.sin(q[:,0])
        g[:,0,1]=g[:,1,0]=.01*np.cos(q[:,0]*q[:,1])
        g[:,0,2]=g[:,2,0]=.02*np.sin(q[:,1])
        return RovibPointField(g,.04*q,potential(q),dipole(q),'synthetic:poly-control','nonpolynomial kinetic test')
    def reference(q):
        g=np.broadcast_to(np.eye(5),(len(q),5,5)).copy()
        v=potential(np.column_stack((q[:,0],np.zeros(len(q)))))
        v+=potential(np.column_stack((np.zeros(len(q)),q[:,1])))-.7
        return RovibPointField(g,.04*q,v,np.zeros((len(q),3)),'synthetic:poly-control','exact cut kinetic reference')
    reference_h=np.zeros((len(rows),len(rows)))
    for mode in range(2):
        q=np.zeros((len(x),2));q[:,mode]=x
        derivative=db-.02*x[:,None]*b
        local=.5*derivative.T@derivative+b.T@(potential(q)[:,None]*b)
        mask=rows[:,None,1-mode]==rows[None,:,1-mode]
        reference_h+=local[np.ix_(rows[:,mode],rows[:,mode])]*mask
    reference_h-=.7*np.eye(len(rows))
    control=PolynomialControl(actual,blocks,rows,reference,lambda states:reference_h,potential,dipole)
    direct=FullMetricWeakForm(ContractedProductRule(blocks,rows,actual,coordinate_id='synthetic:poly-control')).project()
    wrapped=FullMetricWeakForm(ContractedProductRule(blocks,rows,control,coordinate_id='synthetic:poly-control'),
        reference_hamiltonian=control.hamiltonian,reference_field=control.reference_field).project()
    wrapped['dipole_debye']+=control.matrix
    errors={key:float(np.max(abs(direct[key]-wrapped[key]))) for key in direct}
    dipole_error=float(np.max(abs(polynomial_matrix(dipole,blocks,rows)-direct['dipole_debye'])))
    # Four distinct modal indices and nontrivial spectator groups, checked
    # against an independently enumerated full four-dimensional tensor rule.
    blocks4=blocks*2;rows4=np.array(list(product(range(2),repeat=4)),int)
    p4=Polynomial([[1,1,1,1],[2,0,1,0],[0,2,0,2]],[.13,-.07,.04])
    q4=np.array(list(product(x,repeat=4)))
    b4=np.kron(np.kron(np.kron(b,b),b),b)
    full4=b4.T@(p4(q4)[:,None]*b4)
    fourth_error=float(np.max(abs(polynomial_matrix(p4,blocks4,rows4)-full4)))
    metric=Polynomial([[0,0],[1,0],[0,2],[1,1]],
        [np.eye(2),[[.01,.02],[.02,-.01]],[[.02,0],[0,.01]],[[0,.01],[.01,0]]])
    kinetic_control=KineticPolynomialControl(actual,blocks,rows,potential,dipole,metric,[.03,-.02])
    kinetic=FullMetricWeakForm(ContractedProductRule(blocks,rows,kinetic_control,coordinate_id='synthetic:poly-control'),
        reference_hamiltonian=kinetic_control.hamiltonian,reference_field=kinetic_control.reference_field).project()
    kinetic['dipole_debye']+=kinetic_control.matrix
    kinetic_errors={key:float(np.max(abs(direct[key]-kinetic[key]))) for key in direct}
    affine_control=KineticPolynomialControl(actual,blocks,rows,potential,dipole,metric,[.03,-.02],
        np.array([[.04,.01],[.01,-.03]]))
    affine=FullMetricWeakForm(ContractedProductRule(blocks,rows,affine_control,coordinate_id='synthetic:poly-control'),
        reference_hamiltonian=affine_control.hamiltonian,reference_field=affine_control.reference_field).project()
    affine['dipole_debye']+=affine_control.matrix
    affine_errors={key:float(np.max(abs(direct[key]-affine[key]))) for key in direct}
    if max(list(errors.values())+list(kinetic_errors.values())+list(affine_errors.values())+[dipole_error,fourth_error])>1e-12:
        raise AssertionError((errors,kinetic_errors,affine_errors,dipole_error,fourth_error))
    result=dict(host=host,passed=True,nonzero_potential_origin=.7,
        controlled_versus_direct_full_tensor_errors=errors,exact_polynomial_dipole_error=dipole_error,
        all_distinct_quartic_and_spectator_error=fourth_error,
        controlled_kinetic_versus_direct_full_tensor_errors=kinetic_errors,
        controlled_affine_density_versus_direct_full_tensor_errors=affine_errors,
        electronic_evaluations=0,scope='independent full tensor integration; unchanged nonpolynomial H/C/R/D operators')
    (a.campaign/'polynomial_control_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
