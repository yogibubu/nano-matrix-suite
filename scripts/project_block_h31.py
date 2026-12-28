"""Exact H31 projection without a full product-space H31 matrix."""
import numpy as np
from rovib_kinetic_polynomial_control import CoefficientPolynomial
from rovib_projected_property_control import projected_metric_properties


def project_block_h31(blocks,rows,hessian,transform):
    dimension=hessian.shape[0]
    if transform.ndim!=2 or transform.shape[0]!=len(rows):raise ValueError('precontraction basis differs')
    terms={}
    for k in range(dimension):
        for l in range(k+1):
            powers=np.zeros(dimension,int);powers[k]+=1;powers[l]+=1
            terms[tuple(powers)]=hessian[:,:,k,l]*(.5 if k==l else 1.)
    mixed=CoefficientPolynomial(terms)
    rotation=CoefficientPolynomial({tuple(np.zeros(dimension,int)):np.zeros((3,3))})
    result,_=projected_metric_properties(mixed,rotation,blocks,rows,transform)
    return result
