"""Energy/gradient ANOVA kernels from low-order distance interactions.

The elementary-symmetric-polynomial construction follows Duvenaud, Nickisch
and Rasmussen, Additive Gaussian Processes, NeurIPS 24 (2011), 226--234.
Products retain the full mixed energy/force product rule. No term is chosen
by chemical identity; every subset through the declared order is included.
"""
from math import comb
import numpy as np


def _jet_product(a,b):
    result=np.empty_like(a)
    ae,be=a[:,0,:,0],b[:,0,:,0]
    result[:,0,:,0]=ae*be
    result[:,1:,:,0]=a[:,1:,:,0]*be[:,None,:]+b[:,1:,:,0]*ae[:,None,:]
    result[:,0,:,1:]=a[:,0,:,1:]*be[:,:,None]+b[:,0,:,1:]*ae[:,:,None]
    result[:,1:,:,1:]=(a[:,1:,:,1:]*be[:,None,:,None]+b[:,1:,:,1:]*ae[:,None,:,None]
        +a[:,1:,:,0][:,:,:,None]*b[:,0,:,1:][:,None,:,:]
        +b[:,1:,:,0][:,:,:,None]*a[:,0,:,1:][:,None,:,:])
    return result


def additive_covariance(x,dx,y,dy,lengths,maximum_order):
    from .capture_pes import _covariance
    x,dx,y,dy,lengths=map(lambda a:np.asarray(a,float),(x,dx,y,dy,lengths))
    dimension=x.shape[1]
    if type(maximum_order) is not int or not 1<=maximum_order<=dimension:
        raise ValueError('finite positive interaction order no larger than descriptor count required')
    shape=(len(x),1+dx.shape[1],len(y),1+dy.shape[1])
    polynomials=[np.zeros(shape) for _ in range(maximum_order+1)]
    polynomials[0][:,0,:,0]=1.
    for i in range(dimension):
        factor=_covariance(x[:,i:i+1],dx[:,:,i:i+1],y[:,i:i+1],dy[:,:,i:i+1],
                           lengths[i:i+1]).reshape(shape)
        for order in range(min(i+1,maximum_order),0,-1):
            polynomials[order]+=_jet_product(polynomials[order-1],factor)
    result=sum(polynomials[order]/comb(dimension,order)
               for order in range(1,maximum_order+1))/maximum_order
    return result.reshape(len(x)*shape[1],len(y)*shape[3])
