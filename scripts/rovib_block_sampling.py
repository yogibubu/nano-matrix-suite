"""Conditional coordinate sampling of multimode-block marginal densities.

Every internal coordinate has its own Sobol dimension. A joint uniform
component retains derivative support on Dirichlet boundaries. Proposal
masses are exact; this changes quadrature only, never physical operators.
"""
import numpy as np
from scipy.stats import qmc


def sample_block_marginals(blocks,rows,weights,power,seed,*,uniform_fraction=.1,antithetic=False):
    rows=np.asarray(rows);weights=np.asarray(weights,float)
    if rows.ndim!=2 or rows.shape[1]!=len(blocks) or weights.shape!=(len(rows),) or np.any(weights<0) or not np.all(np.isfinite(weights)) or weights.sum()<=0:
        raise ValueError('finite nonnegative product weights required')
    if not 0<uniform_fraction<=1 or not 0<=power<=22 or seed<0:raise ValueError('bounded quadrature parameters required')
    weights=weights/weights.sum();dimension=sum(b.coordinates.shape[1] for b in blocks)
    uniforms=qmc.Sobol(dimension+1,scramble=True,seed=seed).random_base2(power)
    ids=np.empty((len(uniforms),len(blocks)),int);probability=np.ones(len(uniforms));offset=1;total_nodes=1
    uniform=uniforms[:,0]<uniform_fraction;margins=[]
    for b,block in enumerate(blocks):
        axes=[np.unique(block.coordinates[:,i]) for i in range(block.coordinates.shape[1])]
        shape=tuple(map(len,axes));total_nodes*=len(block.values)
        grid=np.column_stack([axis[index] for axis,index in zip(axes,np.unravel_index(np.arange(np.prod(shape)),shape))])
        if grid.shape!=block.coordinates.shape or np.max(abs(grid-block.coordinates))>1e-12:
            raise ValueError('complete lexicographic block tensor required')
        level_weights=np.bincount(rows[:,b],weights=weights,minlength=block.values.shape[1])
        table=abs(block.values)**2;table/=table.sum(axis=0)[None,:]
        mass=(table@level_weights).reshape(shape);coordinates=[];margins.append(mass.reshape(-1))
        for axis,length in enumerate(shape):
            marginal=mass.sum(axis=tuple(range(axis+1,len(shape))))
            denominator=marginal.sum(axis=-1,keepdims=True)
            conditional=np.divide(marginal,denominator,out=np.full_like(marginal,1/length),where=denominator>0)
            cumulative=np.cumsum(conditional,axis=-1);cumulative[...,-1]=1.
            current=cumulative[tuple(coordinates)] if coordinates else np.broadcast_to(cumulative,(len(uniforms),length))
            index=np.minimum(length-1,np.sum(uniforms[:,offset,None]>=current,axis=1))
            index[uniform]=np.minimum(length-1,(uniforms[uniform,offset]*length).astype(int))
            coordinates.append(index);offset+=1
        ids[:,b]=np.ravel_multi_index(tuple(coordinates),shape)
        probability*=mass.reshape(-1)[ids[:,b]]
    probability=(1-uniform_fraction)*probability+uniform_fraction/float(total_nodes)
    if antithetic:
        for block in blocks:
            if np.max(abs(block.coordinates+block.coordinates[::-1]))>1e-12:
                raise ValueError('antithetic pairing requires a reflection-symmetric node box')
        reflected=np.array([len(b.values)-1 for b in blocks])[None,:]-ids
        reverse=np.ones(len(ids))
        for b,mass in enumerate(margins):reverse*=mass[reflected[:,b]]
        reverse=(1-uniform_fraction)*reverse+uniform_fraction/float(total_nodes)
        # This is the mass of the symmetrized proposal, not an assumption
        # that either molecular wavefunctions or the Hamiltonian are even.
        probability=.5*(probability+reverse)
        return np.concatenate((ids,reflected)),np.tile(probability,2)
    return ids,probability
