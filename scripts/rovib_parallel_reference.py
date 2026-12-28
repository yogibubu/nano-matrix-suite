"""Parallel exact reference assembly grouped by spectator support.

Terms sharing the same active blocks are summed before embedding into the
global matrix. This preserves every term and avoids repeated global writes.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from rovib_block_kinetic_control import BlockKineticPolynomialControl


def polynomial_terms(polynomial):
    return [(p,c,None,None,False) for p,c in zip(polynomial.powers,polynomial.coefficients) if np.any(c)]


def kinetic_terms(metric,ell1):
    dimension=len(ell1);terms=[];vector={};scalar={}
    for p,c in zip(metric.powers,metric.coefficients):
        for i in range(dimension):
            for j in range(i+1):
                if c[i,j]:terms.append((p,.5*c[i,j],i,j,i!=j))
        for k in range(dimension):
            power=p.copy();power[k]+=1;key=tuple(power)
            vector.setdefault(key,np.zeros(dimension));vector[key]+=c@ell1[:,k]
    for p,c in vector.items():
        for i in range(dimension):
            if c[i]:terms.append((np.array(p),-.25*c[i],i,None,True))
        for k in range(dimension):
            power=np.array(p);power[k]+=1;key=tuple(power)
            scalar[key]=scalar.get(key,0.)+.125*(ell1[:,k]@c)
    terms.extend((np.array(p),c,None,None,False) for p,c in scalar.items() if c)
    return terms


def assemble_reference(terms,components,blocks,rows,*,ell0=None,workers=8):
    offsets=np.r_[0,np.cumsum([b.coordinates.shape[1] for b in blocks])]
    owner=np.repeat(np.arange(len(blocks)),np.diff(offsets));grouped={};needed=[set() for b in blocks]
    ell0=np.zeros(offsets[-1]) if ell0 is None else np.asarray(ell0)
    for powers,coefficient,left,right,transpose in terms:
        support=set(owner[np.flatnonzero(powers)])
        if left is not None:support.add(owner[left])
        if right is not None:support.add(owner[right])
        support=tuple(sorted(support));local=[]
        for b in support:
            p=tuple(powers[offsets[b]:offsets[b+1]])
            l=None if left is None or owner[left]!=b else int(left-offsets[b])
            r=None if right is None or owner[right]!=b else int(right-offsets[b])
            key=(p,l,r);needed[b].add(key);local.append((b,key))
        grouped.setdefault(support,[]).append((coefficient,local,transpose))
    def moments_for_block(b):
        block=blocks[b];result={}
        for p,l,r in needed[b]:
            value=np.prod(block.coordinates**np.array(p)[None,:],axis=1)
            bra=block.values if l is None else block.derivatives[:,l]-.5*ell0[offsets[b]+l]*block.values
            ket=block.values if r is None else block.derivatives[:,r]-.5*ell0[offsets[b]+r]*block.values
            result[p,l,r]=bra.T@(value[:,None]*ket)
        return result
    def local_operator(item):
        support,entries=item
        if not support:
            value=sum((np.asarray(c)*(2 if t else 1) for c,_,t in entries),np.zeros(components))
            return support,None,None,value[...,None,None]
        states,inverse=np.unique(rows[:,support],axis=0,return_inverse=True)
        positions={b:i for i,b in enumerate(support)};result=np.zeros(components+(len(states),len(states)))
        for coefficient,local,transpose in entries:
            small=np.ones((len(states),len(states)))
            for b,key in local:
                ids=states[:,positions[b]];small*=moments[b][key][np.ix_(ids,ids)]
            result+=coefficient[...,None,None]*(small+small.T if transpose else small)
        return support,states,inverse,result
    result=np.zeros(components+(len(rows),len(rows)))
    with threadpool_limits(limits=1):
        with ThreadPoolExecutor(max_workers=min(workers,len(blocks))) as pool:moments=list(pool.map(moments_for_block,range(len(blocks))))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for support,states,inverse,operator in pool.map(local_operator,grouped.items()):
                if not support:
                    ids=np.arange(len(rows));result[...,ids,ids]+=operator[...,0,0,None];continue
                spectators=[b for b in range(len(blocks)) if b not in support];groups={}
                for i,row in enumerate(rows):groups.setdefault(tuple(row[spectators]),[]).append(i)
                for indices in groups.values():
                    indices=np.array(indices,int);ids=inverse[indices]
                    result[...,indices[:,None],indices[None,:]]+=operator[...,ids[:,None],ids[None,:]]
    return result


class ParallelBlockKineticPolynomialControl(BlockKineticPolynomialControl):
    def __init__(self,field,blocks,rows,potential,dipole,metric,ell0,ell1,*,workers=8,exact_matrices=None):
        if exact_matrices is not None:
            super().__init__(field,blocks,rows,potential,dipole,metric,ell0,ell1,exact_matrices=exact_matrices);return
        if not 1<=workers<=32:raise ValueError('one through 32 reference workers required')
        self.field=field;self.potential=potential;self.dipole=dipole;self.metric=metric
        self.ell0=np.asarray(ell0);self.ell1=np.asarray(ell1);self.n=len(ell0)
        point=field(np.zeros((1,self.n)));self.coordinate_id=point.coordinate_id;self.rot0=point.metric_cm[0,self.n:,self.n:]
        print('PARALLEL EXACT DIPOLE',len(rows),'workers',workers,flush=True)
        self.matrix=assemble_reference(polynomial_terms(dipole),dipole.components,blocks,rows,workers=workers)
        print('PARALLEL EXACT HAMILTONIAN',len(rows),flush=True)
        terms=polynomial_terms(potential)+kinetic_terms(metric,self.ell1)
        self.hamiltonian=assemble_reference(terms,(),blocks,rows,ell0=self.ell0,workers=workers)
