"""Exact projected polynomial controls for Coriolis/rotation properties."""
import numpy as np
from rovib_kinetic_polynomial_control import CoefficientPolynomial


def project_polynomial(polynomial,blocks,rows,transform,*,left=None,right=None,memo=None):
    offsets=np.r_[0,np.cumsum([b.coordinates.shape[1] for b in blocks])]
    owner=np.repeat(np.arange(len(blocks)),np.diff(offsets));moments,groups=({}, {}) if memo is None else memo
    count=transform.shape[1];result=np.zeros(polynomial.components+(count,count),dtype=np.result_type(transform,float))
    for powers,coefficient in zip(polynomial.powers,polynomial.coefficients):
        if not np.any(coefficient):continue
        support=set(owner[np.flatnonzero(powers)])
        if left is not None:support.add(owner[left])
        if right is not None:support.add(owner[right])
        support=tuple(sorted(support))
        if not support:
            result+=coefficient[...,None,None]*(transform.conj().T@transform);continue
        if support not in groups:
            spectators=[b for b in range(len(blocks)) if b not in support];table={}
            for j,row in enumerate(rows):table.setdefault(tuple(row[spectators]),[]).append(j)
            groups[support]=[np.array(ids,int) for ids in table.values()]
        local=[]
        for b in support:
            block=blocks[b];p=tuple(powers[offsets[b]:offsets[b+1]])
            l=None if left is None or owner[left]!=b else left-offsets[b]
            r=None if right is None or owner[right]!=b else right-offsets[b]
            key=(b,p,l,r)
            if key not in moments:
                value=np.prod(block.coordinates**np.array(p)[None,:],axis=1)
                bra=block.values if l is None else block.derivatives[:,l]
                ket=block.values if r is None else block.derivatives[:,r]
                moments[key]=bra.conj().T@(value[:,None]*ket)
            local.append((b,moments[key]))
        action=np.zeros_like(transform)
        for ids in groups[support]:
            small=np.ones((len(ids),len(ids)))
            for b,matrix in local:
                levels=rows[ids,b];small*=matrix[np.ix_(levels,levels)]
            action[ids]=small@transform[ids]
        result+=coefficient[...,None,None]*(transform.conj().T@action)
    return result


def projected_metric_properties(mixed,rotation,blocks,rows,transform):
    count=transform.shape[1];c=np.zeros((3,count,count),complex);memo=({}, {})
    for i in range(mixed.components[0]):
        terms={tuple(p):v[i] for p,v in zip(mixed.powers,mixed.coefficients) if np.any(v[i])}
        if not terms:continue
        polynomial=CoefficientPolynomial(terms)
        left=project_polynomial(polynomial,blocks,rows,transform,left=i,memo=memo)
        c+=.5j*(left-left.conj().swapaxes(-1,-2))
    r=.5*project_polynomial(rotation,blocks,rows,transform,memo=memo)
    return c,r


def controlled_properties(rule,transform,mixed,rotation,reference_c,reference_r):
    """Subtract controls at quadrature nodes and add their exact projections."""
    count=transform.shape[1];n=rule.modes
    c=reference_c.copy();r=reference_r.copy();dip=np.zeros((3,count,count),dtype=np.result_type(transform,float));start=0
    for b,d,f,_ in rule.batches(transform=transform):
        stop=start+len(b)
        ids=(np.column_stack(np.unravel_index(np.arange(start,stop),rule.grid_shape))
            if rule.indices is None else rule.indices[start:stop])
        q=np.concatenate([block.coordinates[ids[:,k]] for k,block in enumerate(rule.blocks)],axis=1)
        gm=mixed(q);gr=rotation(q)
        for axis in range(3):
            flux=np.einsum('si,sin->sn',f.metric_cm[:,:n,n+axis]-gm[:,:,axis],d)
            tmp=b.conj().T@flux;c[axis]+=.5j*(tmp.conj().T-tmp)
            dip[axis]+=b.conj().T@(f.dipole_debye[:,axis,None]*b)
            for other in range(3):
                residual=.5*(f.metric_cm[:,n+axis,n+other]-gr[:,axis,other])
                r[axis,other]+=b.conj().T@(residual[:,None]*b)
        start=stop
    return c,r,dip
