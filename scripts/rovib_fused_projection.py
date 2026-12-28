"""One-pass weak Hamiltonian and controlled property projection.

Uses the same positive cached physical field, reference subtraction and exact
property controls as the separate passes; no physical operator is truncated.
"""
import numpy as np


def fused_projection(producer,transform,mixed,rotation,reference_c,reference_r):
    if producer.reference is None:raise ValueError('exact common reference required')
    rule=producer.rule;count=transform.shape[1];n=rule.modes
    rule._check_workspace(min(rule.points,rule.batch_size),rule.size,dense_matrices=20)
    h=np.zeros((count,count),dtype=np.result_type(transform,float))
    c=reference_c.copy();r=reference_r.copy();dip=np.zeros((3,count,count),dtype=np.result_type(transform,float));start=0
    for b,d,field,ref in rule.batches(transform=transform,reference=True):
        stop=start+len(b);p=producer._covariant_derivatives(b,d,field)
        flux=np.einsum('sij,sjn->sin',field.metric_cm[:,:n,:n],p)
        h+=.5*p.reshape(-1,count).conj().T@flux.reshape(-1,count)
        h+=b.conj().T@(field.potential_cm[:,None]*b)
        pr=producer._covariant_derivatives(b,d,ref)
        fr=np.einsum('sij,sjn->sin',ref.metric_cm[:,:n,:n],pr)
        h-=.5*pr.reshape(-1,count).conj().T@fr.reshape(-1,count)
        h-=b.conj().T@(ref.potential_cm[:,None]*b)
        ids=(np.column_stack(np.unravel_index(np.arange(start,stop),rule.grid_shape))
            if rule.indices is None else rule.indices[start:stop])
        q=np.concatenate([block.coordinates[ids[:,k]] for k,block in enumerate(rule.blocks)],axis=1)
        gm=mixed(q);gr=rotation(q)
        for axis in range(3):
            flux=np.einsum('si,sin->sn',field.metric_cm[:,:n,n+axis]-gm[:,:,axis],d)
            tmp=b.conj().T@flux;c[axis]+=.5j*(tmp.conj().T-tmp)
            dip[axis]+=b.conj().T@(field.dipole_debye[:,axis,None]*b)
            for other in range(3):
                residual=.5*(field.metric_cm[:,n+axis,n+other]-gr[:,axis,other])
                r[axis,other]+=b.conj().T@(residual[:,None]*b)
        start=stop
        if start%(256*rule.batch_size)==0 or start==rule.points:
            print('FUSED SAMPLES',start,'/',rule.points,flush=True)
    h+=transform.conj().T@producer.reference.matmat(transform)
    return dict(hamiltonian_cm=h,overlap=transform.conj().T@transform,
        coriolis_cm=c,rotational_cm=r,dipole_debye=dip)
