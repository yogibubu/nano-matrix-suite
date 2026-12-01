"""Positive weak-form projection of complete curved-measure coefficients."""
import numpy as np


def project_native_channels(grid,quadrature_weights,basis,derivatives,potential,
                            metric,log_volume,*,kinetic_prefactor_cm,
                            maximum_overlap_condition=1e12):
    """Assemble reactive P1/Lobatto blocks in a fixed or transported basis.

    ``derivatives[m,a,k]`` includes EVERY nonreactive metric direction, also
    body rotations. For a J=0 block its three rotational derivatives are zero.
    Positive transverse quadrature and the full positive metric define the
    positive kinetic form before local overlap orthonormalization. No bath
    partition, harmonic replacement, or extra pseudopotential is inserted.
    Basis/derivative arrays may have an additional leading reactive-site
    dimension. The intersite weak form retains their overlap transport.
    """
    x=np.asarray(grid,float);w=np.asarray(quadrature_weights,float)
    f=np.asarray(basis,complex);df=np.asarray(derivatives,complex)
    v=np.asarray(potential,float);g=np.asarray(metric,complex);lv=np.asarray(log_volume,float)
    if f.ndim==2:f=np.broadcast_to(f,(len(x),)+f.shape)
    if df.ndim==3:df=np.broadcast_to(df,(len(x),)+df.shape)
    if (x.ndim!=1 or len(x)<3 or not np.all(np.isfinite(x)) or x[1]<=x[0]
            or not np.allclose(np.diff(x),x[1]-x[0]) or w.ndim!=1 or np.any(w<=0)
            or f.ndim!=3 or f.shape[:2]!=(len(x),len(w)) or df.ndim!=4
            or df.shape[:2]!=(len(x),len(w)) or df.shape[3]!=f.shape[2]
            or v.shape!=(len(x),len(w)) or lv.shape!=v.shape
            or g.shape!=(len(x),len(w),df.shape[2]+1,df.shape[2]+1)
            or not all(np.all(np.isfinite(a)) for a in [w,f,df,v,g,lv])
            or not np.isfinite(kinetic_prefactor_cm) or kinetic_prefactor_cm<=0
            or not np.isfinite(maximum_overlap_condition) or maximum_overlap_condition<1):
        raise ValueError('uniform grid, positive quadrature and complete finite coefficient tables required')
    if not np.allclose(g,g.swapaxes(-1,-2).conj(),atol=1e-9,rtol=0) or np.min(np.linalg.eigvalsh(g))<=0:
        raise ValueError('complete contravariant metric must be positive Hermitian')
    ds=x[1]-x[0];pref=kinetic_prefactor_cm
    weight=w[None,:]*np.exp(lv-np.max(lv))
    overlap=np.einsum('sm,smk,sml->skl',weight,f.conj(),f,optimize=True)
    a=np.einsum('sm,sm,smk,sml->skl',weight,g[:,:,0,0],f.conj(),f,optimize=True)
    c=np.einsum('sm,sma,smk,smal->skl',weight,g[:,:,0,1:],f.conj(),df,optimize=True)
    transverse=np.einsum('sm,smab,smak,smbl->skl',weight,g[:,:,1:,1:],df.conj(),df,optimize=True)
    potential_matrix=np.einsum('sm,sm,smk,sml->skl',weight,v,f.conj(),f,optimize=True)
    onsite=ds*(potential_matrix+pref*transverse)
    hopping=[]
    for i in range(len(x)-1):
        wa=weight[i]*g[i,:,0,0]+weight[i+1]*g[i+1,:,0,0]
        reactive_i=pref/(2*ds)*np.einsum('m,mk,ml->kl',wa,f[i].conj(),f[i])
        reactive_j=pref/(2*ds)*np.einsum('m,mk,ml->kl',wa,f[i+1].conj(),f[i+1])
        reactive_ij=pref/(2*ds)*np.einsum('m,mk,ml->kl',wa,f[i].conj(),f[i+1])
        cij=np.einsum('m,ma,mk,mal->kl',weight[i+1],g[i+1,:,0,1:],f[i].conj(),df[i+1])
        cji=np.einsum('m,ma,mk,mal->kl',weight[i],g[i,:,0,1:],f[i+1].conj(),df[i])
        onsite[i]+=reactive_i-pref/2*(c[i]+c[i].conj().T)
        onsite[i+1]+=reactive_j+pref/2*(c[i+1]+c[i+1].conj().T)
        hopping.append(-reactive_ij+pref/2*(cji.conj().T-cij))
    # The two ghost half-cells have the declared constant endpoint operator.
    onsite[0]+=pref/ds*a[0]+pref/2*(c[0]+c[0].conj().T)
    onsite[-1]+=pref/ds*a[-1]-pref/2*(c[-1]+c[-1].conj().T)
    eigenvalues,eigenvectors=np.linalg.eigh(ds*overlap)
    conditions=eigenvalues[:,-1]/eigenvalues[:,0]
    if np.any(eigenvalues<=0) or max(conditions)>maximum_overlap_condition:
        raise ValueError('projected overlap is singular or ill conditioned; no basis state may be deleted')
    normalizer=(eigenvectors/np.sqrt(eigenvalues)[:,None,:]) @ eigenvectors.swapaxes(1,2).conj()
    onsite=normalizer.conj().swapaxes(1,2) @ onsite @ normalizer
    hopping=normalizer[:-1].conj().swapaxes(1,2) @ np.asarray(hopping) @ normalizer[1:]
    def roundoff_hermitian(matrix):
        adjoint=matrix.swapaxes(-1,-2).conj()
        error=np.max(abs(matrix-adjoint),axis=(-2,-1))
        scale=np.maximum(1.,np.max(abs(matrix),axis=(-2,-1)))
        if np.any(error>256*np.finfo(float).eps*matrix.shape[-1]*scale):
            raise ArithmeticError('projected Hermitian form exceeds floating point roundoff')
        return (matrix+adjoint)/2
    onsite=roundoff_hermitian(onsite)
    leads=[]
    for i in [0,-1]:
        lead_d=ds*(potential_matrix[i]+pref*transverse[i])+2*pref/ds*a[i]
        lead_b=-pref/ds*a[i]+pref/2*(c[i].conj().T-c[i])
        q=normalizer[i]
        lead_d=q.conj().T @ lead_d @ q;lead_b=q.conj().T @ lead_b @ q
        if i==0:lead_b=lead_b.conj().T
        leads.append(dict(onsite_cm=roundoff_hermitian(lead_d),outgoing_hopping_cm=lead_b))
    return dict(onsite_cm=onsite,hopping_cm=hopping,
        left_threshold_matrix_cm=None,right_threshold_matrix_cm=None,
        left_lead_hopping_cm=None,right_lead_hopping_cm=None,
        left_periodic_lead=leads[0],right_periodic_lead=leads[1],
        maximum_overlap_condition=float(max(conditions)),
        overlap_normalizer=normalizer,
        full_curved_measure_retained=True,mixed_metric_terms_retained=True)
