"""Targeted canonical PDVCI dressing at a declared finite perturbative order.

The resident selected block is diagonalized by the existing targeted owner.
Unrequested selected roots and all external products stay in the perturbative
recursion; no external eigensystem or complete candidate CI is constructed.
"""
import numpy as np
from .targeted import target_problem
from .effective import _dense,_diagonal,_offdiagonal,_safe_denominators
from .operators import _validate_hamiltonian
from .symmetry import block_eigh
from scipy.sparse import csc_matrix


def target_problem_orders(matrix,selected,external,labels,settings,*,maximum_order):
    """Canonical Bloch series, including the matching normalization at each order."""
    if isinstance(maximum_order,bool) or not isinstance(maximum_order,(int,np.integer)) or not 2<=maximum_order<=8:
        raise ValueError('A finite perturbative order from two through eight is required')
    matrix=np.asarray(matrix)
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or not len(matrix):raise ValueError('One finite square source matrix required')
    _validate_hamiltonian(matrix);settings.validate()
    p=np.asarray(selected);q=np.asarray(external)
    if (p.ndim!=1 or q.ndim!=1 or p.dtype.kind not in 'iu' or (len(q) and q.dtype.kind not in 'iu')
            or not len(p) or len(labels)!=len(matrix) or any(label!=labels[0] for label in labels)
            or sorted([*p,*q])!=list(range(len(matrix)))):
        raise ValueError('A complete disjoint P/Q partition in one conserved sector is required')
    initial,unsafe,details=target_problem(matrix,(),selected,external,labels,settings,return_details=True)
    if initial is None:return None,unsafe
    selected=np.asarray(selected,int);external=np.asarray(external,int)
    ur=details['ur'];uc=details['uc'];nr=ur.shape[1];nc=uc.shape[1];n=len(matrix)
    hpp=_dense(matrix[np.ix_(selected,selected)]);hqp=_dense(matrix[np.ix_(external,selected)])
    eq=_diagonal(matrix)[external];vqq=csc_matrix(_offdiagonal(matrix[np.ix_(external,external)]))
    ep=np.real(np.diag(ur.conj().T@hpp@ur));ec=np.real(np.diag(uc.conj().T@hpp@uc))
    denominator=_safe_denominators(ep[None,:]-np.concatenate((ec,eq))[:,None],settings.denominator_floor_cm)
    coupling=np.vstack((np.zeros((nc,nr),complex),hqp@ur));cross=hqp@uc
    def external_action(x):
        return np.vstack((cross.conj().T@x[nc:],cross@x[:nc]+vqq@x[nc:]))
    chi=[np.zeros_like(coupling),coupling/denominator]
    for order in range(2,maximum_order+1):
        value=external_action(chi[order-1])
        for a in range(1,order-1):value-=chi[a]@(coupling.conj().T@chi[order-1-a])
        chi.append(value/denominator)
    # Polynomial products preserve matrix order. A scalar binomial series of
    # the Gram series gives the canonical inverse square root without a Q solve.
    zero=np.zeros((nr,nr),complex);gram=[zero.copy() for _ in range(maximum_order+1)]
    for order in range(2,maximum_order+1):
        for a in range(1,order):gram[order]+=chi[a].conj().T@chi[order-a]
    norm=[zero.copy() for _ in range(maximum_order+1)];norm[0]=np.eye(nr,dtype=complex)
    power=[x.copy() for x in norm];coefficient=1.
    for k in range(1,maximum_order//2+1):
        power=[sum((power[a]@gram[order-a] for a in range(order+1)),zero.copy()) for order in range(maximum_order+1)]
        coefficient*=(-.5-(k-1))/k
        for order in range(maximum_order+1):norm[order]+=coefficient*power[order]
    raw=[]
    for order in range(maximum_order+1):
        x=np.zeros((n,nr),complex)
        if not order:x[selected]=ur
        else:x[selected]=uc@chi[order][:nc];x[external]=chi[order][nc:]
        raw.append(x)
    omega=[sum((raw[a]@norm[order-a] for a in range(order+1)),np.zeros_like(raw[0])) for order in range(maximum_order+1)]
    def h0_action(x):
        y=np.zeros_like(x);y[selected]=hpp@x[selected];y[external]=eq[:,None]*x[external];return y
    def v_action(x):
        y=np.zeros_like(x);y[selected]=hqp.conj().T@x[external];y[external]=hqp@x[selected]+vqq@x[external];return y
    h0=[h0_action(x) for x in omega];v=[v_action(x) for x in omega]
    effective=[]
    for order in range(maximum_order+1):
        value=sum((omega[a].conj().T@h0[order-a] for a in range(order+1)),zero.copy())
        for a in range(order):value+=omega[a].conj().T@v[order-1-a]
        effective.append((value+value.conj().T)/2)
    total=sum(effective);energies,c,_=block_eigh(total,[(1,)]*nr,roots=min(settings.roots,nr))
    orders=tuple(x@c for x in omega);wave=sum(orders)
    metric=wave.conj().T@wave;w,u=np.linalg.eigh(metric)
    if np.min(w)<=0:raise ValueError('Canonical target wave metric lost positivity')
    assignment=wave@(u@np.diag(w**-.5)@u.conj().T)
    residual=matrix@wave-wave*energies[None,:]
    return dict(energies_cm=energies,wavefunction_orders=orders,assignment_vectors=assignment,
        source_eigen_residual_cm=np.linalg.norm(residual,axis=0),
        normalization_defect=float(np.max(abs(metric-np.eye(len(energies))))),
        maximum_order=int(maximum_order)),unsafe
