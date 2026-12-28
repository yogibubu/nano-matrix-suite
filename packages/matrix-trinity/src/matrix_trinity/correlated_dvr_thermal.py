"""Thermal purification with initial DVR--SAM interactions retained.

The physical and auxiliary DVR coordinates both remain explicit. Imaginary
time prepares the full Gibbs state; real-time/spectral propagation subtracts
the complete interacting auxiliary initial Hamiltonian. This preserves the
thermal trace when initial DVR--SAM cross operators are nonzero.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import csc_matrix
from .thermofield_lvc import KB_CM_K, gaussian_lanczos_profile
from .coupled_dvr_thermal import CoupledDVRThermalOperator, _real_hermitian


def imaginary_time_action(operator, vector, imaginary_time_per_cm, *,
        maximum_steps, checkpoint_steps, relative_tolerance, maximum_bytes):
    """Reorthogonalized Hermitian Lanczos action; never normalize its result.

    This is numerical matrix-function convergence, independent of coefficient
    basis and auxiliary-sector convergence. Both remain required separately.
    """
    v=np.asarray(vector,float);n=len(v);tau=float(imaginary_time_per_cm)
    if (operator.shape!=(n,n) or not np.isfinite(v).all() or tau<0
            or not np.isfinite(tau) or maximum_steps<1 or checkpoint_steps<1
            or relative_tolerance<=0):
        raise ValueError('compatible real operator, finite vector and explicit action controls required')
    count=min(int(maximum_steps),n)
    if (count+8)*n*8>maximum_bytes:raise MemoryError('imaginary-time Krylov workspace exceeds declared limit')
    norm=np.linalg.norm(v)
    if norm==0 or tau==0:return v.copy(),dict(steps=0,relative_action_change=0.,converged=True)
    basis=np.empty((count,n));basis[0]=v/norm
    diagonal=[];off=[];old=None;stable=0;checks=[]
    for k in range(count):
        w=np.asarray(operator@basis[k],float)
        alpha=float(basis[k]@w);diagonal.append(alpha)
        # Two projection passes retain orthogonality for a nonunitary action.
        for _ in range(2):w-=((basis[:k+1]@w)@basis[:k+1])
        beta=float(np.linalg.norm(w));breakdown=beta<1e-11
        if (k+1)%checkpoint_steps==0 or breakdown or k+1==count:
            eigen,u=eigh_tridiagonal(np.asarray(diagonal),np.asarray(off),check_finite=False)
            exponent=-tau*eigen
            if max(exponent)>650:raise ArithmeticError('imaginary-time action is ill-conditioned in this finite basis')
            coefficients=u@(np.exp(exponent)*u[0])*norm
            value=coefficients@basis[:k+1]
            delta=None if old is None else float(np.linalg.norm(value-old)/max(np.linalg.norm(value),1e-300))
            checks.append(dict(steps=k+1,relative_action_change=delta))
            stable=stable+1 if delta is not None and delta<relative_tolerance else 0
            if breakdown or k+1==n or stable>=2:
                return value,dict(steps=k+1,relative_action_change=delta,checks=checks,converged=True)
            old=value
        if k+1<count:basis[k+1]=w/beta;off.append(beta)
    raise RuntimeError('initial correlated Gibbs purification has not converged')


def correlated_optical_sources(packet,dvr_dipoles,sam_operators):
    """Apply one common FC/HT operator to an arbitrary correlated packet."""
    x=np.asarray(packet,float);mu=np.asarray(dvr_dipoles,float)
    if mu.ndim!=4 or mu.shape[1]!=3 or mu.shape[2]!=mu.shape[3]:
        raise ValueError('complete electronic/polarization/DVR dipole matrices required')
    ne,_,nl,_=mu.shape
    if x.size%nl:raise ValueError('initial optical packet and DVR basis differ')
    nb=x.size//nl;x=x.reshape(nb,nl)
    result=np.empty((ne,nb,nl,3))
    for e in range(ne):
        for a in range(3):
            result[e,:,:,a]=x@mu[e,a].T
            if len(sam_operators)!=ne or len(sam_operators[e])!=3:
                raise ValueError('three full signed SAM property matrices per electronic state required')
            result[e,:,:,a]+=sam_operators[e][a]@x
    return csc_matrix(result.reshape(ne*nb*nl,3))


def correlated_dvr_thermal_profile(final_operator,initial_purification_operator,reference_dvr_cm,
        dvr_dipoles,sam_optical_operators,grid_cm,*,temperature_K,
        sigma_cm,maximum_steps,checkpoint_steps,relative_l1_tolerance,
        purification_steps,purification_check_steps,purification_tolerance,maximum_bytes,
        status_callback=None,checkpoint_directory=None,checkpoint_operator_sha256=None,channel_indices=None):
    """Full Gibbs trace with physical and auxiliary DVR coordinates explicit.

    Preparation uses H0_phys - Href_aux. Spectral propagation must instead
    use Hfinal_phys - H0_aux, including all auxiliary initial cross operators.
    These two generators are different when H0 does not factorize. A separate
    auxiliary-sector sum would omit their coherence and is not used here.
    """
    if (not isinstance(final_operator,CoupledDVRThermalOperator)
            or not isinstance(initial_purification_operator,CoupledDVRThermalOperator)
            or initial_purification_operator.ne!=1
            or final_operator.nb!=initial_purification_operator.nb
            or final_operator.nl!=initial_purification_operator.nl or temperature_K<=0):
        raise ValueError('matching full initial/final operators and positive temperature required')
    reference=_real_hermitian(reference_dvr_cm,'auxiliary DVR reference')
    eigen,vectors=np.linalg.eigh(reference);nl=len(eigen)
    if initial_purification_operator.nl!=nl*nl:
        raise ValueError('physical AND auxiliary DVR coefficient spaces required')
    beta=1/(KB_CM_K*temperature_K)
    weights=np.exp(-beta*(eigen-eigen[0]));weights/=weights.sum()
    seed=np.zeros(initial_purification_operator.shape[0])
    seed[:nl*nl]=((vectors*np.sqrt(weights))@vectors.T).ravel()
    saved=None
    if checkpoint_directory is not None:
        from .thermal_checkpoint import checkpoint_identity,load_checkpoint,save_checkpoint
        identity=checkpoint_identity(checkpoint_operator_sha256,
            dict(shape=initial_purification_operator.shape,temperature_K=temperature_K,
                purification_steps=purification_steps,purification_check_steps=purification_check_steps,
                purification_tolerance=purification_tolerance),[seed])
        saved=load_checkpoint(checkpoint_directory,'initial_packet',identity)
    if saved is None:
        packet,imaginary=imaginary_time_action(initial_purification_operator,seed,beta/2,
            maximum_steps=purification_steps,checkpoint_steps=purification_check_steps,
            relative_tolerance=purification_tolerance,maximum_bytes=maximum_bytes)
        if checkpoint_directory is not None:
            save_checkpoint(checkpoint_directory,'initial_packet',identity,dict(packet=packet),imaginary)
    else:
        arrays,imaginary=saved;packet=arrays['packet']
        if packet.shape!=seed.shape:raise ValueError('cached initial packet dimension differs')
    partition=float(packet@packet)
    if not np.isfinite(partition) or partition<=0:raise ArithmeticError('invalid interacting Gibbs normalization')
    sources=correlated_optical_sources(packet,dvr_dipoles,sam_optical_operators)
    profile,quadrature=gaussian_lanczos_profile(final_operator,np.zeros((final_operator.ne,3)),
        np.asarray(grid_cm),source_vectors=sources,sigma_cm=sigma_cm,
        maximum_steps=maximum_steps,checkpoint_steps=checkpoint_steps,
        relative_l1_tolerance=relative_l1_tolerance,reduce_components=False,
        status_callback=status_callback,checkpoint_directory=checkpoint_directory,
        checkpoint_operator_sha256=checkpoint_operator_sha256,channel_indices=channel_indices)
    strength=float(sources.multiply(sources).sum())/partition
    return profile/partition,dict(thermal_representation='full correlated Gibbs purification',
        partition_ratio=partition,source_strength_au2=strength,purification=imaginary,
        quadrature=quadrature,all_auxiliary_DVR_sectors_retained=True,
        initial_cross_operators_retained=True,auxiliary_initial_cross_operators_retained=True,
        coefficient_basis_convergence_required=True,
        **(dict(selected_optical_channels=list(channel_indices),partial_optical_trace=True) if channel_indices is not None else {}))
