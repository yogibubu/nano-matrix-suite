"""Coherent scattering of fixed- or transported-basis channel Hamiltonians.

All transverse channels, including closed virtual channels, enter the block
resolvent. A general Hermitian block-tridiagonal operator supports kinetic
metrics and intersite basis transport through its hopping matrices. The
owner has no PES callback and does not invert a reactive-action polynomial.
"""
import numpy as np
from scipy.special import logsumexp


def _lead(matrix, energies, hopping):
    levels,vectors=np.linalg.eigh(matrix)
    z=energies[:,None]-levels[None,:]-2*hopping
    root=np.sqrt(z*z-4*hopping*hopping+0j)
    sigma=(z-root)/2
    sigma=np.where(abs(sigma)>hopping*(1+1e-12),(z+root)/2,sigma)
    widths=-2*sigma.imag
    operator=np.einsum('ij,ej,kj->eik',vectors,sigma,vectors.conj())
    return vectors,widths,operator,levels


def coupled_block_transmission(onsite_cm,hopping_cm,energies_cm,*,
        left_threshold_matrix_cm,right_threshold_matrix_cm,
        left_lead_hopping_cm,right_lead_hopping_cm,
        check_flux=True,maximum_channels=64,flux_tolerance=1e-6,maximum_batch_bytes=256*1024**2,
        left_periodic_lead=None,right_periodic_lead=None):
    """Exact finite block resolvent with two declared semi-infinite leads.

    ``hopping_cm[i] = H[i,i+1]``; the reverse block is its adjoint.
    Onsites already contain their kinetic diagonal, included exactly once.
    This permits spatially changing metric coefficients and unitary transport
    of transverse bases. At each endpoint the interface to its semi-infinite
    lead is -t_lead*identity in the local contact basis. Matching the physical
    asymptotic channel operator is the caller's responsibility and is tested
    separately by box/domain convergence. No finite basis completeness claim.
    """
    if np.iscomplexobj(energies_cm):raise ValueError('real scattering energies required')
    d=np.asarray(onsite_cm,complex);b=np.asarray(hopping_cm,complex);energy=np.asarray(energies_cm,float)
    left=np.asarray(left_threshold_matrix_cm if left_periodic_lead is None else left_periodic_lead['onsite_cm'],complex)
    right=np.asarray(right_threshold_matrix_cm if right_periodic_lead is None else right_periodic_lead['onsite_cm'],complex)
    if (d.ndim!=3 or len(d)<3 or d.shape[1]!=d.shape[2] or not 1<=d.shape[1]<=maximum_channels
            or b.shape!=(len(d)-1,d.shape[1],d.shape[2]) or left.shape!=d.shape[1:] or right.shape!=left.shape
            or not all(np.all(np.isfinite(a)) for a in [d,b,left,right])
            or not np.allclose(d,d.swapaxes(1,2).conj(),rtol=0,atol=1e-9)
            or not np.allclose(left,left.conj().T,rtol=0,atol=1e-9)
            or not np.allclose(right,right.conj().T,rtol=0,atol=1e-9)
            or energy.ndim!=1 or not len(energy) or not np.all(np.isfinite(energy))
            or left_periodic_lead is None and (not np.isfinite(left_lead_hopping_cm) or left_lead_hopping_cm<=0)
            or right_periodic_lead is None and (not np.isfinite(right_lead_hopping_cm) or right_lead_hopping_cm<=0)
            or not np.isfinite(flux_tolerance) or flux_tolerance<=0):
        raise ValueError('finite Hermitian onsites/leads, matching hopping blocks and positive lead/flux controls required')
    if isinstance(maximum_batch_bytes,bool) or not isinstance(maximum_batch_bytes,int) or maximum_batch_bytes<=0:
        raise ValueError('positive integer energy-batch memory budget required')
    batch=maximum_batch_bytes//(32*d.shape[1]**2*16)
    if batch<1:raise MemoryError('one channel-resolvent energy exceeds the declared batch budget')
    if len(energy)>batch:
        parts=[coupled_block_transmission(d,b,energy[i:i+batch],left_threshold_matrix_cm=left,
            right_threshold_matrix_cm=right,left_lead_hopping_cm=left_lead_hopping_cm,
            right_lead_hopping_cm=right_lead_hopping_cm,check_flux=check_flux,
            maximum_channels=maximum_channels,flux_tolerance=flux_tolerance,
            left_periodic_lead=left_periodic_lead,right_periodic_lead=right_periodic_lead,
            maximum_batch_bytes=maximum_batch_bytes) for i in range(0,len(energy),batch)]
        result=dict(parts[0])
        for key in ['energies_cm','log_incoming_transmission','incoming_transmission','cumulative_reaction_probability']:
            result[key]=np.concatenate([part[key] for part in parts],axis=0)
        result['maximum_flux_error']=max(part['maximum_flux_error'] for part in parts) if check_flux else None
        result['energy_batches']=len(parts)
        return result
    from .periodic_leads import periodic_lead_channels
    def lead(data,matrix,hopping):
        if data is None:
            u,g,s,e=_lead(matrix,energy,hopping)
            return np.broadcast_to(u,(len(energy),)+u.shape),g,s,e
        return periodic_lead_channels(matrix,data['outgoing_hopping_cm'],energy)
    ul,gl,sl,el=lead(left_periodic_lead,left,left_lead_hopping_cm)
    ur,gr,sr,er=lead(right_periodic_lead,right,right_lead_hopping_cm)
    active=np.flatnonzero(np.any(gl>0,axis=1)&np.any(gr>0,axis=1))
    channels=d.shape[1];unit=np.eye(channels,dtype=complex)
    logs=np.full((len(energy),channels),-np.inf)
    maximum_flux_error=0. if check_flux else None
    if len(active):
        base=energy[active,None,None]*unit
        green=np.linalg.inv(base-d[0]-sl[active]);product=green@ul[active]
        scale=np.zeros((len(active),channels))
        def normalize(a):
            norm=np.max(abs(a),axis=1);safe=np.where(norm>0,norm,1.)
            return a/safe[:,None,:],np.log(safe)
        product,increment=normalize(product);scale+=increment
        for i in range(1,len(d)):
            previous=b[i-1];adjoint=previous.conj().T
            inverse=base-d[i]-adjoint@green@previous
            if i==len(d)-1:inverse=inverse-sr[active]
            green=np.linalg.inv(inverse);product=green@adjoint@product
            product,increment=normalize(product);scale+=increment
        outgoing=ur[active].swapaxes(1,2).conj()@product
        with np.errstate(divide='ignore'):
            logprob=logsumexp(np.log(gr[active])[:,:,None]+2*np.log(abs(outgoing)),axis=1)+2*scale+np.log(gl[active])
        if np.any(logprob>flux_tolerance):raise ArithmeticError('coupled-channel incoming transmission exceeds unity')
        logs[active]=np.minimum(logprob,0.)
        if check_flux:
            reverse=np.linalg.inv(base-d[-1]-sr[active])
            for i in range(len(d)-2,0,-1):
                reverse=np.linalg.inv(base-d[i]-b[i]@reverse@b[i].conj().T)
            g00=np.linalg.inv(base-d[0]-sl[active]-b[0]@reverse@b[0].conj().T)
            rootl=np.sqrt(gl[active]);rootr=np.sqrt(gr[active])
            reflection=unit-1j*rootl[:,:,None]*(ul[active].swapaxes(1,2).conj()@g00@ul[active])*rootl[:,None,:]
            transmission=-1j*rootr[:,:,None]*outgoing*(np.exp(scale)*rootl)[:,None,:]
            conservation=(reflection.swapaxes(1,2).conj()@reflection
                          +transmission.swapaxes(1,2).conj()@transmission-unit)
            opened=gl[active]>0;mask=opened[:,:,None]&opened[:,None,:]
            maximum_flux_error=float(np.max(abs(conservation[mask]),initial=0.))
            if maximum_flux_error>flux_tolerance:raise ArithmeticError('coupled-channel coherent flux conservation failed')
    return dict(energies_cm=energy,log_incoming_transmission=logs,incoming_transmission=np.exp(logs),
        cumulative_reaction_probability=np.exp(logsumexp(logs,axis=1)),maximum_flux_error=maximum_flux_error,
        grid_points=len(d),transverse_basis_size=channels,left_thresholds_cm=el,right_thresholds_cm=er,
        closed_virtual_channels_retained=True,reactive_action_inversion=False,
        physical_multidimensional_completeness_qualified=False,
        model='Hermitian block-tridiagonal Schrodinger operator with declared asymptotic leads',energy_batches=1)


def coupled_channel_transmission(grid,potential_cm,energies_cm,*,kinetic_coefficient_cm=None,
        check_flux=True,maximum_channels=64,flux_tolerance=1e-6,maximum_batch_bytes=256*1024**2):
    """Constant-mass fixed-basis adapter to the shared block resolvent.

    ``kinetic_coefficient_cm`` multiplies -d²/ds²; the default uses s in Bohr
    sqrt(amu). Use ``coupled_block_transmission`` for variable metrics or
    transported bases: diagonal adiabatic energies cannot encode transport.
    """
    if np.iscomplexobj(grid):raise ValueError('real reactive coordinate required')
    x=np.asarray(grid,float);v=np.asarray(potential_cm,complex)
    if (x.ndim!=1 or len(x)<5 or not np.all(np.isfinite(x)) or x[1]<=x[0]
            or not np.allclose(np.diff(x),x[1]-x[0],rtol=1e-8,atol=1e-12)
            or v.ndim!=3 or len(v)!=len(x) or v.shape[1]!=v.shape[2]):
        raise ValueError('finite uniform grid and matching channel matrices required')
    if kinetic_coefficient_cm is None:
        from .advanced_tunneling import kinetic_scale_cm
        kinetic_coefficient_cm=kinetic_scale_cm()/2
    if not np.isfinite(kinetic_coefficient_cm) or kinetic_coefficient_cm<=0:
        raise ValueError('positive kinetic coefficient required')
    t=kinetic_coefficient_cm/(x[1]-x[0])**2;unit=np.eye(v.shape[1])
    return coupled_block_transmission(v+2*t*unit,np.broadcast_to(-t*unit,(len(x)-1,)+unit.shape),energies_cm,
        left_threshold_matrix_cm=v[0],right_threshold_matrix_cm=v[-1],left_lead_hopping_cm=t,right_lead_hopping_cm=t,
        check_flux=check_flux,maximum_channels=maximum_channels,flux_tolerance=flux_tolerance,maximum_batch_bytes=maximum_batch_bytes)
