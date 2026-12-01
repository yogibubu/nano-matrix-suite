"""Training-block selection of bounded native interfragment residuals."""
import numpy as np
from scipy.optimize import lsq_linear
from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
from matrix_zaff.interfragment_couplings import BoundedInterfragmentCouplings,InterfragmentSum


def fit_single_well_interfragment(xyz, energies, gradients, *, pairs, pair_groups,
        minimum_distances_angstrom, validation_indices, gradient_directions,
        provenance, observation_weights=None, gradient_weight_bohr=.2,
        energy_tolerance_hartree=1e-4, gradient_tolerance=1e-4,
        minimum_distance_bounds=(.5,1.5), max_evaluations=200):
    """Fit the native radial family while retaining its shape by construction.

    High-level reference energies must already be included in the declared
    targets. No unconstrained radial interpolant is added after this fit.
    Nonnegative linear amplitudes are eliminated at each step; only the
    radial minima enter the outer nonlinear optimization. Excluded energies
    and derivatives never enter either optimization.
    """
    from scipy.optimize import least_squares,nnls
    xyz=np.asarray(xyz,float);energies=np.asarray(energies,float)
    gradients=np.asarray(gradients,float);frames=np.asarray(gradient_directions,float)
    held=np.asarray(validation_indices);re=np.asarray(minimum_distances_angstrom,float)
    weights=np.ones(len(xyz))if observation_weights is None else np.asarray(observation_weights,float)
    groups=tuple(pair_groups);count=max(groups)+1
    if (xyz.ndim!=3 or xyz.shape[-1]!=3 or energies.shape!=(len(xyz),)
            or gradients.shape!=(len(xyz),xyz.shape[1]*3)
            or frames.ndim!=3 or frames.shape[0]!=len(xyz) or frames.shape[2]!=xyz.shape[1]*3
            or not np.allclose(frames@frames.transpose(0,2,1),np.eye(frames.shape[1]),atol=1e-10)
            or held.ndim!=1 or held.dtype.kind not in 'iu' or not len(held)
            or np.any(held<0) or np.any(held>=len(xyz)) or len(set(held))!=len(held)
            or re.shape!=(count,) or weights.shape!=energies.shape
            or not all(np.all(np.isfinite(v))for v in(xyz,energies,gradients,frames,re,weights))
            or np.any(re<=0) or np.any(weights<=0)
            or min(gradient_weight_bohr,energy_tolerance_hartree,gradient_tolerance)<=0
            or not 0<minimum_distance_bounds[0]<minimum_distance_bounds[1]):
        raise ValueError('finite rigid observations, radial references and disjoint excluded indices required')
    train=np.array([i for i in range(len(xyz))if i not in held])
    if not len(train):raise ValueError('fitting configurations required')
    template=InterfragmentInversePower(tuple(map(tuple,pairs)),groups,np.zeros((count,4)),provenance=provenance)
    design=template.design(xyz);force=frames@template.gradient_design(xyz)
    blocks=np.concatenate((design[:,None],gradient_weight_bohr*force),axis=1)
    target=np.column_stack((energies,gradient_weight_bohr*np.einsum('nij,nj->ni',frames,gradients)))
    a=(blocks[train]*weights[train,None,None]).reshape(-1,count*4)
    b=(target[train]*weights[train,None]).ravel()
    energy_scale=max(float(np.linalg.norm(b)),1e-12)
    floor=1e-14

    def solve(log_minima):
        x0=(template.reference_distance_angstrom/np.exp(log_minima))**2
        transform=np.zeros((count*4,count*3))
        for i,x in enumerate(x0):
            transform[4*i:4*i+4,3*i:3*i+3]=[[0,0,-x/2],[0,-x*x/3,1/3],[-x/5,1/5,0],[1/6,0,0]]
        system=a@transform;norm=np.maximum(np.linalg.norm(system,axis=0),1e-30)
        # A strictly positive floor retains the same analytic shape even
        # when a least-squares optimum lies on an amplitude boundary.
        offset=system@np.full(count*3,floor)
        solution,_=nnls(system/norm,(b-offset)/energy_scale,maxiter=50*count*3)
        amplitude=(solution*energy_scale/norm+floor).reshape(count,3)
        return transform@amplitude.ravel(),amplitude

    def residual(log_minima):
        coefficient,_=solve(log_minima)
        return (a@coefficient-b)/energy_scale

    optimized=least_squares(residual,np.log(re),bounds=(np.log(re*minimum_distance_bounds[0]),
        np.log(re*minimum_distance_bounds[1])),max_nfev=max_evaluations,
        ftol=1e-10,xtol=1e-10,gtol=1e-10)
    coefficient,amplitude=solve(optimized.x)
    model=InterfragmentInversePower.single_well(pairs,groups,np.exp(optimized.x),amplitude,
                                               provenance=provenance)
    delta=blocks@coefficient-target
    def stats(indices):
        return dict(energy_max_hartree=float(abs(delta[indices,0]).max()),
            energy_rms_hartree=float(np.sqrt(np.mean(delta[indices,0]**2))),
            tangent_gradient_max_hartree_per_bohr=float(abs(delta[indices,1:]).max()/gradient_weight_bohr))
    training=stats(train);validation=stats(held);shape=model.radial_shape_certificate()
    report=dict(training=training,validation=validation,radial_shape=shape,
        optimizer_converged=bool(optimized.success),external_validation_used_for_selection=False,
        radial_minima_angstrom=np.exp(optimized.x).tolist(),positive_amplitudes_hartree=amplitude.tolist(),
        additive_radial_interpolation=False,provenance=provenance,
        qualified=bool(optimized.success and shape['passed']
            and training['energy_max_hartree']<=energy_tolerance_hartree
            and training['tangent_gradient_max_hartree_per_bohr']<=gradient_tolerance
            and validation['energy_max_hartree']<=energy_tolerance_hartree
            and validation['tangent_gradient_max_hartree_per_bohr']<=gradient_tolerance))
    return model,report


def select_native_interfragment_residual(xyz,energies,gradients,*,pairs,pair_groups,
        validation_indices,gradient_directions,observation_weights,provenance,
        coupling_orders=(0,2,3),regularizations=(1e-6,1e-3,.1,10.),
        gradient_weight_bohr=.2,energy_tolerance_hartree=1e-4,gradient_tolerance=1e-4,
        radial_anchor=None,calibration_indices=()):
    """Keep complete configurations out of both fit and model selection.

    Pair coefficients and bounded two/three-factor terms are fitted jointly.
    The positive highest pair power protects collision behaviour. A nonzero
    ridge prior resolves unobserved coefficient combinations explicitly; no
    full observed rank is inferred from that regularization.
    """
    xyz=np.asarray(xyz,float);energy=np.asarray(energies,float);gradient=np.asarray(gradients,float)
    frames=np.asarray(gradient_directions,float);weights=np.asarray(observation_weights,float)
    held=np.asarray(validation_indices)
    if (xyz.ndim!=3 or xyz.shape[-1]!=3 or energy.shape!=(len(xyz),)
            or gradient.shape!=(len(xyz),xyz.shape[1]*3) or frames.ndim!=3
            or frames.shape[0]!=len(xyz) or frames.shape[2]!=xyz.shape[1]*3
            or weights.shape!=energy.shape or np.any(weights<=0)
            or held.ndim!=1 or not len(held) or held.dtype.kind not in 'iu'
            or np.any(held<0) or np.any(held>=len(xyz)) or len(set(held))!=len(held)
            or not all(np.all(np.isfinite(v))for v in(xyz,energy,gradient,frames,weights))
            or not np.allclose(frames@frames.transpose(0,2,1),np.eye(frames.shape[1]),atol=1e-10)
            or any(v not in(0,2,3)for v in coupling_orders) or not coupling_orders
            or any(not np.isfinite(v)or v<=0 for v in regularizations)
            or min(gradient_weight_bohr,energy_tolerance_hartree,gradient_tolerance)<=0):
        raise ValueError('finite compatible rigid E/G blocks and fixed positive fitting settings required')
    train=np.array([i for i in range(len(xyz))if i not in held]);groups=tuple(pair_groups)
    if len(train)<3:raise ValueError('at least three training configurations required for block selection')
    pair=InterfragmentInversePower(tuple(map(tuple,pairs)),groups,np.zeros((max(groups)+1,4)),provenance=provenance)
    pd,pg=pair.design(xyz),frames@pair.gradient_design(xyz)
    projected=np.einsum('nij,nj->ni',frames,gradient)
    target=np.concatenate((energy[:,None],gradient_weight_bohr*projected),axis=1)
    anchor_indices=np.asarray(calibration_indices,int)
    if (anchor_indices.ndim!=1 or len(set(anchor_indices))!=len(anchor_indices)
            or any(i not in train for i in anchor_indices)):
        raise ValueError('calibration indices must be distinct retained training configurations')
    if radial_anchor is not None:
        anchor_indices=np.asarray(radial_anchor['reference_indices'],int)
        value_weights=np.asarray(radial_anchor['value_weights'],float)
        derivative_weights=np.asarray(radial_anchor['derivative_weights'],float)
        radial_gradient=np.asarray(radial_anchor['cartesian_radial_gradient'],float)
        if (anchor_indices.ndim!=1 or not 3<=len(anchor_indices)<=5
                or len(set(anchor_indices))!=len(anchor_indices)
                or any(i not in train for i in anchor_indices)
                or value_weights.shape!=(len(xyz),len(anchor_indices))
                or derivative_weights.shape!=value_weights.shape
                or radial_gradient.shape!=gradient.shape
                or not all(np.all(np.isfinite(v))for v in(value_weights,derivative_weights,radial_gradient))
                or not np.allclose(value_weights[anchor_indices],np.eye(len(anchor_indices)),atol=1e-9)):
            raise ValueError('fixed training-only radial reference operators required')
        radial_tangent=np.einsum('nij,nj->ni',frames,radial_gradient)
        original=energy.copy()
        target[:,0]-=value_weights@original[anchor_indices]
        target[:,1:]-=gradient_weight_bohr*radial_tangent*(derivative_weights@original[anchor_indices])[:,None]
    cv_indices=np.array([i for i in train if i not in anchor_indices])
    if len(cv_indices)<3:raise ValueError('at least three noncalibration training configurations required')
    choices=[];systems={}
    for order in coupling_orders:
        terms=BoundedInterfragmentCouplings.terms(max(groups)+1,order)
        template=BoundedInterfragmentCouplings(pair.pairs,groups,terms,np.zeros(len(terms)),provenance)
        design=np.concatenate((pd,template.design(xyz)),axis=1)
        force=np.concatenate((pg,frames@template.gradient_design(xyz)),axis=2)
        blocks=np.concatenate((design[:,None,:],gradient_weight_bohr*force),axis=1)
        if radial_anchor is not None:
            reference=design[anchor_indices].copy()
            blocks[:,0]-=value_weights@reference
            blocks[:,1:]-=gradient_weight_bohr*radial_tangent[:,:,None]*(derivative_weights@reference)[:,None,:]
        systems[order]=(template,blocks)
        def solve(indices,regularization):
            a=(blocks[indices]*weights[indices,None,None]).reshape(-1,blocks.shape[-1])
            b=(target[indices]*weights[indices,None]).ravel()
            norm=np.linalg.norm(a,axis=0)
            if np.any(norm<=0):raise ValueError('unobserved native residual column')
            normalized=a/norm
            augmented=np.vstack((normalized,np.sqrt(regularization)*np.eye(len(norm))))
            rhs=np.r_[b,np.zeros(len(norm))]
            lower=np.full(len(norm),-np.inf);lower[3:pd.shape[1]:4]=0.
            fit=lsq_linear(augmented,rhs,bounds=(lower,np.inf),tol=1e-12,max_iter=1000)
            if not fit.success:raise ValueError('bounded native fit did not converge')
            return fit.x/norm,normalized
        for regularization in regularizations:
            errors=[]
            for k in cv_indices:
                coefficient,_=solve(train[train!=k],regularization)
                error=(blocks[k]@coefficient-target[k])*weights[k]
                errors.append(float(error@error))
            choices.append(dict(maximum_factors=order,regularization=float(regularization),
                training_block_cv_score=float(np.mean(errors)),parameter_count=blocks.shape[-1]))
    best=min(choices,key=lambda v:v['training_block_cv_score'])
    template,blocks=systems[best['maximum_factors']]
    # Rebuild the same selected system explicitly; the loop closure above
    # must not retain the basis belonging to a different candidate.
    a=(blocks[train]*weights[train,None,None]).reshape(-1,blocks.shape[-1]);b=(target[train]*weights[train,None]).ravel()
    norm=np.linalg.norm(a,axis=0);normalized=a/norm
    augmented=np.vstack((normalized,np.sqrt(best['regularization'])*np.eye(len(norm))))
    lower=np.full(len(norm),-np.inf);lower[3:pd.shape[1]:4]=0.
    fit=lsq_linear(augmented,np.r_[b,np.zeros(len(norm))],bounds=(lower,np.inf),tol=1e-12,max_iter=1000)
    if not fit.success:raise ValueError('selected native fit did not converge')
    coefficient=fit.x/norm
    pair=InterfragmentInversePower(pair.pairs,groups,coefficient[:pd.shape[1]].reshape(-1,4),provenance=provenance)
    coupling=BoundedInterfragmentCouplings(pair.pairs,groups,template.monomials,coefficient[pd.shape[1]:],provenance)
    InterfragmentSum(pair,coupling)
    prediction=np.einsum('ni,i->n',blocks[:,0],coefficient)
    force=np.einsum('nij,j->ni',blocks[:,1:],coefficient)/gradient_weight_bohr
    de=prediction-target[:,0];dg=force-target[:,1:]/gradient_weight_bohr
    def stats(indices):
        return dict(count=len(indices),energy_rms_hartree=float(np.sqrt(np.mean(de[indices]**2))),
            energy_max_hartree=float(np.max(abs(de[indices]))),
            tangent_gradient_rms_hartree_per_bohr=float(np.sqrt(np.mean(dg[indices]**2))),
            tangent_gradient_max_hartree_per_bohr=float(np.max(abs(dg[indices]))))
    test=stats(held)
    report=dict(training=stats(train),validation=test,candidates=choices,selection=best,
        external_validation_used_for_selection=False,observed_rank=int(np.linalg.matrix_rank(normalized)),
        radial_calibration_indices=anchor_indices.tolist(),cv_configuration_indices=cv_indices.tolist(),
        radial_replacement_in_model_selection=radial_anchor is not None,
        parameter_count=len(coefficient),ridge_prior_on_unobserved_combinations=True,
        gradient_scope='rigid-fragment tangent only',validation_indices=held.tolist(),
        qualified=bool(test['energy_max_hartree']<=energy_tolerance_hartree and test['tangent_gradient_max_hartree_per_bohr']<=gradient_tolerance),
        energy_tolerance_hartree=energy_tolerance_hartree,gradient_tolerance_hartree_per_bohr=gradient_tolerance,
        pair_core_coefficients_positive=bool(np.all(pair.coefficients_hartree[:,-1]>0)),
        preserved_limits='bounded correction at collisions; R^-4 or faster correction at separation',provenance=provenance)
    report['sample_error_qualified']=bool(report['qualified']and report['pair_core_coefficients_positive'])
    # Bounded values and a positive highest power do not preserve the
    # monotonic branches of a ZAFF radial function. This legacy free-basis
    # experiment is diagnostic, even if its finite control errors are small.
    report['physical_shape_qualified']=False
    report['qualified']=False
    return pair,coupling,report
