"""Match sparse measured modal derivatives to native ZAFF corrections.

Only supplied derivative entries are observations. Missing and unprinted entries
are never replaced with zero-energy or zero-derivative pseudo-measurements.
Native corrections start at degree three, preserving reference E/G/H exactly.
"""
from itertools import permutations,combinations
import numpy as np
from scipy.linalg import lstsq
from matrix_gf.harmonic import CM_PER_HARTREE
from types import SimpleNamespace
from matrix_chem.primitive_coordinates import primitive_b_matrix,eval_primitives
from matrix_zaff.basic_primitive_derivative import analytic_basic_primitive_second_derivative
from .asymptotic_pic import AsymptoticPicCorrection


def native_factor_modal_two_jet(primitives,reference_angstrom,displacements_angstrom):
    """First/second jets of the catalog's unit-normalized native factors."""
    xyz=np.asarray(reference_angstrom,float);dx=np.asarray(displacements_angstrom,float).reshape(len(displacements_angstrom),-1).T
    q=eval_primitives(primitives,xyz);first=primitive_b_matrix(primitives,xyz)@dx
    second=np.zeros((len(primitives),dx.shape[1],dx.shape[1]))
    for i,p in enumerate(primitives):
        item=SimpleNamespace(function={'bond':'R','angle':'A','dihedral':'D','out_of_plane':'U'}[p.kind],atoms=tuple(a+1 for a in p.atoms))
        h=np.zeros((xyz.size,xyz.size))
        for a,b,v in analytic_basic_primitive_second_derivative(item,xyz).entries:h[a,b]+=v
        second[i]=dx.T@h@dx
        curvature=-2/q[i] if p.kind=='bond' else 1/np.tan(q[i]) if p.kind=='angle' else 0.
        second[i]+=curvature*np.outer(first[i],first[i])
    return first,second


def native_modal_derivative_design(first,second,factors,indices,*,maximum_matrix_bytes=8*1024**3):
    """Exact third/fourth product rule for existing native cubic/quartic factors.

    Every support-bond switch starts at degree four, so cannot change the
    third/fourth jet of a correction whose leading degree is at least three.
    This does not replace those switches in the production evaluator.
    """
    rows=tuple(tuple(k) for k in indices)
    if not rows:raise ValueError('at least one measured derivative required')
    degree=len(rows[0]);factors=tuple(factors)
    if degree not in (3,4) or any(len(k)!=degree for k in rows):raise ValueError('one derivative order per design required')
    if len(rows)*len(factors)*8>maximum_matrix_bytes:raise MemoryError('native derivative design exceeds declared budget')
    result=np.zeros((len(rows),len(factors)))
    for leading in (3,4):
        positions=[];products=[]
        for j,term in enumerate(factors):
            if any(t.form not in ('native','inverse_distance','sin') or t.harmonic!=1 for t in term):raise ValueError('unsupported local factor jet')
            expanded=tuple(t.primitive_index for t in term for _ in range(t.power))
            if len(expanded)==leading:positions.append(j);products.append(expanded)
        if not positions or leading>degree:continue
        product=np.array(products,int);block=np.zeros((len(rows),len(product)))
        for row,key in enumerate(rows):
            if degree==leading:
                for order in permutations(range(degree)):
                    v=np.ones(len(product))
                    for factor,axis in enumerate(order):v*=first[product[:,factor],key[axis]]
                    block[row]+=v
            else:
                for pair in combinations(range(4),2):
                    singles=[i for i in range(4) if i not in pair]
                    for double in range(3):
                        others=[i for i in range(3) if i!=double]
                        for order in permutations(singles):
                            block[row]+=second[product[:,double],key[pair[0]],key[pair[1]]]*first[product[:,others[0]],key[order[0]]]*first[product[:,others[1]],key[order[1]]]
        result[:,positions]=block
    return result


def fit_native_modal_derivatives(first,second,factors,observed_cubic,observed_quartic,baseline_cubic,baseline_quartic,*,relative_rank_cutoff=1e-9,maximum_matrix_bytes=8*1024**3,equilibrate_columns=False,coefficient_factor_scales=None,maximum_scaled_coefficient_hartree=None,maximum_solver_iterations=1000,minimum_native_energy_norm=False,quartic_ridge_strengths=None,quartic_coefficient_energy_limit_hartree=None,joint_native_energy_fit=False):
    """Rank-revealing local fit, with no global-PES acceptance implied.

    Coefficients use the catalog's angstrom/radian native convention. The
    The default minimum Euclidean norm resolves coefficient freedoms. With an
    explicit energy bound, each coefficient times its declared native factor
    scales is bounded in Hartree instead. Neither fit certifies the shape of
    the potential; coupled field/minima checks are required afterwards.
    """
    if joint_native_energy_fit:
        if not minimum_native_energy_norm or maximum_scaled_coefficient_hartree is not None or equilibrate_columns:
            raise ValueError('joint fit requires the native energy norm without box bounds or column equilibration')
        return fit_joint_native_modal_derivatives(first,second,factors,observed_cubic,observed_quartic,
            baseline_cubic,baseline_quartic,coefficient_factor_scales=coefficient_factor_scales,
            ridge_strengths=quartic_ridge_strengths,
            coefficient_energy_limit_hartree=quartic_coefficient_energy_limit_hartree,
            relative_rank_cutoff=relative_rank_cutoff,maximum_matrix_bytes=maximum_matrix_bytes)
    factors=tuple(factors);degrees=np.array([sum(t.power for t in f) for f in factors])
    if np.any((degrees!=3)&(degrees!=4)):raise ValueError('corrections must start at cubic/quartic order')
    bounded=maximum_scaled_coefficient_hartree is not None
    if bounded or minimum_native_energy_norm:
        scales=np.asarray(coefficient_factor_scales,float)
        if (scales.shape!=(len(first),) or not np.all(np.isfinite(scales)) or np.any(scales<=0)
                or (bounded and (not np.isfinite(maximum_scaled_coefficient_hartree) or maximum_scaled_coefficient_hartree<=0))
                or maximum_solver_iterations<1 or equilibrate_columns):
            raise ValueError('bounded fit needs positive native factor scales, coefficient energy bound and iteration budget')
        products=np.array([np.prod([scales[t.primitive_index]**t.power for t in f]) for f in factors])
    coefficients=np.zeros(len(factors));report={}
    if quartic_ridge_strengths is not None:
        strengths=tuple(float(v) for v in quartic_ridge_strengths)
        if (not minimum_native_energy_norm or bounded or not strengths
                or any(not np.isfinite(v) or v<1e-5 for v in strengths)
                or list(strengths)!=sorted(set(strengths),reverse=True)
                or quartic_coefficient_energy_limit_hartree is None
                or not np.isfinite(quartic_coefficient_energy_limit_hartree)
                or quartic_coefficient_energy_limit_hartree<=0):
            raise ValueError('native ridge needs a positive energy limit and explicit decreasing strengths >= 1e-5')
    for order,observed,baseline in [(3,observed_cubic,baseline_cubic),(4,observed_quartic,baseline_quartic)]:
        keys=tuple(sorted(observed));active=np.flatnonzero(degrees==order)
        design=native_modal_derivative_design(first,second,tuple(factors[i] for i in active),keys,maximum_matrix_bytes=maximum_matrix_bytes)
        target=np.array([observed[k]-baseline[k] for k in keys],float)
        if order==4:
            cubic=np.flatnonzero((degrees==3)&(coefficients!=0))
            previous=native_modal_derivative_design(first,second,tuple(factors[i] for i in cubic),keys,maximum_matrix_bytes=maximum_matrix_bytes)
            target-=previous@coefficients[cubic]
        solver={}
        if order==4 and quartic_ridge_strengths is not None:
            from scipy.linalg import eigh
            # Observation-space ridge: one Gram factorization serves the
            # whole regularization path, even with many more native terms.
            matrix=design/products[active][None,:]
            gram=matrix@matrix.T
            eigenvalues,vectors=eigh(gram,check_finite=False)
            eigenvalues=np.maximum(eigenvalues,0.)
            spectral_max=float(eigenvalues[-1])
            if spectral_max<=0:raise ValueError('no quartic response to native products')
            projected=vectors.T@target;trials=[];chosen=None
            for strength in strengths:
                penalty=strength**2*spectral_max
                dual=vectors@(projected/(eigenvalues+penalty))
                energies=matrix.T@dual
                prediction=vectors@(eigenvalues*projected/(eigenvalues+penalty))
                difference=prediction-target
                maximum=float(np.max(abs(energies))/CM_PER_HARTREE)
                trials.append(dict(relative_strength=strength,
                    maximum_coefficient_energy_hartree=maximum,
                    coefficient_energy_norm_hartree=float(np.linalg.norm(energies)/CM_PER_HARTREE),
                    maximum_residual_cm=float(np.max(abs(difference))),
                    rms_residual_cm=float(np.sqrt(np.mean(difference**2)))))
                if maximum<=quartic_coefficient_energy_limit_hartree:
                    chosen=(strength,energies.copy(),penalty)
            if chosen is None:raise ValueError('explicit ridge path does not meet the native coefficient energy limit')
            strength,energies,penalty=chosen
            values=energies/products[active]
            rank=int(np.count_nonzero(eigenvalues>penalty))
            solver=dict(method='observation_space_native_energy_ridge',success=True,
                selected_relative_strength=strength,regularization_path=trials,
                coefficient_energy_limit_hartree=float(quartic_coefficient_energy_limit_hartree),
                observation_space_factorization_reused=True)
        elif bounded:
            from scipy.optimize import minimize
            # Variables are coefficient energies at the declared factor scales.
            # The box prevents weakly determined directions acquiring huge
            # compensating coefficients. Zero is the starting correction.
            conversion=maximum_scaled_coefficient_hartree*CM_PER_HARTREE/products[active]
            matrix=design*conversion[None,:]
            normalization=max(float(np.linalg.norm(target)),1.)
            matrix/=normalization
            rhs=target/normalization
            # Cubic systems are smaller. If their unconstrained solution is
            # already inside the declared box, it is also the constrained
            # optimum and needs no iterative approximation.
            if order==3:
                initial,_,_,_=lstsq(matrix,rhs,cond=relative_rank_cutoff,lapack_driver='gelsy')
            else:initial=np.zeros(len(active))
            if order==3 and np.max(abs(initial))<=1.:
                optimum=SimpleNamespace(x=initial,success=True,
                    message='unconstrained cubic optimum satisfies coefficient bound',nit=0)
            else:
                # Change solver variables only: column equilibration must not
                # change the physical coefficient bounds or observation weights.
                column_norm=np.linalg.norm(matrix,axis=0)
                column_norm=np.where(column_norm>0,column_norm,1.)
                matrix/=column_norm[None,:]
                def objective(y):
                    error=matrix@y-rhs
                    return .5*float(error@error),matrix.T@error
                optimum=minimize(objective,np.clip(initial,-1.,1.)*column_norm,jac=True,method='L-BFGS-B',
                    bounds=list(zip(-column_norm,column_norm)),
                    options=dict(maxiter=maximum_solver_iterations,ftol=1e-14,gtol=1e-10,maxcor=20))
                optimum.x=optimum.x/column_norm
            values=conversion*optimum.x
            rank=None
            solver=dict(method='bounded_native_coefficient_energy',success=bool(optimum.success),
                        message=str(optimum.message),iterations=int(optimum.nit),
                        maximum_scaled_coefficient_hartree=float(maximum_scaled_coefficient_hartree),
                        saturated_coefficients=int(np.count_nonzero(abs(optimum.x)>1-1e-6)),
                        iterative_column_preconditioning=True,
                        maximum_box_fraction=float(np.max(abs(optimum.x))))
        elif minimum_native_energy_norm:
            # Minimize coefficient energies at fixed native scales, rather
            # than rewarding columns with a small observed response.
            values,_,rank,_=lstsq(design/products[active][None,:],target,
                                  cond=relative_rank_cutoff,lapack_driver='gelsy')
            values/=products[active]
            solver=dict(method='minimum_native_coefficient_energy',resolved_rank=int(rank))
        elif equilibrate_columns:
            from .native_nonlocal_support import equilibrated_minimum_norm_fit
            values,solver=equilibrated_minimum_norm_fit(design,target,relative_rank_cutoff=relative_rank_cutoff)
            rank=solver['resolved_rank']
        else:
            values,_,rank,_=lstsq(design,target,cond=relative_rank_cutoff,lapack_driver='gelsy')
        coefficients[active]=values
        residual=design@values-target
        report[str(order)]=dict(observed_entries=len(keys),candidate_count=len(active),resolved_rank=None if rank is None else int(rank),maximum_residual_cm=float(np.max(abs(residual))),rms_residual_cm=float(np.sqrt(np.mean(residual**2))),solver=solver)
        worst=np.argsort(abs(residual))[-10:][::-1]
        report[str(order)]['largest_residuals']=[dict(indices_zero_based=[int(k) for k in keys[i]],
            observed_cm=float(observed[keys[i]]),residual_cm=float(residual[i]),
            response_row_norm=float(np.linalg.norm(design[i]))) for i in worst]
        if order==4:
            errors=dict(zip(keys,residual))
            modes=range(first.shape[1])
            needed=[tuple(sorted((i,i,j,j))) for i in modes for j in modes]
            if all(k in errors for k in needed):
                shifts=[sum(errors[tuple(sorted((i,i,j,j)))] for j in modes)/8 for i in modes]
                report['source_gauge_quartic_fundamental_shift_error_cm']=shifts
                report['quartic_shift_error_scope']='first-order quartic combination in supplied source scaling only; excludes cubic errors, resonances and composite-mode transformation; not a physical oscillator shift for imaginary source modes'
    report.update(unprinted_derivatives_used_as_zero=False,off_reference_quartic_targets_used=False,reference_EGH_changed=False,physical_field_qualified=False,column_equilibration=equilibrate_columns)
    if bounded or minimum_native_energy_norm:report['coefficient_factor_scales']=scales.tolist()
    report['minimum_native_energy_norm']=minimum_native_energy_norm
    return tuple(AsymptoticPicCorrection(float(c)/CM_PER_HARTREE,f) for c,f in zip(coefficients,factors) if abs(c)>1e-14),report


def fit_joint_native_modal_derivatives(first,second,factors,observed_cubic,observed_quartic,
        baseline_cubic,baseline_quartic,*,coefficient_factor_scales,ridge_strengths,
        coefficient_energy_limit_hartree,relative_rank_cutoff=1e-9,
        maximum_matrix_bytes=8*1024**3):
    """Minimize the combined native coefficient norm with fixed cubic data.

    Quartic fitting may change cubic parameters only in the null space of the
    measured cubic observations. The analytic fourth-order response of those
    cubic native products is included. Missing modal observations stay absent.
    No physical-PES or spectral qualification is granted by this local solve.
    """
    from scipy.linalg import svd, eigh
    factors=tuple(factors);degrees=np.array([sum(t.power for t in f) for f in factors])
    scales=np.asarray(coefficient_factor_scales,float)
    strengths=tuple(float(v) for v in (() if ridge_strengths is None else ridge_strengths))
    if (np.any((degrees!=3)&(degrees!=4)) or scales.shape!=(len(first),)
            or not np.all(np.isfinite(scales)) or np.any(scales<=0)
            or not strengths or any(not np.isfinite(v) or v<1e-5 for v in strengths)
            or list(strengths)!=sorted(set(strengths),reverse=True)
            or coefficient_energy_limit_hartree is None
            or not np.isfinite(coefficient_energy_limit_hartree) or coefficient_energy_limit_hartree<=0
            or not np.isfinite(relative_rank_cutoff) or relative_rank_cutoff<=0):
        raise ValueError('joint native fit needs positive scales, decreasing ridge path and coefficient energy limit')
    indices3=np.flatnonzero(degrees==3);indices4=np.flatnonzero(degrees==4)
    if not len(indices3) or not len(indices4) or not observed_cubic or not observed_quartic:
        raise ValueError('joint fit requires nonempty cubic and quartic observations and catalogs')
    keys3=tuple(sorted(observed_cubic));keys4=tuple(sorted(observed_quartic))
    products=np.array([np.prod([scales[t.primitive_index]**t.power for t in f]) for f in factors])
    terms3=tuple(factors[i] for i in indices3);terms4=tuple(factors[i] for i in indices4)
    a=native_modal_derivative_design(first,second,terms3,keys3,maximum_matrix_bytes=maximum_matrix_bytes)
    a/=products[indices3][None,:]
    target3=np.array([observed_cubic[k]-baseline_cubic[k] for k in keys3])
    u,s,vt=svd(a,full_matrices=False,check_finite=False,lapack_driver='gesdd')
    rank3=int(np.count_nonzero(s>s[0]*relative_rank_cutoff))
    row_basis=vt[:rank3]
    initial=row_basis.T@((u[:,:rank3].T@target3)/s[:rank3])
    c=native_modal_derivative_design(first,second,terms3,keys4,maximum_matrix_bytes=maximum_matrix_bytes)
    c/=products[indices3][None,:]
    b=native_modal_derivative_design(first,second,terms4,keys4,maximum_matrix_bytes=maximum_matrix_bytes)
    b/=products[indices4][None,:]
    target4=np.array([observed_quartic[k]-baseline_quartic[k] for k in keys4])
    residual_target=target4-c@initial
    projected=c@row_basis.T
    gram=b@b.T+c@c.T-projected@projected.T
    eigenvalues,vectors=eigh((gram+gram.T)/2,check_finite=False)
    negative_min=float(eigenvalues[0]);spectral_max=float(eigenvalues[-1])
    if spectral_max<=0 or negative_min < -1e-8*spectral_max:
        raise ValueError('joint projected Gram matrix is not numerically positive semidefinite')
    eigenvalues=np.maximum(eigenvalues,0.);rhs=vectors.T@residual_target
    trials=[];chosen=None
    for strength in strengths:
        penalty=strength**2*spectral_max
        dual=vectors@(rhs/(eigenvalues+penalty))
        change=c.T@dual-row_basis.T@(projected.T@dual)
        energy3=initial+change;energy4=b.T@dual
        error3=a@energy3-target3;error4=c@energy3+b@energy4-target4
        maximum=float(max(np.max(abs(energy3)),np.max(abs(energy4)))/CM_PER_HARTREE)
        trial=dict(relative_strength=strength,maximum_coefficient_energy_hartree=maximum,
            cubic_maximum_residual_cm=float(np.max(abs(error3))),
            quartic_maximum_residual_cm=float(np.max(abs(error4))),
            quartic_rms_residual_cm=float(np.sqrt(np.mean(error4**2))),
            combined_coefficient_energy_norm_hartree=float(np.hypot(np.linalg.norm(energy3),np.linalg.norm(energy4))/CM_PER_HARTREE))
        trials.append(trial)
        if maximum<=coefficient_energy_limit_hartree and np.max(abs(error3))<=1e-6:
            chosen=(energy3.copy(),energy4.copy(),error3.copy(),error4.copy(),strength,penalty)
    if chosen is None:raise ValueError('joint ridge path fails the declared coefficient limit or fixed cubic observations')
    energy3,energy4,error3,error4,strength,penalty=chosen
    coefficients=np.zeros(len(factors));coefficients[indices3]=energy3/products[indices3];coefficients[indices4]=energy4/products[indices4]
    report={}
    for degree,keys,observed,indices,error in ((3,keys3,observed_cubic,indices3,error3),(4,keys4,observed_quartic,indices4,error4)):
        report[str(degree)]=dict(observed_entries=len(keys),candidate_count=len(indices),
            resolved_rank=rank3 if degree==3 else int(np.count_nonzero(eigenvalues>penalty)),
            maximum_residual_cm=float(np.max(abs(error))),rms_residual_cm=float(np.sqrt(np.mean(error**2))),
            solver=dict(method='joint_native_energy_nullspace_ridge',success=True,
                selected_relative_strength=strength,regularization_path=trials,
                coefficient_energy_limit_hartree=float(coefficient_energy_limit_hartree),
                cubic_observations_preserved=True,joint_cubic_and_quartic_optimization=True,
                projected_gram_minimum_eigenvalue=negative_min))
        worst=np.argsort(abs(error))[-10:][::-1]
        report[str(degree)]['largest_residuals']=[dict(indices_zero_based=[int(k) for k in keys[i]],
            observed_cm=float(observed[keys[i]]),residual_cm=float(error[i])) for i in worst]
    report.update(unprinted_derivatives_used_as_zero=False,off_reference_quartic_targets_used=False,
        reference_EGH_changed=False,physical_field_qualified=False,column_equilibration=False,
        coefficient_factor_scales=scales.tolist(),minimum_native_energy_norm=True,
        joint_native_energy_fit=True)
    return tuple(AsymptoticPicCorrection(float(c)/CM_PER_HARTREE,f) for c,f in zip(coefficients,factors) if abs(c)>1e-14),report


def complete_native_quartic_catalog(primitives,first,existing_factors,*,relative_rank_cutoff=1e-9,complete_cubic=False):
    """Complete the quartic response with a rank-certified native coordinate view.

    A local rank failure is resolved by adding native products, including four
    distinct primitives. This adds candidate functions, not zero observations
    for unmeasured four-distinct modal derivatives. Every product retains its
    production support-bond switches.
    """
    from itertools import combinations_with_replacement
    from scipy.linalg import qr
    from .asymptotic_pic import AsymptoticPicFactor
    a=np.asarray(first,float)
    _,r,pivots=qr(a.T,mode='economic',pivoting=True)
    diagonal=abs(np.diag(r));rank=int(np.count_nonzero(diagonal>diagonal[0]*relative_rank_cutoff))
    if rank!=a.shape[1]:raise ValueError('native factors do not span the declared modal space')
    selected=tuple(sorted(int(i) for i in pivots[:rank]))
    extra=[]
    rows=(row for degree in ((3,4) if complete_cubic else (4,)) for row in combinations_with_replacement(selected,degree))
    for row in rows:
        extra.append(tuple(AsymptoticPicFactor(i,'inverse_distance' if primitives[i].kind=='bond' else 'native' if primitives[i].kind=='angle' else 'sin',row.count(i)) for i in sorted(set(row))))
    combined=tuple(dict.fromkeys(tuple(existing_factors)+tuple(extra)))
    return combined,dict(native_coordinate_rank=rank,selected_primitive_indices_zero_based=selected,added_native_functions=len(combined)-len(existing_factors),cubic_completion=bool(complete_cubic),unmeasured_derivative_observations_added=0)
