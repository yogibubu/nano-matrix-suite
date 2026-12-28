"""Reference-anchored selection of complete asymmetric Fourier pair blocks."""
import itertools
import numpy as np

from matrix_qm.surface_fit import (ArchitectLinearConstraint, ArchitectLinearFitProblem,
                                   fit_architect_linear_surface)


def torsion_pair_response(phases, origin, axes, pair=None):
    phase=np.asarray(phases,dtype=float);delta=phase-np.asarray(origin)
    if phase.ndim!=2 or phase.shape[1]!=2 or not np.all(np.isfinite(delta)):
        raise ValueError('two finite torsional phases are required per geometry')
    columns=[np.c_[np.ones(len(phase)),np.zeros((len(phase),2))]];factors=[{},{}]
    for axis in (0,1):
        for n in axes[axis]:
            if int(n)!=n or n<1:raise ValueError('positive integer Fourier orders required')
            a=n*delta[:,axis];local=[]
            for value,d in ((np.cos(a)-1,-n*np.sin(a)),(np.sin(a),n*np.cos(a))):
                g=np.zeros((len(phase),2));g[:,axis]=d
                c=np.c_[value,g];columns.append(c);local.append(c)
            factors[axis][n]=local
    if pair is not None:
        if any(pair[i] not in factors[i] for i in (0,1)):
            raise ValueError('pair orders must belong to the corresponding axis')
        for left,right in itertools.product(factors[0][pair[0]],factors[1][pair[1]]):
            columns.append(np.c_[left[:,0]*right[:,0],
                left[:,1:]*right[:,:1]+right[:,1:]*left[:,:1]])
    return np.stack(columns,axis=2)


def select_reference_anchored_torsion_pair(phases, qm_energy, baseline_energy,
        qm_angular_gradients, baseline_angular_gradients, *,
        harmonic_sets=((1,),(2,),(3,),(1,2),(1,3),(2,3),(1,2,3)),
        regularizations=(0.,.01,.1,1.,10.)):
    """Use training data only; its first geometry is the fixed reference.

    Complete four-component pair blocks are selected independently of the
    two additive supports. E and both derivatives at the reference are exact
    conditions. Each CV fold removes all three observations of one other
    geometry. Regularization never supplies missing observational rank.
    """
    phase=np.asarray(phases,dtype=float)
    eq,eb,gq,gb=(np.asarray(v,dtype=float) for v in
                (qm_energy,baseline_energy,qm_angular_gradients,baseline_angular_gradients))
    n=len(phase)
    if n<4 or eq.shape!=(n,) or eb.shape!=(n,) or gq.shape!=(n,2) or gb.shape!=(n,2):
        raise ValueError('at least four paired training geometries are required')
    if not all(np.all(np.isfinite(v)) for v in (eq,eb,gq,gb)):
        raise ValueError('finite energy and angular-gradient observations required')
    origin=phase[0];zero=eq[0]-eb[0];target=np.c_[eq-eb-zero,gq-gb]
    candidates=[];solutions=[]
    for axes in itertools.product(harmonic_sets,repeat=2):
        for pair in [None]+list(itertools.product(*axes)):
            design=torsion_pair_response(phase,origin,axes,pair)
            labels=tuple(map(str,range(design.shape[-1])))
            constraints=tuple(ArchitectLinearConstraint('reference_'+str(row),
                dict(zip(labels,design[0,row],strict=True)),float(target[0,row])) for row in range(3))
            for ridge in regularizations:
                if not np.isfinite(ridge) or ridge<0:raise ValueError('nonnegative finite regularization required')
                def fit(indices):
                    d=design[indices].reshape((-1,len(labels)));y=target[indices].reshape(-1)
                    norms=np.linalg.norm(d,axis=0)
                    sv=np.linalg.svd(d/np.maximum(norms,1.e-100),compute_uv=False)
                    if len(sv)<len(labels) or sv[-1]<sv[0]*1.e-10:
                        raise ValueError('unidentified observed Fourier response')
                    if ridge:
                        penalty=np.eye(len(labels))*np.sqrt(ridge);penalty[0,0]=0.
                        d=np.vstack((d,penalty));y=np.r_[y,np.zeros(len(labels))]
                    return fit_architect_linear_surface(
                        ArchitectLinearFitProblem(labels,d,y,constraints=constraints)).coefficients
                try:
                    coefficient=fit(np.arange(n));losses=[];fold_coefficients=[]
                    for j in range(1,n):
                        fold=fit(np.delete(np.arange(n),j));error=design[j]@fold-target[j]
                        losses.append(float(np.mean(error**2)));fold_coefficients.append(fold.tolist())
                except ValueError:
                    continue
                record=dict(axes=tuple(tuple(a) for a in axes),pair=pair,
                    regularization=float(ridge),parameter_count=len(labels),
                    cv_mse=float(np.mean(losses)),
                    cv_se=float(np.std(losses,ddof=1)/np.sqrt(len(losses))))
                candidates.append(record);solutions.append((record,coefficient,fold_coefficients))
    if not solutions:raise ValueError('no candidate is identified in every training fold')
    best=min(candidates,key=lambda r:r['cv_mse'])
    threshold=best['cv_mse']+best['cv_se']+(64*np.finfo(float).eps*np.max(np.abs(target)))**2
    chosen,coefficient,folds=min((s for s in solutions if s[0]['cv_mse']<=threshold),
        key=lambda s:(s[0]['parameter_count'],s[0]['cv_mse']))
    return dict(selected=chosen,coefficients_hartree=coefficient.tolist(),
        reference_phases_radian=origin.tolist(),energy_zero_hartree=float(zero),
        fold_coefficients_hartree=folds,candidates=candidates,
        policy='Reference E/G fixed; complete asymmetric pair blocks; grouped scan-geometry CV; smallest support within one standard error; no control data')
