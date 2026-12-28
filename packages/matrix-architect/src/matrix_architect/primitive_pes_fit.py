"""Joint E/G/H PES fits classified by distinct native primitive support.

ZAFF3 and ZAFF4 use the same physical response functions. The level counts
primitive identifiers, never atoms, normal modes, or total Taylor degree.
"""
from dataclasses import dataclass
import numpy as np
from matrix_qm.surface_fit import ArchitectLinearFitProblem, ArchitectLinearConstraint, fit_architect_linear_surface


@dataclass(frozen=True)
class PrimitivePESFit:
    level: str
    coefficients: np.ndarray
    report: dict


def fit_primitive_pes_hierarchy(energy_design, gradient_design, hessian_design,
        residual_energy, residual_gradient, residual_hessian, term_supports, *,
        training_indices, validation_indices, energy_scale=1e-5,
        gradient_scale=1e-4, hessian_scale=1e-3, rcond=1e-10, reference_design=None, column_floor_relative=1e-12, coefficient_prior_scale=None, reference_preservation="constraints",
        maximum_reference_jet_change=1e-10):
    """Fit ZAFF3, freeze it, and fit only four-primitive residuals for ZAFF4.

    Designs are analytic responses in common units: E, Cartesian G, and H.
    NaN targets denote unavailable observations. Symmetric H contributes its
    upper triangle once. Each observation type is balanced by its number of
    available components per geometry. The caller supplies columns whose
    reference E/G/H vanish; switches and reference constraints belong to the
    existing physical response owner. Validation is opened only after fitting.
    Independent validation must not share symmetry orbits with training.
    For analytically compensated columns select analytic_compensation: their
    floating-point reference remnants are checked after fitting, never turned
    into extra exact constraints. Other models may request real constraints.
    """
    if reference_preservation not in {'constraints','analytic_compensation'}:
        raise ValueError('Unknown reference preservation policy')
    if reference_preservation=='analytic_compensation' and reference_design is None:
        raise ValueError('Analytically compensated reference columns required for the physical post-fit check')
    if not np.isfinite(maximum_reference_jet_change) or maximum_reference_jet_change<=0:
        raise ValueError('Positive finite reference tolerance required')
    e,g,h=[np.asarray(a,float) for a in (energy_design,gradient_design,hessian_design)]
    y,dy,ddy=[np.asarray(a,float) for a in (residual_energy,residual_gradient,residual_hessian)]
    if e.ndim!=2 or not all(e.shape):raise ValueError('Nonempty point/term design required')
    n,c=e.shape
    if g.ndim!=3 or g.shape[0]!=n or g.shape[2]!=c or h.shape!=(n,g.shape[1],g.shape[1],c):raise ValueError('Aligned analytic E/G/H designs required')
    if y.shape!=(n,) or dy.shape!=g.shape[:2] or ddy.shape!=h.shape[:3]:raise ValueError('Aligned available E/G/H targets required')
    if not all(np.isfinite(a).all() for a in ((e,g,h) if np.isfinite(ddy).any() else (e,g))) or any(np.isinf(a).any() for a in (y,dy,ddy)):raise ValueError('Finite designs; NaN only for missing targets')
    if not all(np.isfinite(s) and s>0 for s in (energy_scale,gradient_scale,hessian_scale)):raise ValueError('Positive finite physical scales required')
    support=[frozenset(s) for s in term_supports]
    if len(support)!=c or any(not s or len(s)>4 for s in support):raise ValueError('One nonempty support of at most four primitive IDs per column required')
    train,valid=[np.asarray(a) for a in (training_indices,validation_indices)]
    for part in (train,valid):
        if part.ndim!=1 or not len(part) or part.dtype.kind not in 'iu' or np.any(part<0) or np.any(part>=n) or len(set(part))!=len(part):raise ValueError('Unique nonempty point partitions required')
    if set(train)&set(valid):raise ValueError('Training and validation overlap')
    tri=np.triu_indices(g.shape[1]);design=[];target=[];point_rows=[];kinds=[]
    for i in range(n):
        start=len(target)
        for kind,a,b,scale in [('E',e[i][None,:],y[i:i+1],energy_scale),('G',g[i],dy[i],gradient_scale),('H',h[i][tri],ddy[i][tri],hessian_scale)]:
            mask=np.isfinite(b)
            if not mask.any():continue
            if kind=='H' and not np.allclose(h[i],h[i].swapaxes(0,1),atol=1e-10,rtol=1e-10):raise ValueError('Hessian response must be symmetric')
            weight=scale*np.sqrt(mask.sum())
            design.extend(a[mask]/weight);target.extend(b[mask]/weight);kinds.extend([kind]*mask.sum())
        point_rows.append(np.arange(start,len(target)))
    a=np.asarray(design);b=np.asarray(target)
    rows=np.concatenate([point_rows[i] for i in train])
    if not len(rows):raise ValueError('No training observations')
    reference=np.zeros((0,c)) if reference_design is None else np.asarray(reference_design,float)
    if reference.ndim!=2 or reference.shape[1]!=c or not np.isfinite(reference).all():raise ValueError("Aligned reference jet columns required")
    if not np.isfinite(column_floor_relative) or not 0<=column_floor_relative<1:raise ValueError('Invalid physical response floor')
    column_norm=np.linalg.norm(a[rows],axis=0)
    observable=column_norm>float(np.max(column_norm))*column_floor_relative
    coefficients=np.zeros(c);results=[]
    for maximum in (3,4):
        eligible=np.array([j for j,s in enumerate(support) if observable[j] and (len(s)<=3 if maximum==3 else len(s)==4)],int)
        # Native redundant/symmetry gauges are handled by the resident scaled
        # constrained solver; no new coordinate reduction is introduced here.
        if coefficient_prior_scale is not None and (not np.isfinite(coefficient_prior_scale) or coefficient_prior_scale<=0):raise ValueError('Positive physical coefficient prior required')
        if len(eligible):
            constraints=[]
            constraint_rows=reference[:,eligible] if reference_preservation=="constraints" else np.zeros((0,len(eligible)))
            for i,row in enumerate(constraint_rows):
                norm=np.linalg.norm(row)
                if norm>1e-9:
                    constraints.append(ArchitectLinearConstraint('reference_'+str(i),
                        {str(j):float(v/norm) for j,v in zip(eligible,row) if v!=0.},0.))
            fit_a=a[rows][:,eligible];fit_b=(b-a@coefficients)[rows]
            if coefficient_prior_scale is not None:
                fit_a=np.vstack((fit_a,np.eye(len(eligible))/coefficient_prior_scale))
                fit_b=np.r_[fit_b,np.zeros(len(eligible))]
            fitted=fit_architect_linear_surface(ArchitectLinearFitProblem(
                tuple(str(j) for j in eligible),fit_a,fit_b,
                constraints=tuple(constraints),rcond=rcond))
            coefficients[eligible]+=fitted.coefficients
            diagnostics=fitted.diagnostics.to_dict()
        else:diagnostics={'numerical_rank':0,'coefficient_count':0}
        errors={}
        for name,part in [('training',train),('validation',valid)]:
            entry={}
            for kind,design,target in [('energy',e,y),('gradient',g,dy),('hessian',h,ddy)]:
                if not np.isfinite(target[part]).any():continue
                delta=np.einsum('...k,k->...',design[part],coefficients)-target[part]
                if kind=='hessian':delta=delta[:,tri[0],tri[1]]
                delta=delta[np.isfinite(delta)]
                if len(delta):entry[kind]={'rms':float(np.sqrt(np.mean(delta**2))),'maximum':float(np.max(abs(delta))),'components':len(delta)}
            errors[name]=entry
        reference_change=float(np.max(abs(reference@coefficients))) if len(reference) else 0.
        if reference_preservation=='analytic_compensation':
            check_primitive_reference_response(reference,coefficients,maximum_change=maximum_reference_jet_change)
        report=dict(schema='matrix.architect.primitive_pes_fit.v1',level=f'ZAFF{maximum}',maximum_distinct_primitives=maximum,
            order_counts={str(k):sum(len(s)==k for s in support) for k in range(1,5)},
            stage_candidate_terms=len(eligible),active_terms=int(np.count_nonzero(coefficients)),solver=diagnostics,
            errors=errors,training_points=len(train),validation_points=len(valid),
            frozen_previous_level=maximum==4,observables='direct available E/G/H; no finite-difference targets',
            coefficient_prior_scale=coefficient_prior_scale,prior_rows=(len(eligible) if coefficient_prior_scale is not None else 0),
            unobservable_columns=int(np.count_nonzero(~observable)),column_floor_relative=column_floor_relative,
            polynomial_degree_is_not_level=True,reference_jet_change=reference_change,reference_preservation=reference_preservation)
        results.append(PrimitivePESFit(f'ZAFF{maximum}',coefficients.copy(),report))
    return tuple(results)


def check_primitive_reference_response(reference_design, coefficients, *, maximum_change=1e-10):
    """Check the actual compensated field without amplifying numerical zeros.

    Analytically null columns may retain floating-point remnants. Their rows
    must not be normalized into independent exact physical constraints.
    Nonzero physical reference constraints still belong in the fit problem.
    """
    a=np.asarray(reference_design,float);c=np.asarray(coefficients,float)
    if (a.ndim!=2 or c.shape!=(a.shape[1],) or not np.isfinite(a).all()
            or not np.isfinite(c).all() or not np.isfinite(maximum_change) or maximum_change<=0):
        raise ValueError('Finite aligned reference columns, coefficients and positive tolerance required')
    defect=float(np.max(abs(a@c))) if len(a) else 0.
    if defect>maximum_change:raise ValueError(f'Fitted correction changes reference jet: {defect}')
    return defect
