"""Versioned acquisition/fit owner for chemically reduced internal ZAFF fields."""
import hashlib
import json
from pathlib import Path
import numpy as np
from matrix_zaff.incremental import InternalCoordinate
from matrix_zaff.reduced_internal import (reduced_internal_catalog,
    plan_reduced_acquisition,fit_reduced_internal)

PROTOCOL_ID='zaff-reduced-internal-pdvci.v1'


def _potential_coefficient_inventory(axes, words, fixed=()):
    """Count retained physical coefficients independently of CI products."""
    from collections import Counter
    fixed=set(fixed)
    counts=Counter((sum(axes[i].orders[k] for i,k in word),len(word))
                   for word in words if word not in fixed)
    return dict(coefficients=sum(counts.values()),
        by_degree_and_support={f'degree_{degree}_distinct_{support}':count
            for (degree,support),count in sorted(counts.items())},
        fixed_coefficients=len(fixed),product_count_used_for_field_selection=False)


def run_reduced_internal_protocol(request):
    """Plan a finite field before acquisition, or fit saved energies/gradients.

    No electronic backend is launched here. Final spectra additionally require
    independently qualified kinetic, property and contraction controls.
    """
    payload=json.loads(Path(request).read_text()) if isinstance(request,(str,Path)) else dict(request)
    if payload.get('schema')!='matrix.architect.reduced_internal_request.v1':
        raise ValueError('Versioned reduced internal request required')
    axes=tuple(InternalCoordinate(**{**c,'interval':tuple(c['interval']),
        'switch':tuple(c['switch']) if c.get('switch') else None}) for c in payload['coordinates'])
    catalog=reduced_internal_catalog(axes,payload['primitive_kinds'],payload['primitive_atoms'],
        near_pairs=payload.get('near_pairs'),permutation_generators=payload.get('permutation_generators',()),
        coupling_level=payload.get('coupling_level','selected_anharmonic'))
    plan=plan_reduced_acquisition(catalog,payload['steps'],maximum_points=payload['maximum_points'])
    baseline_catalog=reduced_internal_catalog(axes,payload['primitive_kinds'],payload['primitive_atoms'],
        near_pairs=payload.get('near_pairs'),permutation_generators=payload.get('permutation_generators',()),
        coupling_level='harmonic')
    baseline_plan=plan_reduced_acquisition(baseline_catalog,payload['steps'],maximum_points=payload['maximum_points'])
    serial_plan={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in plan.items()}
    raw=json.dumps(serial_plan,sort_keys=True,separators=(',',':')).encode()
    result=dict(schema='matrix.architect.reduced_internal_result.v1',protocol_id=PROTOCOL_ID,
        status='planned',plan=serial_plan,plan_sha256=hashlib.sha256(raw).hexdigest(),
        chemical_support=dict(near_pairs=catalog.near_pairs,geminal_triples=catalog.geminal_triples),
        diagonal_stretch_treatment='one-dimensional VPT2; no variational promotion',
        coupling_level=catalog.coupling_level,
        potential_coefficient_inventory=_potential_coefficient_inventory(axes,catalog.equivalence_keys),
        required_kinetic_policy='same complete acquired geometric kinetic representation at both potential-coupling levels; no chemical potential filter',
        required_comparisons=['Cartesian harmonic','curvilinear harmonically coupled anharmonic oscillators','GVPT2','selected PDVCI refinement'],
        harmonic_anharmonic_baseline=dict(required=True,
            plan={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in baseline_plan.items()},
            coordinates='local stretches and LAM; normal complement; all curvilinear',
            potential_quadratic_couplings=True,kinetic_quadratic_couplings=True,
            fitted_or_solved=False),
        kinetic_and_property_qualification_required=True)
    if 'observations' in payload:
        obs=payload['observations']
        if obs.get('plan_sha256')!=result['plan_sha256']:
            raise ValueError('Observations must match the frozen acquisition plan')
        model,fit=fit_reduced_internal(catalog,plan,obs['energies'],obs['gradients'],
            energy_reference=payload['energy_reference'],source_sha256=payload['source_sha256'],
            diagonal_extensions=payload.get('diagonal_extensions',()))
        controls=payload.get('controls',())
        if not controls:
            raise ValueError('Independent held-out energy/gradient controls required')
        error=[];grad=[]
        for control in controls:
            point=np.asarray(control['point'],float)
            if np.min(np.max(abs(plan['points']-point),axis=1))<1e-12:
                raise ValueError('A fit point cannot validate its own fit')
            error.append(model.energy(point)-control['energy'])
            grad.extend(model.gradient(point)-np.asarray(control['gradient']))
        limits=payload['validation_tolerances']
        if max(abs(np.array(error)))>limits['energy'] or max(abs(np.array(grad)))>limits['gradient']:
            raise ValueError('Reduced field fails independent interpolation controls')
        result.update(status='field-qualified',potential=model.to_dict(),fit=fit,
            validation=dict(points=len(controls),maximum_energy_error=max(abs(np.array(error))),
                maximum_gradient_error=max(abs(np.array(grad)))))
    if payload.get('output_path'):
        path=Path(payload['output_path']);path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temporary.replace(path)
    return result


def run_essential_gradient_protocol(request):
    """Plan/fit an essential E/G increment while freezing the existing field.

    Uses the same ZAFF rank planner, Hermite fit and incremental field owner.
    It never launches electronic jobs or constructs a complete force field.
    """
    from matrix_zaff.reduced_internal import ReducedInternalCatalog
    payload=json.loads(Path(request).read_text())if isinstance(request,(str,Path))else dict(request)
    if payload.get('schema')!='matrix.architect.essential_gradient_request.v1':raise ValueError('Versioned essential-gradient request required')
    if payload.get('coordinate_frame')!='curvilinear':raise ValueError('The qualified curvilinear coordinate frame is required')
    if payload.get('displaced_hessians',0) or payload.get('full_force_field_constructed',False):raise ValueError('Essential acquisition uses energies/gradients only')
    if type(payload['maximum_selected_products'])is not int or payload['maximum_selected_products']<2:raise ValueError('A positive target-search resource budget is required')
    for key in ('source_X_sha256','harmonic_reference_sha256'):
        h=payload.get(key,'')
        if len(h)!=64 or any(c not in '0123456789abcdef'for c in h):raise ValueError('Content-identified fixed reference required')
    axes=tuple(InternalCoordinate(**{**c,'interval':tuple(c['interval'])})for c in payload['coordinates'])
    ref=np.array([c.reference for c in axes]);parity=payload.get('reflection_parities')
    if parity is not None and (len(parity)!=len(axes)or any(p not in(-1,1)for p in parity)):raise ValueError('Physical reflection parities must match the coordinates')
    for q in [*payload.get('candidate_points',()),*payload.get('mandatory_points',())]:
        active=np.flatnonzero(abs(np.asarray(q)-ref)>1e-12)
        if len(active)>3:raise ValueError('Essential probes change at most three coordinates')
        if len(active)==3 and not payload.get('inversion_pairs',False)and (parity is None or np.prod(np.array(parity)[active])!=-1):
            raise ValueError('Three-coordinate probes require forbidden cubic parity or complete inversion pairs')
    words=tuple(tuple(tuple(map(int,p))for p in word)for word in payload['coefficient_words'])
    fixed={tuple(tuple(map(int,p))for p in r['word']):float(r['coefficient'])for r in payload['fixed_coefficients']}
    pairs=tuple(tuple(p)for p in payload['near_pairs']);triples=tuple(tuple(t)for t in payload['geminal_triples'])
    for word in words:
        support=tuple(i for i,k in word);degree=sum(k+1 for i,k in word)
        if word in fixed:continue
        if not(len(word)==2 and support in pairs and degree in(3,4)or len(word)==3 and support in triples and degree==3):
            raise ValueError('Only declared neighboring pair and geminal cubic increments are permitted')
    if any(w not in fixed for w in words if len(w)==1 or sum(k+1 for i,k in w)==2):raise ValueError('All diagonal/quadratic coefficients remain fixed')
    catalog=ReducedInternalCatalog(axes,words,(tuple(range(len(axes))),),words,pairs,triples)
    def mask(points):
        rows=np.zeros((len(points),len(axes)+1),bool);ref=np.array([c.reference for c in axes])
        for n,q in enumerate(points):
            active=set(np.flatnonzero(abs(q-ref)>1e-12));rows[n,0]=True
            for k in range(len(axes)):
                support=tuple(sorted(active|{k}));rows[n,k+1]=(k in active or len(active)==1 and support in pairs or len(active)==2 and support in triples)
        return rows
    plan=plan_reduced_acquisition(catalog,payload['steps'],maximum_points=payload['maximum_new_logical_points'],
        frozen_terms=fixed,existing_points=payload['existing_points'],mandatory_points=payload['mandatory_points'],
        candidate_points=payload.get('candidate_points',()),observation_mask=mask,
        inversion_pairs=payload.get('inversion_pairs',False))
    serial={k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in plan.items()}
    digest=hashlib.sha256(json.dumps(serial,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result=dict(schema='matrix.architect.essential_gradient_result.v1',protocol_id='zaff-essential-eg-pdvci.v1',
        status='planned',plan=serial,plan_sha256=digest,source_X_sha256=payload['source_X_sha256'],
        source_X_rebuilt=False,external_state_sums=0,diagonal_stretch_treatment='one-dimensional VPT2; no variational diagonal promotion',
        displaced_hessians=0,full_force_field_constructed=False,maximum_selected_products=payload['maximum_selected_products'],
        resource_budget_is_convergence_criterion=False)
    result['potential_coefficient_inventory']=_potential_coefficient_inventory(axes,words,fixed)
    result['required_kinetic_policy']='same complete acquired geometric kinetic representation at both potential-coupling levels; no chemical potential filter'
    result['coupling_comparison']='fixed diagonals and all quadratic potential couplings, with and without the selected mixed anharmonic potential coefficients'
    if 'observations'in payload:
        obs=payload['observations']
        if obs['plan_sha256']!=digest:raise ValueError('Observations differ from the frozen acquisition plan')
        model,audit=fit_reduced_internal(catalog,plan,obs['energies'],obs['gradients'],energy_reference=payload['energy_reference'],
            source_sha256=payload['source_sha256'],fixed_coefficients=fixed,incremental_mixed=True)
        controls=payload.get('independent_controls',())
        if not controls:raise ValueError('Independent energy/gradient controls are required')
        errors=[]
        for c in controls:
            q=np.array(c['point']);use=mask([q])[0,1:]
            if np.min(np.max(abs(plan['points']-q),axis=1))<1e-12:raise ValueError('Validation points must be excluded from fitting')
            errors.append((abs(model.energy(q)-c['energy']),float(np.max(abs((model.gradient(q)-c['gradient'])[use]*plan['steps'][use]),initial=0))))
        limits=payload['validation_tolerances']
        if max(x[0]for x in errors)>limits['energy']or max(x[1]for x in errors)>limits['scaled_gradient']:raise ValueError('The acquired essential field fails its frozen controls')
        result.update(status='field-qualified',potential=model.to_dict(),fit=audit,
            validation=dict(maximum_energy_error=max(x[0]for x in errors),maximum_scaled_gradient_error=max(x[1]for x in errors)))
    return result


def build_local_normal_reference(force_constants, g_matrix, primitive_rows,
                                 definition, *, explicit_local_indices=None, atom_symbols=None, atom_permutations=(), masses_amu=None):
    """Version-2 chemical partition, using the existing mixed GF owner."""
    from matrix_gf.mixed_reference import build_chemical_mixed_gf_reference
    combinations=None
    if atom_symbols is not None:
        from matrix_gf.mixed_reference import equivalent_non_xh_stretch_reference
        combinations=equivalent_non_xh_stretch_reference(definition,primitive_rows,atom_symbols,
            atom_permutations=atom_permutations,masses_amu=masses_amu)
        primitive_rows=combinations['rows']
    reference, selection = build_chemical_mixed_gf_reference(
        force_constants, g_matrix, primitive_rows, definition,
        explicit_local_indices=explicit_local_indices)
    selection['protocol_id'] = 'zaff-local-normal-pdvci.v2' if combinations is None else 'zaff-local-normal-pdvci.v3-equivalent-non-XH'
    if combinations is not None:
        selection['equivalent_non_xh_groups']=combinations['equivalent_non_xh_groups']
        selection['xh_stretches_unchanged']=True
    return reference, selection


def shared_gradient_starting_field(points, gradients, *, reference_gradient,
                                  displacement_to_mixed=None, include_axial_quartics=False):
    """Acquire native F2/F3ijj before rotation using the existing FD owner.

    `points` are displacements in the acquisition coordinates. Gradients must
    already be covectors in those coordinates at their own geometries. Only
    axial rows enter this acquisition; off-axis observations are independent
    controls. Every generated mixed-basis cubic is retained on transport.
    """
    from itertools import permutations
    from .acquisition import _finite_difference_derivative_weights
    q=np.asarray(points,float);g=np.asarray(gradients,float)
    force=np.asarray(reference_gradient,float)
    if q.ndim!=2 or g.shape!=q.shape or force.shape!=(q.shape[1],) or not all(np.isfinite(a).all() for a in (q,g,force)):
        raise ValueError('Finite compatible native displacements and gradients required')
    n=q.shape[1];f2=np.zeros((n,n));f3=np.zeros((n,n,n));f4=np.zeros((n,)*4);rows=[];controls=[]
    for j in range(n):
        mask=np.max(abs(np.delete(q,j,axis=1)),axis=1)<1e-11 if n>1 else np.ones(len(q),bool)
        ids=np.flatnonzero(mask & (abs(q[:,j])>1e-12))
        x=np.r_[0.,q[ids,j]];values=np.vstack((force,g[ids]))
        if len(x)<3 or min(x)>=0 or max(x)<=0:
            raise ValueError(f'A two-sided native gradient stencil is missing for coordinate {j}')
        if include_axial_quartics and len(x)<4:raise ValueError('Four distinct axial gradients are required for third gradient derivatives')
        weights=_finite_difference_derivative_weights(x,maximum_derivative=3 if include_axial_quartics else 2)
        f2[:,j]=weights[1]@values;cubic=weights[2]@values
        for i in range(n):
            for p in set(permutations((i,j,j))):f3[p]=cubic[i]
        if include_axial_quartics:
            quartic=weights[3]@values
            for i in range(n):
                for p in set(permutations((i,j,j,j))):f4[p]=quartic[i]
        rows.append(ids.tolist())
        short=np.argsort(abs(x))[:3]
        if len(x)>3:
            low=_finite_difference_derivative_weights(x[short],maximum_derivative=2)
            controls.append(dict(axis=j,quadratic_max_difference=float(max(abs(low[1]@values[short]-f2[:,j]))),
                                 cubic_max_difference=float(max(abs(low[2]@values[short]-cubic)))))
    asym=float(np.max(abs(f2-f2.T)));f2=(f2+f2.T)/2
    m=np.eye(n) if displacement_to_mixed is None else np.asarray(displacement_to_mixed,float)
    if m.shape!=(n,n) or not np.isfinite(m).all() or np.linalg.matrix_rank(m)!=n:
        raise ValueError('A nonsingular fixed displacement transformation is required')
    transformed=np.einsum('ijk,ia,jb,kc->abc',f3,m,m,m,optimize=True)
    answer=dict(f2_native=f2,f3_native=f3,f2_mixed=m.T@f2@m,f3_mixed=transformed,
                force_mixed=force@m,stencil_rows=rows,step_controls=controls,
                quadratic_antisymmetry_before_average=asym,
                native_cubic_coefficients=n*n,all_generated_mixed_terms_retained=True,
                coordinate_frame='native internal before complementary normal rotation')
    if include_axial_quartics:
        answer.update(f4_native_axial=f4,f4_mixed_axial=np.einsum('ijkl,ia,jb,kc,ld->abcd',f4,m,m,m,m,optimize=True),
                      native_quartic_coefficients=n*n,quartic_scope='diagonal and three-plus-one only; two-plus-two requires mixed probes')
    return answer


def preserve_declared_local_acquisition_axes(native_displacement, local_displacements,
                                            local_columns, *, protected_rows=None):
    """Keep the declared DVR paths fixed before any force-field truncation.

    This direction transport does not redetermine LAMs from a new force field.
    Callers supply the same immutable local directions used by their diagonal
    profiles and DVR operator archives.
    """
    basis=np.asarray(native_displacement,float).copy();local=np.asarray(local_displacements,float)
    columns=tuple(map(int,local_columns));n=len(basis)
    if basis.shape!=(n,n)or local.shape!=(n,len(columns))or len(set(columns))!=len(columns)or any(i<0 or i>=n for i in columns):
        raise ValueError('Compatible declared local directions and distinct acquisition columns required')
    if not np.isfinite(basis).all()or not np.isfinite(local).all():raise ValueError('Finite acquisition directions required')
    if protected_rows is not None and np.max(abs(np.asarray(protected_rows)@local),initial=0)>1e-10:
        raise ValueError('Declared LAM paths change a protected primitive stretching coordinate')
    basis[:,columns]=local
    if np.linalg.matrix_rank(basis)!=n:raise ValueError('Preserving the declared local directions loses acquisition rank')
    return basis


def fit_periodic_transverse_gradients(angles, gradients, *, reference_gradient,
        reference_first, reference_second, validation_mask, fourier_degree=5,
        maximum_gradient_error=2.):
    """Fit sampled transverse forces with the existing anchored periodic owner.

    Each column is a transverse derivative of one common potential. Its
    value and first two angular derivatives at the reference are fixed by
    the shared field. Validation observations never enter the fit.
    No electronic evaluations or synthetic Hessians are introduced.
    """
    from matrix_dvr.anchored_periodic_eg import fit_anchored_periodic_eg
    q=np.asarray(angles,float);g=np.asarray(gradients,float)
    zero=np.asarray(reference_gradient,float);first=np.asarray(reference_first,float)
    second=np.asarray(reference_second,float);held=np.asarray(validation_mask,bool)
    if (q.ndim!=1 or g.ndim!=2 or len(g)!=len(q) or held.shape!=q.shape
            or not held.any() or held.all() or zero.shape!=(g.shape[1],)
            or first.shape!=zero.shape or second.shape!=zero.shape
            or not np.isfinite(maximum_gradient_error) or maximum_gradient_error<=0):
        raise ValueError('Matching periodic force samples, reference derivatives and independent controls required')
    models=[];audits=[]
    for i in range(g.shape[1]):
        model,audit=fit_anchored_periodic_eg(q[~held],g[~held,i],None,
            reference_energy_cm=zero[i],reference_torque_cm=first[i],
            reference_curvature_cm=second[i],fourier_degree=fourier_degree)
        error=float(np.max(abs(model.evaluate(q[held])-g[held,i])))
        if max(error,audit['energy_training_max_error_cm'])>maximum_gradient_error:
            raise ValueError(f'Periodic transverse gradient {i} fails its independent interpolation gate')
        models.append(model);audits.append(dict(coordinate=i,
            maximum_validation_gradient_error=error,
            maximum_training_gradient_error=audit['energy_training_max_error_cm'],
            reference_twojet_preserved=True,fit=audit))
    return tuple(models),tuple(audits)
