"""Batch promotion for a fixed algebraic reference, without reference roots.

Selection uses both algebraic grades of the wave operator and the residual
H1+H2. Only the supplied first grade enters the external H1-H1 dressing;
polynomial degree does not replace explicit grades. No full-VCI eigenvectors
are inspected.
"""
import numpy as np


def rank_promotions(reference, selected, vectors, energies, domain, count, *, block_columns=None,
                    property_weight=0.,moment_absolute_floor=1e-4,moment_relative_floor=.02,
                    target_moments=None,projection_cache=None,property_components=None,property_transitions=None,
                    family_score_threshold=None,family_reference=None,
                    variational_criterion='amplitude',external_scores=None,
                    vcd_weight=0.,vcd_components=None,
                    vcd_absolute_floor=1e-6,vcd_relative_floor=.02,vcd_transitions=None):
    property_catalog=getattr(reference,'bare_properties',{})
    if not np.isfinite(property_weight) or property_weight<0:
        raise ValueError('property_weight must be finite and nonnegative')
    if (not np.isfinite(moment_absolute_floor) or not np.isfinite(moment_relative_floor)
            or moment_absolute_floor<=0 or moment_relative_floor<0):
        raise ValueError('positive absolute and nonnegative relative moment floors are required')
    if variational_criterion not in ('amplitude','two_level'):
        raise ValueError('variational criterion must be amplitude or two_level')
    if not np.isfinite(vcd_weight) or vcd_weight<0:
        raise ValueError('vcd_weight must be finite and nonnegative')
    if (not np.isfinite(vcd_absolute_floor) or vcd_absolute_floor<=0
            or not np.isfinite(vcd_relative_floor) or vcd_relative_floor<0):
        raise ValueError('positive absolute and nonnegative relative VCD floors required')
    if vcd_weight:
        if vcd_components is None or len(vcd_components)!=2:
            raise ValueError('VCD selection requires electric and magnetic component names')
        electric_names,magnetic_names=map(tuple,vcd_components)
        if any(len(names)!=3 for names in (electric_names,magnetic_names)):
            raise ValueError('VCD selection requires three electric and three magnetic components')
        if any(name not in property_catalog for name in electric_names+magnetic_names):
            raise ValueError('VCD component absent from reference properties')
    property_names=tuple(property_catalog) if property_components is None else tuple(property_components)
    if any(name not in property_catalog for name in property_names):
        raise ValueError('property selection component absent from reference')
    selected=tuple(selected);chosen=set(selected)
    candidates=tuple(sorted(set(domain)-chosen))
    screening={}
    if family_score_threshold is not None and vcd_weight:
        # The existing family bound controls separate moments, not their
        # signed bilinear. Retain all candidates until that bound is supplied.
        screening['family_screening_bypassed_for_vcd']=True
    elif family_score_threshold is not None and candidates:
        # Existing family bounds omit induced retained-polyad couplings.
        # Do not discard candidates until that residual has its own bound.
        screening['family_screening_bypassed_for_retained_residual']=True
    count=min(int(count),len(candidates))
    if count<1:return (),dict(promoted=0,**screening)
    if block_columns is None:
        # Keep each rectangular workspace bounded while allowing the existing
        # native column workers to run; 256-column blocks always serialized
        # that kernel, whose parallel branch requires more than 256 columns.
        block_columns=max(256,min(len(selected),(64*1024**2)//max(16,16*len(candidates))))
    if isinstance(block_columns,bool)or not isinstance(block_columns,(int,np.integer))or block_columns<1:
        raise ValueError('block_columns must be a positive integer or None')
    row_index=None
    def project(poly,cols):
        nonlocal row_index
        if projection_cache is not None:return projection_cache.project(poly,candidates,cols)
        if hasattr(poly,'rectangular_matrix'):return poly.rectangular_matrix(candidates,cols)
        from .boson_native import rectangular_normal_matrix,prepare_normal_rows
        if row_index is None:row_index=prepare_normal_rows(candidates,poly.nmodes)
        value=rectangular_normal_matrix(poly,candidates,cols,row_index=row_index)
        if value is not None:return value
        from scipy import sparse
        lookup={state:i for i,state in enumerate(candidates)};rr=[];cc=[];vv=[]
        for j,state in enumerate(cols):
            for target,amplitude in poly.connected_column(state).items():
                if target in lookup:rr.append(lookup[target]);cc.append(j);vv.append(amplitude)
        return sparse.csr_matrix((vv,(rr,cc)),shape=(len(candidates),len(cols)))
    shape=(len(candidates),vectors.shape[1])
    requested_pairs=(tuple((i,j)for i in range(shape[1])for j in range(i+1,shape[1])) if property_transitions is None else tuple(property_transitions))
    if any(len(pair)!=2 or not all(isinstance(k,(int,np.integer)) and not isinstance(k,(bool,np.bool_)) for k in pair) or not 0<=pair[0]<pair[1]<shape[1] for pair in requested_pairs):
        raise ValueError('Property transitions require valid upward root-index pairs')
    first=np.zeros(shape,complex);second=np.zeros(shape,complex);residual=np.zeros(shape,complex)
    retained_residual=np.zeros(shape,complex)
    for start in range(0,len(selected),block_columns):
        sl=slice(start,min(start+block_columns,len(selected)))
        cols=selected[sl];v=vectors[sl]
        first+=project(reference.generator_first,cols)@v
        second+=project(reference.generator_second,cols)@v
        residual+=(project(reference.bare.first,cols)+project(reference.bare.second,cols))@v
        retained_residual+=(project(reference.transformed.first,cols)+project(reference.transformed.second,cols))@v
    diagonal=reference.energy_values(candidates).copy()
    occupations=np.asarray(candidates,dtype=int)
    mixed=hasattr(reference.bare.first,'sam_modes')
    sam_occupations=occupations[:,1:] if mixed else occupations
    for poly in (reference.bare.first,reference.bare.second):
        if hasattr(poly,'diagonal_values'):
            diagonal+=poly.diagonal_values(candidates).real
            continue
        for (alpha,beta),coefficient in poly.coefficients.items():
            if alpha!=beta:continue
            value=(np.asarray(coefficient)[occupations[:,0],occupations[:,0]].copy()
                   if mixed else np.full(len(candidates),complex(coefficient)))
            for axis,power in enumerate(alpha):
                for k in range(power):value*=sam_occupations[:,axis]-k
            diagonal+=value.real
    gap=abs(diagonal[:,None]-np.asarray(energies)[None,:])
    residual_amplitude=abs(residual)/np.maximum(gap,1.)
    first_score=np.max(abs(first),axis=1)
    second_score=np.max(abs(second),axis=1)
    algebraic_score=np.maximum(first_score,second_score)
    variational_score=np.max(residual_amplitude,axis=1)
    if variational_criterion=='two_level':
        coupling=abs(residual)
        radius=np.hypot(gap,2*coupling)
        denominator=np.sqrt(.5*radius*(radius+gap))
        mixing=np.divide(coupling,denominator,out=np.zeros_like(coupling),where=denominator>0)
        variational_score=np.max(mixing,axis=1)
    # Include couplings induced in the SAVED normal form: their bare matrix
    # element can vanish while their resonant second-order contact is finite.
    retained_amplitude=abs(retained_residual)/np.maximum(gap,1.)
    if variational_criterion=='two_level':
        coupling=abs(retained_residual);radius=np.hypot(gap,2*coupling)
        denominator=np.sqrt(.5*radius*(radius+gap))
        retained_amplitude=np.divide(coupling,denominator,out=np.zeros_like(coupling),where=denominator>0)
    retained_score=np.max(retained_amplitude,axis=1)
    score=np.maximum(np.maximum(algebraic_score,variational_score),retained_score)
    property_score=np.zeros(len(candidates))
    leading_cache={};moment_cache={}
    def leading_moment(name):
        if name not in leading_cache:
            grades=reference.bare_properties[name]
            leading=np.zeros(shape,complex)
            for start in range(0,len(selected),block_columns):
                sl=slice(start,min(start+block_columns,len(selected)))
                leading+=project(grades.zero,selected[sl])@vectors[sl]
            moment=(np.asarray(target_moments[name]) if target_moments is not None and name in target_moments
                    else vectors.conj().T@(grades.zero.matrix(selected)@vectors))
            if moment.shape!=(shape[1],shape[1]) or not np.all(np.isfinite(moment)):
                raise ValueError('target moments must be finite square root-space matrices')
            leading_cache[name]=leading;moment_cache[name]=moment
        return leading_cache[name],moment_cache[name]
    if property_weight and property_catalog:
        # Rank only: each candidate's two-endpoint amplitude estimate is
        # normalized against the current target moment. The actual energy
        # and property dressing retains its separate perturbative grades.
        for name in property_names:
            leading,moment=leading_moment(name)
            for i,j in requested_pairs:
                floor=moment_absolute_floor+moment_relative_floor*abs(moment[i,j])
                for amplitude in (first,second):
                    delta=(amplitude[:,i].conj()*leading[:,j]
                           +leading[:,i].conj()*amplitude[:,j])
                    property_score=np.maximum(property_score,abs(delta)/floor)
        score=np.maximum(score,property_weight*property_score)
    vcd_score=np.zeros(len(candidates))
    if vcd_weight:
        from .chiroptical import vcd_sensitivity_orders,vcd_rotatory_strength
        data=[leading_moment(name) for name in electric_names+magnetic_names]
        pairs=(tuple((i,j) for i in range(shape[1]) for j in range(i+1,shape[1]))
               if vcd_transitions is None else tuple(vcd_transitions))
        if any(len(pair)!=2 or any(isinstance(k,(bool,np.bool_)) or not isinstance(k,(int,np.integer)) for k in pair)
               or not 0<=pair[0]<pair[1]<shape[1] for pair in pairs):
            raise ValueError("VCD transitions require valid upward root-index pairs")
        for i,j in pairs:
            mu=np.array([m[i,j] for _,m in data[:3]])
            mag=np.array([m[i,j] for _,m in data[3:]])
            changes=[]
            for amplitude in (first,second):
                changes.append(np.column_stack([
                    amplitude[:,i].conj()*leading[:,j]+leading[:,i].conj()*amplitude[:,j]
                    for leading,_ in data]))
            r1,r2=vcd_sensitivity_orders(mu,mag,changes[0][:,:3],changes[0][:,3:],
                                        changes[1][:,:3],changes[1][:,3:])
            floor=vcd_absolute_floor+vcd_relative_floor*abs(vcd_rotatory_strength(mu,mag))
            vcd_score=np.maximum(vcd_score,np.maximum(abs(r1),abs(r2))/floor)
        score=np.maximum(score,vcd_weight*vcd_score)
    added_score=np.zeros(len(candidates))
    if external_scores is not None:
        added_score=np.asarray([external_scores.get(state,0.) for state in candidates],float)
        if not np.all(np.isfinite(added_score)) or np.any(added_score<0):
            raise ValueError('additional ranking scores must be finite and nonnegative')
        score=np.maximum(score,added_score)
    order=np.argsort(-score,kind='stable')[:count]
    return tuple(candidates[i] for i in order),dict(
        promoted=count,candidates=len(candidates),largest_additional_score=float(np.max(added_score,initial=0.)),
        criterion=('max of first/second generator amplitudes, residual two-state mixing, and weighted property sensitivity'
                   if variational_criterion=='two_level' else
                   'max of first/second generator amplitudes, residual/gap, and weighted property sensitivity')
                  + (' with signed VCD sensitivity' if vcd_weight else ''),
        reference_eigenvectors_used=False,
        largest_score=float(score[order[0]]),smallest_promoted_score=float(score[order[-1]]),
        largest_algebraic_score=float(np.max(algebraic_score)),
        largest_algebraic_first_score=float(np.max(first_score)),
        largest_algebraic_second_score=float(np.max(second_score)),
        largest_variational_score=float(np.max(variational_score)),
        largest_retained_residual_score=float(np.max(retained_score)),
        property_transitions=tuple(requested_pairs),property_weight=float(property_weight),largest_property_score=float(np.max(property_score)),
        vcd_weight=float(vcd_weight),largest_vcd_score=float(np.max(vcd_score)),
        vcd_absolute_floor=float(vcd_absolute_floor),vcd_relative_floor=float(vcd_relative_floor),
        vcd_indicator='signed two-endpoint bilinear sensitivity through order two; ranking only; no reference roots',
        property_indicator='two-endpoint first/second generator moment sensitivity; ranking only; no full-reference data',
        moment_absolute_floor=float(moment_absolute_floor),moment_relative_floor=float(moment_relative_floor),
        selection_gap_floor_cm=1. if variational_criterion=='amplitude' else 0.,
        variational_criterion=variational_criterion,**screening)
