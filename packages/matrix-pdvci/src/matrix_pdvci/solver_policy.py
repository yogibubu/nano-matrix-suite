"""Conservative representation choice from requested roots and connectivity."""
from dataclasses import dataclass,asdict
import numpy as np
from time import perf_counter


@dataclass(frozen=True)
class SolverChoice:
    representation: str
    reason: str
    selected_dimension: int
    roots: int
    sampled_columns: int = 0
    estimated_stored_operator_bytes: int = 0
    operator_budget_bytes: int = 0
    estimated_action_seconds: float = 0.
    estimated_stored_seconds: float = 0.
    cost_probe: dict | None = None
    measured_feedback: dict | None = None

    def diagnostics(self):return asdict(self)


def choose_representation(solver,roots,*,evaluation,targeted,maximum_subspace,maximum_operator_bytes):
    n=len(solver.states)
    def choice(kind,reason,**extra):
        return SolverChoice(kind,reason,n,roots,operator_budget_bytes=maximum_operator_bytes,**extra)
    if targeted or evaluation!='algebraic' or solver.configuration_symmetry is not None:
        return choice('stored','requested contraction/evaluation uses the stored-operator solver')
    if n<512 or roots*4>=n or maximum_subspace<min(n,2*roots+2):
        return choice('stored','small space or many roots favors stored operators')
    ref=solver.reference;states=solver.states
    indices=np.unique(np.linspace(0,n-1,min(8,n),dtype=int));columns=tuple(states[i] for i in indices)
    from .boson_native import rectangular_normal_matrix,prepare_normal_rows
    index=prepare_normal_rows(states,ref.state_dimension)
    widths={}
    def width(poly):
        key=id(poly)
        if key not in widths:
            if hasattr(poly,'rectangular_matrix'):matrix=poly.rectangular_matrix(states,columns)
            else:matrix=rectangular_normal_matrix(poly,states,columns,row_index=index)
            if matrix is None:
                selected=set(states)
                value=sum(sum(m in selected for m in poly.connected_column(s)) for s in columns)/len(columns)
            else:value=matrix.nnz/len(columns)
            widths[key]=value
        return widths[key]
    bare=[width(p) for p in ref.bare.components]
    full=solver.finite_domain is not None and set(states)==solver.finite_domain
    a1,a2=(0.,0.) if full else (width(ref.generator_first),width(ref.generator_second))
    # Includes intermediates from the two selected-space commutators. This
    # is an estimate from sampled connectivity, not a rigorous memory bound.
    effective=min(n,bare[2]+2*a1*bare[1]+2*a2*bare[0]+4*a1*a1*bare[0])
    property_width=0.
    for grades in ref.bare_properties.values():
        w=[width(p) for p in grades.components]
        property_width+=min(n,sum(w)+2*a1*w[0]+2*a1*w[1]+2*a2*w[0]+4*a1*a1*w[0])
    estimated=int(24*n*(sum(widths.values())+2*(effective+property_width))+8*n*(len(widths)+12))
    extra=dict(sampled_columns=len(columns),estimated_stored_operator_bytes=estimated)
    if estimated>maximum_operator_bytes:
        return choice('actions','sampled operator storage exceeds budget',**extra)
    probe=_measure_costs(solver,roots,effective+property_width)
    if probe is None:return choice('stored','operators fit budget; no bounded representative timing available',**extra)
    direct,stored,report=probe
    direct,stored,feedback=_apply_feedback(solver,roots,direct,stored)
    extra.update(estimated_action_seconds=direct,estimated_stored_seconds=stored,cost_probe=report,measured_feedback=feedback)
    if feedback['last_representation'] is None and direct<stored:
        return choice('actions','initial timed estimate favors direct actions',**extra)
    if feedback['last_representation']=='actions' and stored>=.8*direct:
        return choice('actions','retained observed action solver; no estimated 20 percent gain from switching',**extra)
    if direct<.8*stored:
        return choice('actions','timed cost estimate favors direct actions by more than 20 percent',**extra)
    return choice('stored','operators fit budget; timed cost estimate favors stored operators or is inconclusive',**extra)


def _measure_costs(solver,roots,operator_width):
    """A bounded-size pilot; cost estimates guide selection, not error control.

    At most 128 rows and four vectors are used. Initial setup/compilation is
    reported separately from two warm repetitions. Coefficient count is
    capped; unsupported cases retain the memory-based choice.
    """
    from .matrix_free import PolynomialAction
    from .boson_native import rectangular_normal_matrix,prepare_normal_rows
    from scipy import sparse
    ref=solver.reference;n=len(solver.states)
    candidates=[p for p in ref.bare.components[1:] if 0<len(p.coefficients)<=25000]
    if not candidates:return None
    poly=max(candidates,key=lambda p:len(p.coefficients));rank=min(roots,4)
    key=id(poly),rank,n.bit_length()
    cache=getattr(solver,'_representation_cost_probes',None)
    if cache is None:cache={};solver._representation_cost_probes=cache
    if key in cache:
        sample=dict(cache[key]);sample['reused']=True
    else:
        pilot_started=perf_counter();started=pilot_started
        ids=np.unique(np.linspace(0,n-1,min(n,128),dtype=int));states=tuple(solver.states[i] for i in ids)
        index=prepare_normal_rows(states,ref.state_dimension)
        action=PolynomialAction(poly,states,index=index,workers=1)
        setup=perf_counter()-started;vectors=np.random.default_rng(938).normal(size=(len(states),rank))
        started=perf_counter();actual=action@vectors;first=perf_counter()-started
        def project():
            if hasattr(poly,'rectangular_matrix'):return poly.rectangular_matrix(states,states)
            matrix=rectangular_normal_matrix(poly,states,states,row_index=index)
            if matrix is not None:return matrix
            lookup={s:i for i,s in enumerate(states)};ii=[];jj=[];vv=[]
            for j,s in enumerate(states):
                for t,v in poly.connected_column(s).items():
                    if t in lookup:ii.append(lookup[t]);jj.append(j);vv.append(v)
            return sparse.csr_matrix((vv,(ii,jj)),shape=(len(states),len(states)))
        matrix=project();expected=matrix@vectors
        error=float(np.max(abs(actual-expected),initial=0))
        if error>1e-9*max(1.,float(np.max(abs(expected),initial=0))):
            raise ArithmeticError('representation timing probe action disagrees with projection')
        direct=[];projection=[];spmv=[]
        for _ in range(2):
            started=perf_counter();action@vectors;direct.append(perf_counter()-started)
            started=perf_counter();matrix=project();projection.append(perf_counter()-started)
            started=perf_counter();matrix@vectors;spmv.append(perf_counter()-started)
        sample=dict(probe_rows=len(states),probe_rank=rank,coefficient_terms=len(poly.coefficients),
            calibration_selected_dimension=n,setup_seconds=setup,first_action_seconds=first,
            warm_action_seconds=float(np.median(direct)),warm_projection_seconds=float(np.median(projection)),
            warm_sparse_product_seconds=float(np.median(spmv)),sampled_nonzeros=matrix.nnz,
            maximum_action_difference=error,reused=False,probe_total_seconds=perf_counter()-pilot_started)
        cache[key]=dict(sample)
        while len(cache)>8:cache.pop(next(iter(cache)))
    scale=n/sample['probe_rows'];iterations=max(12,min(80,4*roots))
    observed=[r['iterations'] for r in _compatible_history(solver,roots) if r['representation']=='actions' and r['iterations']]
    if observed:iterations=max(1,int(np.ceil(np.median(observed[-3:]))))
    finite=solver.finite_domain is not None
    h=ref.bare if finite else ref.transformed
    polys=[*h.components,ref.generator_first,ref.generator_second,
        *(p for g in ref.bare_properties.values() for p in g.components)]
    terms=sum(len(p.coefficients) for p in polys)
    work=max(1.,terms/sample['coefficient_terms'])
    # The unrestricted internal transformation applies generators repeatedly;
    # finite-domain Hamiltonian actions use rectangular factors instead.
    direct_factor=1.5 if finite else 4.
    direct=sample['warm_action_seconds']*scale*work*(iterations*direct_factor+1)
    build=sample['warm_projection_seconds']*scale*work
    sparse_factor=max(1.,n*operator_width/max(1,sample['sampled_nonzeros']))
    stored=build+sample['warm_sparse_product_seconds']*sparse_factor*iterations
    sample.update(assumed_block_iterations=iterations,term_work_factor=work,
        model='sampled construction and action costs; heuristic, no total-time guarantee')
    return float(direct),float(stored),sample


def feedback_context(solver,roots,maximum_subspace,tolerance,operator_family="hybrid",maximum_operator_bytes=256*1024**2):
    from .runtime import timing_resource_key
    roots=len(solver.states) if roots is None else roots
    finite='unrestricted' if solver.finite_domain is None else ('full' if set(solver.states)==solver.finite_domain else 'partial')
    return (solver.reference.partition_signature,roots,finite,maximum_subspace,tolerance,timing_resource_key(),operator_family,maximum_operator_bytes)



def observe_solution(solver,result,seconds):
    if not np.isfinite(seconds) or seconds<=0:return
    context=getattr(solver,'_active_cost_context',None)
    if context is None:return
    diagnostics=result.diagnostics
    row=dict(context=context,dimension=len(solver.states),roots=len(result.energies_cm),
        representation='actions' if diagnostics.get('matrix_free',False) else 'stored',seconds=float(seconds),
        iterations=diagnostics.get('davidson_iterations'),vector_actions=diagnostics.get('davidson_vector_actions',diagnostics.get('arpack_vector_actions')),
        preparation_seconds=diagnostics.get('action_preparation_seconds',diagnostics.get('selected_matrix_update_seconds')),
        diagonalization_seconds=diagnostics.get('selected_diagonalization_seconds'),
        recycled_roots=diagnostics.get('recycled_roots',0),residual_cm=diagnostics.get('max_eigenpair_residual_cm'))
    history=getattr(solver,'_solver_cost_history',None)
    if history is None:history=[];solver._solver_cost_history=history
    history.append(row);del history[:-32]


def _compatible_history(solver,roots):
    n=len(solver.states);context=getattr(solver,'_active_cost_context',None)
    if context is None:return []
    return [r for r in getattr(solver,'_solver_cost_history',[]) if r['context']==context
        and r['roots']==roots and .5*n<=r['dimension']<=2*n]


def _apply_feedback(solver,roots,direct,stored):
    n=len(solver.states);history=_compatible_history(solver,roots);report={}
    estimates={}
    for kind,baseline in [('actions',direct),('stored',stored)]:
        rows=[r for r in history if r['representation']==kind][-4:]
        exponent=1.
        # Adjacent observed dimensions supply a local cost slope; clipping
        # prevents a noisy small timing from dominating the next choice.
        slopes=[np.log(b['seconds']/a['seconds'])/np.log(b['dimension']/a['dimension'])
            for a,b in zip(rows,rows[1:]) if b['dimension']>=1.1*a['dimension']]
        if slopes:exponent=float(np.clip(np.median(slopes),.5,3.))
        estimates[kind]=float(np.median([r['seconds']*(n/r['dimension'])**exponent for r in rows])) if rows else baseline
        report[kind]=dict(observations=len(rows),source='observed compatible solves' if rows else 'timing pilot',
            local_dimension_exponent=exponent,observed_iterations=[r['iterations'] for r in rows],
            observed_vector_actions=[r['vector_actions'] for r in rows])
    report['last_representation']=history[-1]['representation'] if history else None
    return estimates['actions'],estimates['stored'],report
