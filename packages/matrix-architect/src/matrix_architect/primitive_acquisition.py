"""Budget orchestration for native ZAFF primitive-support enrichment.

No PES basis, geometry generator, fitting solver or electronic engine lives
here. Models and observations are supplied by their existing owners. The
matrix-qm constrained fitter and ARCHITECT ESALC-I selector are reused.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np

from matrix_qm.surface_fit import fit_architect_linear_surface
from .esalci_sampling import select_esalci_acquisition_points


@dataclass(frozen=True)
class PrimitiveAcquisitionBudget:
    maximum_eg_points: int
    maximum_refinement_hessians: int
    maximum_condition: float
    maximum_whitened_residual: float

    def __post_init__(self):
        for value, minimum in ((self.maximum_eg_points, 1),
                               (self.maximum_refinement_hessians, 0)):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError('Invalid acquisition count budget')
        if (not np.isfinite(self.maximum_condition) or self.maximum_condition < 1
                or not np.isfinite(self.maximum_whitened_residual)
                or self.maximum_whitened_residual <= 0):
            raise ValueError('Finite positive fit criteria required')


def acquire_zaff_primitive_hierarchy(*, maximum_primitive_order, term_supports,
        budget, esalci_contract_hash, make_problem, candidates, observe,
        independent_validate, initial_observations=(), freeze_lower=None,
        checkpoint=None, metric=None, eg_stage_limits=None, assess_training=None):
    """Visit one-primitive, pair, triple, ... cumulative native models.

    ``make_problem(order, observations, frozen)`` returns the existing
    ArchitectLinearFitProblem with whitened observation weights. It owns
    native response assembly, physical priors, reference equalities and
    residual subtraction. ``term_supports`` maps stable coefficient labels to
    their nominal primitive identifiers; radial support dependencies remain
    separate model metadata and MUST be differentiated by the model owner.

    ``candidates(order, fit_or_none, kind, observations)`` supplies existing
    EsalciSamplingCandidate objects with model-only uncertainty/leverage
    scores. No target values may be inspected to construct those scores.
    ``observe(point_id, 'EG'|'H')`` supplies a raw owner-defined observation.
    Initial observations are (point_id, kind, payload) triples, including any
    already-paid reference Hessian, which is recorded separately in costs.

    E/G is acquired across enrichment stages before ANY new Hessian. Hessians
    only upgrade previously acquired E/G points, in the final requested stage.
    Optional ``freeze_lower(order, fit)`` explicitly approves freezing a passed
    lower resolution; without it lower coefficients are jointly refitted.
    Independent validation is called once, after numerical criteria pass. Its
    observations/costs must be reported by that callback, never used in ranking.
    ``assess_training(order, fit, observations)`` can require owner-defined
    uncertainty or observable controls before opening independent validation.
    It receives only training observations and must not inspect reserved data.
    No result here installs a field or certifies its physical asymptotes.
    """
    if (not isinstance(maximum_primitive_order, int)
            or isinstance(maximum_primitive_order, bool)
            or maximum_primitive_order < 1 or not esalci_contract_hash):
        raise ValueError('Primitive order and immutable coordinate contract required')
    supports = {label: frozenset(ids) for label, ids in term_supports.items()}
    limits=tuple(eg_stage_limits or [budget.maximum_eg_points]*maximum_primitive_order)
    if (len(limits)!=maximum_primitive_order or any(not isinstance(v,int) or not 1<=v<=budget.maximum_eg_points for v in limits)
            or tuple(sorted(limits))!=limits or limits[-1]!=budget.maximum_eg_points):
        raise ValueError('Nested E/G stage limits must end at the global budget')
    if not supports or any(not label or not ids for label, ids in supports.items()):
        raise ValueError('Named native coefficient supports required')
    data, initial, paid, history, frozen = {}, [], [], [], {}
    for point, kind, payload in initial_observations:
        if not point or kind not in {'EG', 'H'} or (point, kind) in data:
            raise ValueError('Unique initial EG/H observations required')
        data[point, kind] = payload
        initial.append(dict(point_id=point, kind=kind))
    if sum(k == 'EG' for _, k in data) > budget.maximum_eg_points:
        raise ValueError('Existing E/G observations exceed declared total budget')

    def snapshot():
        return MappingProxyType(dict(data))

    def solve(order):
        problem = make_problem(order, snapshot(), MappingProxyType(dict(frozen)))
        for label in problem.coefficient_labels:
            if label not in supports or len(supports[label]) > order:
                raise ValueError('Problem includes undeclared or higher-order primitive term')
        if not set(frozen) <= set(problem.coefficient_labels):
            raise ValueError('Enrichment dropped frozen lower-resolution terms')
        for label, value in frozen.items():
            if problem.fixed_coefficients.get(label) != value:
                raise ValueError('Frozen coefficients must remain fixed in owner problem')
        fit = fit_architect_linear_surface(problem)
        d = fit.diagnostics
        # Native owner policies can append physical-prior rows to the fit.
        # Priors must never masquerade as acquired observational rank.
        count = problem.metadata.get('acquisition_data_row_count', len(problem.observations))
        if not isinstance(count, int) or not 1 <= count <= len(problem.observations):
            raise ValueError('Valid acquired data row count required')
        if count < len(problem.observations):
            observed = replace(problem, design_matrix=problem.design_matrix[:count],
                observations=problem.observations[:count],
                observation_labels=problem.observation_labels[:count],
                base_weights=problem.base_weights[:count],
                weight_components={k:v[:count] for k,v in problem.weight_components.items()})
            d = fit_architect_linear_surface(observed).diagnostics
        residual = float(np.max(abs(fit.residuals[:count])*np.sqrt(fit.total_weights[:count])))
        passed = bool(not d.rank_deficient
            and d.full_condition_number is not None
            and d.full_condition_number <= budget.maximum_condition
            and residual <= budget.maximum_whitened_residual)
        owner_control=(dict(assess_training(order,fit,snapshot())) if assess_training else {'passed':True})
        if not isinstance(owner_control.get('passed'),bool):raise ValueError('Training assessment requires explicit passed boolean')
        passed=passed and owner_control['passed']
        history.append(dict(primitive_order=order, fit_passed=passed, training_assessment=owner_control,
            maximum_whitened_residual=residual, diagnostics=d.to_dict(),
            objective_diagnostics=fit.diagnostics.to_dict(), prior_rows=len(problem.observations)-count,
            coefficients=fit.coefficient_map, paid_request_count=len(paid)))
        if checkpoint:
            checkpoint(dict(history=list(history), initial_observations=list(initial),
                            paid_requests=list(paid)))
        return fit, passed

    def request(order, fit, kind):
        pool = tuple(candidates(order, fit, kind, snapshot()))
        if len({p.point_id for p in pool}) != len(pool):
            raise ValueError('Duplicate candidate identifiers')
        # Reuse the existing orbit identities; do not invent a second
        # symmetry detector. Exclude paid representatives across all stages,
        # including initial points present in the supplied candidate pool.
        used_orbits = {r['selection']['orbit_id'] for r in paid if r['kind'] == kind}
        used_orbits.update((p.orbit_id or p.point_id) for p in pool
                           if (p.point_id, kind) in data)
        eligible = [p for p in pool if (p.point_id, kind) not in data
                    and (p.orbit_id or p.point_id) not in used_orbits
                    and (kind != 'H' or (p.point_id, 'EG') in data)]
        if not eligible:
            return False
        chosen = select_esalci_acquisition_points(eligible, maximum_points=1,
            esalci_contract_hash=esalci_contract_hash, metric=metric)[0]
        point = chosen['point_id']
        payload = observe(point, kind)
        data[point, kind] = payload
        paid.append(dict(point_id=point, kind=kind, selection=chosen))
        return True

    fit, passed = None, False
    for order in range(1, maximum_primitive_order+1):
        fit, passed = solve(order) if data else (None, False)
        while not passed and sum(k == 'EG' for _, k in data) < limits[order-1]:
            if not request(order, fit, 'EG'):
                break
            fit, passed = solve(order)
        if passed and order < maximum_primitive_order and freeze_lower:
            if freeze_lower(order, fit) is True:
                frozen.update(fit.coefficient_map)
    while not passed and sum(r['kind'] == 'H' for r in paid) < budget.maximum_refinement_hessians:
        if not request(maximum_primitive_order, fit, 'H'):
            break
        fit, passed = solve(maximum_primitive_order)
    validation = (independent_validate(fit) if passed else
                  dict(accepted=False, reason='Numerical criteria not met within budget', cost=[]))
    return dict(fit=fit, numerical_criteria_passed=passed,
        independent_validation=validation,
        accepted=bool(passed and validation.get('accepted') is True),
        history=history, initial_observations=initial, paid_requests=paid,
        eg_points_used=sum(k == 'EG' for _, k in data),
        prior_hessians=sum(r['kind'] == 'H' for r in initial),
        refinement_hessians_paid=sum(r['kind'] == 'H' for r in paid),
        global_minimum_hessian_count_proven=False, physical_field_adopted=False)


def load_primitive_spectroscopy_protocol(version=2):
    """Return the versioned owner protocol and content identity for Keymaker.

    This is a protocol description, not a dispatcher or promotion certificate.
    The existing field.fit.v1 atlas route and matrix-core workflow remain the
    only orchestration authority. Scientific implementations are not copied.
    """
    import hashlib
    import json
    from importlib.resources import files
    if version not in (1,2):raise ValueError('Unknown immutable primitive protocol version')
    raw=files('matrix_architect').joinpath(f'data/zaff_primitive_spectroscopy_protocol_v{version}.json').read_bytes()
    payload=json.loads(raw)
    if payload['id']!=f'zaff-primitive-adaptive-spectroscopy.v{version}' or payload['version']!=version:
        raise ValueError('Primitive protocol identity differs')
    return dict(protocol=payload,sha256=hashlib.sha256(raw).hexdigest())


def build_primitive_spectroscopy_workflow(project_id, *, version=2, observed_artifacts=()):
    """Materialize the protocol as the existing Keymaker workflow contract.

    This only constructs the auditable plan. A scheduler must qualify the
    declared owner binding/capabilities before executing a new action. It
    neither installs a field nor fabricates passed artifacts or permissions.
    """
    from matrix_core.workflow import WorkflowPlan,WorkflowStep,WorkflowBackend
    record=load_primitive_spectroscopy_protocol(version)
    steps=[]
    for stage in record['protocol']['stages']:
        steps.append(WorkflowStep(id=stage['id'],tool=stage['tool'],action=stage['action'],title=stage['title'],
            description=stage['gate']+' Owner APIs: '+', '.join(stage['owner_api'])+'. Protocol SHA256: '+record['sha256'],
            depends_on=(() if not steps else (steps[-1].id,)),
            required_artifacts=tuple(stage['requires']),produced_artifacts=tuple(stage['produces']),
            backend=WorkflowBackend(role=stage['id'],execution='remote')))
    return WorkflowPlan(project_id=str(project_id),recipe_key=record['protocol']['id'],
        recipe_title='ZAFF primitive acquisition and same-surface spectral reconstruction',
        objective='Few adaptive EG, minimum indispensable H, immutable physical parent, explicit coverage and strict spectral/PES gates',
        steps=tuple(steps),observed_artifacts=tuple(observed_artifacts))
