"""Finite energy/gradient fit of the independent Exp-PE Gaussian backend.

Only saved, explicitly designated QM training observations enter optimization.
Shared pivot/site geometry is supplied once; no ZAFF parameter source is used.
The result is a candidate, not an authorization for capture or QM acquisition.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares

from matrix_engines.exppe_gaussian import ExpPEGaussianModel, site_weights_from_rigid_pivots


def select_training_admissible_candidate(candidates, *, energy_tolerance=1e-4, gradient_tolerance=1e-4):
    """Apply the declared maximum training E/G gates before score selection.

    Only training maxima and the precomputed training-deletion score enter
    this choice. Independent-control errors are deliberately not consulted.
    Candidate order breaks exact score ties deterministically.
    """
    if not np.isfinite([energy_tolerance,gradient_tolerance]).all() or min(energy_tolerance,gradient_tolerance)<=0:
        raise ValueError('finite positive training tolerances required')
    admissible=[]
    for candidate in candidates:
        values=[candidate[k] for k in ('training_energy_max','training_gradient_max','score')]
        if (np.isfinite(values).all() and min(values)>=0
                and values[0]<=energy_tolerance and values[1]<=gradient_tolerance):
            admissible.append(candidate)
    if not admissible:raise ValueError('no training-admissible candidate; independent controls remain excluded')
    return min(admissible,key=lambda row:row['score'])


@dataclass
class PairFitParameterization:
    """Grouped positive pair parameters and exactly constrained site charges.

    Positions use the shared initial pivot map. The compact option shares width
    and hardness scales by fragment and the radial shapes globally; the grouped
    option resolves site equivalences and pair types. Site displacement scales
    may be fitted before the PES is frozen for variational VRC integration.
    """
    seed: ExpPEGaussianModel
    charge_groups: np.ndarray
    independent_groups: bool = False
    pivot_origin_weights: np.ndarray | None = None

    def __post_init__(self):
        groups = np.asarray(self.charge_groups)
        ns = len(self.seed.charges_e)
        if (groups.shape != (ns,) or groups.dtype.kind not in 'iu'
                or set(groups.tolist()) != set(range(len(np.unique(groups))))):
            raise ValueError('contiguous integer equivalence groups per charge site required')
        self.charge_groups = groups.astype(int)
        design = np.eye(int(groups.max())+1)[groups]
        reference = np.linalg.lstsq(design, self.seed.charges_e, rcond=None)[0]
        if not np.allclose(design@reference, self.seed.charges_e, atol=1e-12, rtol=0):
            raise ValueError('seed charges violate supplied site equivalences')
        ids = self.seed._site_fragment_ids
        constraints = np.array([design[ids == f].sum(0) for f in np.unique(ids)])
        self._charge_basis = design@null_space(constraints)
        self._nf = len(np.unique(ids)); self._ng = len(self.seed.epsilon_hartree)
        self._alpha_groups = np.arange(self._ng) if self.independent_groups else np.zeros(self._ng, int)
        self._site_groups = self.charge_groups if self.independent_groups else ids
        na = int(self._alpha_groups.max())+1; nw = int(self._site_groups.max())+1
        if self.seed.hardness_hartree is None or np.any(self.seed.epsilon_hartree <= 0):
            raise ValueError('positive seed well depths and polarizable charges required')
        if self.pivot_origin_weights is not None:
            self.pivot_origin_weights = np.asarray(self.pivot_origin_weights, float)
            if (self.pivot_origin_weights.shape != self.seed.site_atom_weights.shape
                    or not np.all(np.isfinite(self.pivot_origin_weights))
                    or not np.allclose(self.pivot_origin_weights.sum(1), 1., atol=1e-12, rtol=0)):
                raise ValueError('affine origins required for fitted virtual-site distances')
        npivot = self._nf if self.pivot_origin_weights is not None else 0
        self._na, self._nw, self._npivot = na, nw, npivot
        self._nbeta = na if self.seed.radial_form == 'double-exponential' else 0
        beta_lower = beta_upper = np.empty(0)
        if self._nbeta:
            ratio = self.seed.beta/self.seed.alpha
            beta_lower = np.array([np.log(.05/min(ratio[self._alpha_groups == a])) for a in range(na)])
            beta_upper = np.array([np.log(.95/max(ratio[self._alpha_groups == a])) for a in range(na)])
        self.initial = np.r_[np.log(self.seed.epsilon_hartree), np.log(self.seed.r_min_angstrom),
                             np.zeros(na+self._nbeta+2*nw+npivot+self._charge_basis.shape[1])]
        alpha_min = np.array([min(self.seed.alpha[self._alpha_groups == a]) for a in range(na)])
        alpha_max = np.array([max(self.seed.alpha[self._alpha_groups == a]) for a in range(na)])
        self.lower = np.r_[np.full(self._ng, np.log(1e-8)), np.full(self._ng, np.log(.8)),
                           np.log(4.01/alpha_min), beta_lower, np.full(nw, np.log(.25)),
                           np.full(nw, np.log(.02)), np.full(npivot, np.log(.2)),
                           np.full(self._charge_basis.shape[1], -.75)]
        self.upper = np.r_[np.full(self._ng, np.log(.2)), np.full(self._ng, np.log(6.)),
                           np.log(40/alpha_max), beta_upper, np.full(nw, np.log(2.5)),
                           np.full(nw, np.log(100.)), np.full(npivot, np.log(3.)),
                           np.full(self._charge_basis.shape[1], .75)]

    def build(self, vector):
        v = np.asarray(vector, float); g = self._ng; a = self._na; w = self._nw; start = 2*g
        if v.shape != self.initial.shape or not np.all(np.isfinite(v)):
            raise ValueError('finite matching pair-fit parameter vector required')
        groups = self._site_groups
        response_start = start+a+self._nbeta
        record = self.seed.to_dict()
        position_end = response_start+2*w+self._npivot
        record.update(epsilon_hartree=np.exp(v[:g]).tolist(), r_min_angstrom=np.exp(v[g:2*g]).tolist(),
            alpha=(self.seed.alpha*np.exp(v[start:start+a])[self._alpha_groups]).tolist(),
            gaussian_sigma_angstrom=(self.seed.gaussian_sigma_angstrom*np.exp(v[response_start:response_start+w])[groups]).tolist(),
            hardness_hartree=(self.seed.hardness_hartree*np.exp(v[response_start+w:response_start+2*w])[groups]).tolist(),
            charges_e=(self.seed.charges_e+self._charge_basis@v[position_end:]).tolist())
        if self._nbeta:
            record['beta'] = (np.asarray(record['alpha'])*(self.seed.beta/self.seed.alpha)*np.exp(v[start+a:response_start])[self._alpha_groups]).tolist()
        if self._npivot:
            offset = self.seed.site_atom_weights-self.pivot_origin_weights
            scaling = np.exp(v[response_start+2*w:position_end])[self.seed._site_fragment_ids]
            record['site_atom_weights'] = (self.pivot_origin_weights+scaling[:, None]*offset).tolist()
            if self.seed.metadata.get('radial_centers_follow_charge_sites', False):
                if self.seed.radial_site_weights is None or not np.array_equal(
                        self.seed.radial_site_weights, self.seed.site_atom_weights):
                    raise ValueError('shared radial and charge centers require identical seed maps')
                record['radial_site_weights'] = record['site_atom_weights']
            record['metadata']['fitted_site_displacement_scales'] = np.exp(v[response_start+2*w:position_end]).tolist()
            record['metadata']['post_fit_pivot_policy'] = 'PES/site map frozen; variational VRC pivots may move independently'
        return ExpPEGaussianModel.from_dict(record)


def fit_pair_observations(parameterization, geometries, frames, observations, *, source_ids,
                          source_roles, initial=None, max_nfev=300, prior_weight=1e-4,
                          energy_tolerance=1e-4, gradient_tolerance=1e-4, checkpoint=None,
                          observation_transform=None):
    """Joint conservative fit, with a bounded budget and optional checkpoints."""
    xyz, directions, y = map(lambda v: np.asarray(v, float), (geometries, frames, observations))
    if (xyz.ndim != 3 or xyz.shape[1:] != (len(parameterization.seed.atoms), 3)
            or directions.ndim != 3 or directions.shape[0] != len(xyz)
            or directions.shape[2] != xyz.shape[1]*3 or y.shape != (len(xyz), 1+directions.shape[1])
            or len(source_ids) != len(xyz) or len(set(source_ids)) != len(xyz)
            or len(source_roles) != len(xyz) or any(role != 'qm_training' for role in source_roles)
            or not all(np.all(np.isfinite(v)) for v in (xyz, directions, y))
            or min(energy_tolerance, gradient_tolerance) <= 0 or prior_weight < 0 or max_nfev < 1):
        raise ValueError('finite compatible QM training observations and explicit provenance required')
    scales = np.r_[energy_tolerance, np.full(directions.shape[1], gradient_tolerance)]
    transform=None if observation_transform is None else np.asarray(observation_transform,float)
    if transform is not None and (transform.shape!=(y.size,y.size) or not np.isfinite(transform).all()):
        raise ValueError('finite square training-observation transform required')
    origin = parameterization.initial
    first = origin.copy() if initial is None else np.asarray(initial, float)
    calls = 0; best = float('inf')

    def objective(v):
        nonlocal calls, best
        field = parameterization.build(v)
        e, grad, _, _ = field.evaluate_arrays(xyz)
        prediction = np.column_stack((e, np.einsum('nka,na->nk', directions, grad.reshape(len(xyz), -1))))
        error=(prediction-y).ravel()
        if transform is not None:error=transform@error
        residual = (error.reshape(y.shape)/scales).ravel()/np.sqrt(len(xyz))
        residual = np.r_[residual, np.sqrt(prior_weight)*(v-origin)]
        calls += 1
        value = float(residual@residual)
        if checkpoint is not None and value < best:
            best = value; checkpoint(v.copy(), dict(objective=value, residual_calls=calls))
        return residual

    result = least_squares(objective, first, bounds=(parameterization.lower, parameterization.upper),
        method='trf', jac='2-point', loss='linear',
        max_nfev=max_nfev, ftol=1e-9, xtol=1e-9, gtol=1e-8, x_scale='jac')
    field = parameterization.build(result.x)
    report = dict(optimizer_converged=bool(result.success), optimizer_message=result.message,
        nfev=int(result.nfev), residual_calls=calls, parameter_count=len(result.x),
        objective=float(2*result.cost), energy_tolerance_hartree=energy_tolerance,
        gradient_tolerance_hartree_per_bohr=gradient_tolerance, prior_weight=prior_weight,
        training_ids=list(source_ids), source_roles=list(source_roles),
        validation_used_for_fit=False, physical_field_qualified=False)
    report.update(optimizer='scipy.optimize.least_squares', method='trf', jacobian='2-point',
        loss='linear', ftol=1e-9, xtol=1e-9, gtol=1e-8, x_scale='jac',
        optimality=float(result.optimality), status=int(result.status),
        active_bounds=result.active_mask.tolist(), max_nfev=int(max_nfev))
    report['training_observation_transform_used']=transform is not None
    return field, result.x, report


def pair_parameterization_at_pivots(parameters, reference_angstrom, site_indices,
                                    pivot_positions_angstrom, pivot_fragments):
    """Explicit opt-in site relocation before refitting; never mutate a PES.

    Returned parameters MUST enter fit_pair_observations and fresh independent
    qualification. The default field evaluation never follows VRC pivots.
    """
    indices = np.asarray(site_indices)
    if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or not len(indices)
            or len(set(indices.tolist())) != len(indices) or np.any(indices < 0)
            or np.any(indices >= len(parameters.seed.charges_e))
            or not np.array_equal(parameters.seed._site_fragment_ids[indices], pivot_fragments)):
        raise ValueError('unique charge-site indices with matching pivot fragments required')
    mapped = site_weights_from_rigid_pivots(reference_angstrom, parameters.seed.fragment_ids,
        pivot_positions_angstrom, pivot_fragments)
    if len(mapped) != len(indices): raise ValueError('one pivot per relocated charge site required')
    record = parameters.seed.to_dict()
    weights = np.array(record['site_atom_weights']); weights[indices] = mapped
    record['site_atom_weights'] = weights.tolist()
    if parameters.seed.metadata.get('radial_centers_follow_charge_sites', False):
        if parameters.seed.radial_site_weights is None or not np.array_equal(
                parameters.seed.radial_site_weights, parameters.seed.site_atom_weights):
            raise ValueError('shared radial and charge centers require identical seed maps')
        record['radial_site_weights'] = weights.tolist()
    record['metadata'].update(parent_potential_id=parameters.seed.potential_id,
        site_update='explicit pivot relocation followed by required QM refit',
        previous_qualification_invalidated=True,
        post_fit_pivot_policy='PES/site map frozen; variational VRC pivots may move independently')
    return PairFitParameterization(ExpPEGaussianModel.from_dict(record), parameters.charge_groups,
                                   independent_groups=parameters.independent_groups)
