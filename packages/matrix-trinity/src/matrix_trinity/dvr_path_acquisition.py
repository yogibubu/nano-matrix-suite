"""Finite approved DVR acquisitions through SMITH coordinates and LINK.

This boundary owns the acquisition budget and reference-coordinate gate.
LINK owns optimization, Gaussian owns the electronic evaluation, and the
registered sparse analytic-fit protocol owns the subsequent DVR potential.
"""
import json
from pathlib import Path
import threading
import numpy as np
from matrix_link.optimizer import GeometryEvaluationService, optimize_geometry, optimizer_result_to_json
from matrix_smith import evaluate_gic_values


def acquire_vertical_dvr_points(*,root,points,source_xyzin,backend,maximum_jobs):
    """Use the standard LINK/Gaussian adapter on the same relaxed geometries.

    Each approved amplitude permits one vertical job. Existing successful
    native point artifacts are reused; a failed acquisition never authorizes
    an additional electronic point or a larger budget.
    """
    from matrix_link.scan import ScanPoint,run_qm_scan_points,point_result_to_json
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if len(points)>maximum_jobs or backend.gradient_mode!='energy' or backend.electronic_state<1:
        raise ValueError('finite vertical energy-only excited-state acquisition required')
    budget=ElectronicAcquisitionBudget(root/'electronic_budget.json',{str(k):1 for k in points},total_limit=maximum_jobs)
    rows={}
    for key,record in sorted(points.items(),key=lambda x:int(x[0])):
        output=root/f'Q{int(key):02d}.json'
        if output.exists():
            saved=json.loads(output.read_text())
            if saved.get('source_coordinates_angstrom')!=record['coordinates_angstrom']:
                raise ValueError('vertical restart geometry differs from the relaxed path')
            rows[key]=saved;continue
        budget.reserve(key)
        point=ScanPoint(index=int(key),displacement=float(record['Q_actual']),coordinates_angstrom=np.array(record['coordinates_angstrom']))
        result=run_qm_scan_points(source_xyzin,[point],backend,run_dir=root/f'Q{int(key):02d}')[0]
        if result.energy_hartree is None or len(result.execution.get('state_ids',[]))!=backend.excited_states:
            raise RuntimeError('vertical job did not supply the complete approved state manifold')
        row=dict(result=point_result_to_json(result),source_coordinates_angstrom=record['coordinates_angstrom'],
            Q_actual=record['Q_actual'],source_S0_energy_hartree=record['energy_hartree'])
        output.write_text(json.dumps(row,indent=2));rows[key]=row
    return dict(status='VERTICAL_POINTS_COMPLETE_PENDING_FIT',points=rows,maximum_jobs=maximum_jobs,
        new_geometry_sampling=False,analytic_DVR_grid_is_not_an_electronic_grid=True)


def qualify_frozen_dvr_constraint(service,*,promoted_index,target_value,tolerance=1e-8):
    """Test the requested amplitude and transverse LINK realizations, without QM."""
    definition=service.coordinate_model.sonic_definition
    n=len(service.coordinate_model.labels)
    zero=np.zeros(n);base=service.coordinates_from_q(zero)
    measure=lambda xyz:float(evaluate_gic_values(definition,coordinates_angstrom=xyz)[promoted_index])
    initial=measure(base);maximum=0.
    # Each active coordinate and a joint displacement exercise the actual
    # LINK backtransform, not a separate linear surrogate of the constraint.
    for vector in [*(1e-4*np.eye(n)),1e-4*np.sin(np.arange(n)+1.)]:
        value=measure(service.coordinates_from_q(vector))
        maximum=max(maximum,abs(value-initial))
    if abs(initial-target_value)>tolerance or maximum>tolerance:
        raise RuntimeError('LINK realization violates the requested frozen DVR amplitude')
    return dict(status='PASS',initial_value=initial,requested_value=float(target_value),
        initial_error=abs(initial-target_value),maximum_transverse_drift=maximum,
        active_coordinates_tested=n,tolerance=tolerance,new_QM_evaluations=0)


def qualify_reused_relaxed_dvr_point(*,definition,promoted_index,target_value,
        coordinates_angstrom,energy_hartree,stored_force,rotation,masses_amu,
        direction_mass_weighted,coordinate_tolerance,gradient_tolerance):
    """Qualify saved geometry/force evidence before reusing a relaxed point."""
    xyz=np.asarray(coordinates_angstrom,float);gradient=np.asarray(stored_force['gradient_hartree_per_bohr']).reshape(-1,3)@np.asarray(rotation,float)
    masses=np.asarray(masses_amu,float);direction=np.asarray(direction_mass_weighted,float).ravel()
    if (xyz.shape!=gradient.shape or xyz.shape!=(len(masses),3)
            or not np.isfinite(gradient).all() or abs(np.linalg.norm(direction)-1)>1e-8
            or abs(stored_force['energy_hartree']-energy_hartree)>1e-8):
        raise ValueError('reused point needs matching finite native energy and gradient evidence')
    actual=float(evaluate_gic_values(definition,coordinates_angstrom=xyz)[promoted_index])
    g=gradient.ravel()/np.repeat(np.sqrt(masses),3)
    transverse=float(np.linalg.norm(g-direction*(g@direction)))
    if abs(actual-target_value)>coordinate_tolerance:
        raise ValueError('saved point is not on the declared frozen DVR coordinate')
    return dict(status='PASS' if transverse<=gradient_tolerance else 'NEEDS_LINK_CONTINUATION',
        actual_coordinate=actual,requested_coordinate=float(target_value),
        coordinate_error=abs(actual-target_value),transverse_gradient_norm=transverse,
        coordinate_tolerance=coordinate_tolerance,gradient_tolerance=gradient_tolerance,new_QM_evaluations=0)


class ElectronicAcquisitionBudget:
    """Count attempts before launch, including failures and earlier work."""
    def __init__(self,path,point_limits,*,total_limit,previous_counts=None):
        self.path=Path(path);self.lock=threading.Lock()
        limits={str(k):int(v) for k,v in point_limits.items()}
        if not limits or min(limits.values())<0 or int(total_limit)<1:
            raise ValueError('explicit finite point and total acquisition limits required')
        expected=dict(point_limits=limits,total_limit=int(total_limit))
        if set(previous_counts or {})-set(limits):
            raise ValueError('earlier work includes a point outside the acquisition plan')
        if self.path.exists():
            self.data=json.loads(self.path.read_text())
            if any(self.data[k]!=v for k,v in expected.items()):
                raise ValueError('stored acquisition budget cannot be changed on restart')
        else:
            self.data=dict(expected,used={k:int((previous_counts or {}).get(k,0)) for k in limits})
            self._validate();self._save()
        self._validate()

    def _validate(self):
        if (set(self.data['used'])!=set(self.data['point_limits'])
                or any(not 0<=v<=self.data['point_limits'][k] for k,v in self.data['used'].items())
                or sum(self.data['used'].values())>self.data['total_limit']):
            raise ValueError('earlier acquisitions exceed or mismatch the approved finite budget')

    def _save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix('.tmp');temp.write_text(json.dumps(self.data,indent=2));temp.replace(self.path)

    def reserve(self,point):
        with self.lock:
            key=str(point)
            if key not in self.data['used']:raise ValueError('point is outside the approved acquisition plan')
            if (self.data['used'][key]>=self.data['point_limits'][key]
                    or sum(self.data['used'].values())>=self.data['total_limit']):
                raise RuntimeError('approved electronic acquisition budget exhausted; no automatic refinement')
            self.data['used'][key]+=1;self._save()


class BudgetedLINKService(GeometryEvaluationService):
    """Enforce a finite acquisition plan without replacing LINK evaluation."""
    def __init__(self,*,acquisition_budget,point_id,**kwargs):
        self.acquisition_budget=acquisition_budget;self.point_id=str(point_id)
        super().__init__(**kwargs)

    def evaluate(self,q,**kwargs):
        cached=None
        if kwargs.get('use_cache',True):
            cached=self.cache.lookup(np.asarray(q,float),requested_properties=kwargs.get('requested_properties',()))
        if cached is None:self.acquisition_budget.reserve(self.point_id)
        return super().evaluate(q,**kwargs)


def acquire_relaxed_dvr_point(*,xyzin_path,run_dir,coordinate_model,backend,settings,
        acquisition_budget,point_id,promoted_index,target_value,constraint_tolerance=1e-8,
        initial_hessian=None,initial_hessian_source='metric-diagonal',initial_evaluation=None,
        electronic_reference=None):
    """Relax only the transverse ESALC-I coordinates at one approved Q."""
    definition=coordinate_model.sonic_definition
    if definition is None or not settings.freeze_inactive_sonic or settings.compute_final_hessian:
        raise ValueError('frozen complete SMITH definition, fixed inactive coordinate and gradient-only LINK required')
    promoted=definition.gics[int(promoted_index)]
    if promoted.identifier in coordinate_model.labels or (promoted.name and promoted.name in coordinate_model.labels):
        raise ValueError('promoted DVR coordinate cannot also be optimized')
    service=BudgetedLINKService(xyzin_path=xyzin_path,run_dir=run_dir,
        coordinate_model=coordinate_model,backend=backend,settings=settings,
        acquisition_budget=acquisition_budget,point_id=point_id)
    if electronic_reference is not None:
        service.accept_electronic_state(electronic_reference)
    if initial_evaluation is not None:
        # A re-centred restart already has a qualified native gradient at q=0.
        # Reusing it must consume neither another SCF nor another QM attempt.
        if (np.max(np.abs(initial_evaluation.q))>1e-12
                or not np.allclose(service.coordinates_from_q(initial_evaluation.q),
                    initial_evaluation.coordinates_angstrom,atol=1e-8,rtol=0)):
            raise ValueError('cached scan restart is not at the new coordinate origin')
        service.cache.add(initial_evaluation)
        service.cache.flush()
        service.accept_electronic_state(initial_evaluation)
        from matrix_link.scan import write_point_result
        points=Path(run_dir)/'points';points.mkdir(exist_ok=True)
        write_point_result(points/'reused_initial.json',initial_evaluation.result)
    original=service.coordinates_from_q
    def checked(q):
        xyz=original(q)
        value=float(evaluate_gic_values(definition,coordinates_angstrom=xyz)[promoted_index])
        if abs(value-target_value)>constraint_tolerance:
            raise RuntimeError('LINK backtransform changed the fixed DVR coordinate')
        return xyz
    service.coordinates_from_q=checked
    checked(np.zeros(len(coordinate_model.labels)))
    result=optimize_geometry(xyzin_path,run_dir=run_dir,coordinate_model=coordinate_model,
        backend=backend,settings=settings,evaluation_service=service,allow_native_sycart=False,
        initial_hessian=initial_hessian,initial_hessian_source=initial_hessian_source)
    value=float(evaluate_gic_values(definition,coordinates_angstrom=result.final_coordinates_angstrom)[promoted_index])
    if abs(value-target_value)>constraint_tolerance:
        raise RuntimeError('final relaxed geometry violates the fixed DVR coordinate')
    payload=optimizer_result_to_json(result)
    payload['fixed_DVR_coordinate']=dict(point_id=str(point_id),value=value,target=target_value,
        error=abs(value-target_value),owner='SMITH ESALC-I / LINK',
        acquisition_budget=acquisition_budget.data)
    Path(run_dir,'DVR_point_result.json').write_text(json.dumps(payload,indent=2))
    return result
