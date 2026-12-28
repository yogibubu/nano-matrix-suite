"""QM/QM state transactions and analytic capped derivative transport."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_link import QMBackendTerm, QMScanBackend, ResidentCappedSubtractiveSession
from matrix_link.qmqm_component import CappedQMComponent
from matrix_link.scan import PointEvaluationResult


class Quadratic:
    def __init__(self, scale):
        self.scale = scale
        self.accepted = None

    def evaluate(self, x, *, compute_hessian=False):
        y = np.asarray(x).ravel() * 1.8897261254578281
        return PointEvaluationResult(0, 0., energy_hartree=self.scale * (y @ y) / 2,
            gradient_hartree_per_bohr=self.scale * y,
            hessian_hartree_per_bohr2=self.scale * np.eye(y.size) if compute_hessian else None)

    def accept(self, result):
        self.accepted = result


def test_capped_hessian_gradient_and_accepted_not_last_trial():
    x = np.array([[0., .1, .2], [1.5, -.2, .1]])
    calculators = [Quadratic(k) for k in (1., 3., 2.)]
    session = ResidentCappedSubtractiveSession(('C', 'C'), x, model_atom_indices=(0,),
        covalent_bonds=((0, 1),), low_real_calculator=calculators[0],
        high_model_calculator=calculators[1], low_model_calculator=calculators[2], link_atom_scale=.6)
    center = session.evaluate(x, compute_hessian=True)
    direction = np.arange(1., 7.); direction /= np.linalg.norm(direction)
    h = 1e-4
    plus = session.evaluate(x + h / 1.8897261254578281 * direction.reshape(2, 3))
    minus = session.evaluate(x - h / 1.8897261254578281 * direction.reshape(2, 3))
    np.testing.assert_allclose((plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr)/(2*h),
        center.hessian_hartree_per_bohr2 @ direction, atol=1e-10)
    assert (plus.energy_hartree-minus.energy_hartree)/(2*h) == pytest.approx(
        direction @ center.gradient_hartree_per_bohr, abs=1e-10)
    assert all(c.accepted is None for c in calculators)
    session.accept(center.component_results)
    assert all(c.accepted is r for c, r in zip(calculators, center.component_results))


def test_qmqm_rejects_wrong_coefficients_and_outer_root():
    low = QMScanBackend(name='matrix_gfn2')
    terms = tuple(QMBackendTerm(k, v, low) for k,v in zip(
        ('low_real', 'high_model', 'low_model'), (1., 1., -1.)))
    spec = QMScanBackend(name='capped_subtractive', composite_terms=terms,
        oniom_high_atoms=(0,), topology_bonds=((0, 1),))
    with pytest.raises(ValueError, match='coefficients'):
        replace(spec, composite_terms=(*terms[:2], replace(terms[2], coefficient=1.)))
    with pytest.raises(ValueError, match='separately'):
        replace(spec, electronic_state=1)


def test_external_root_recomputes_both_gradient_and_hessian(tmp_path):
    class External:
        spec = None
        def __init__(self): self.roots = []
        def evaluate(self, x, *, spec):
            self.roots.append(spec.electronic_state)
            assert 'hessian' in spec.properties
            return PointEvaluationResult(0, 0., energy_hartree=float(spec.electronic_state),
                gradient_hartree_per_bohr=np.full(3, spec.electronic_state),
                hessian_hartree_per_bohr2=np.eye(3)*spec.electronic_state)
    external = External()
    component = CappedQMComponent(QMScanBackend(name='gaussian', electronic_state=1), external, tmp_path)
    class Tracker:
        def follow(self, r):
            return replace(r, execution={'selected_electronic_state': 2})
    component.tracker = Tracker()
    r = component.evaluate(np.zeros((1,3)), compute_hessian=True)
    assert external.roots == [1,2]
    np.testing.assert_array_equal(r.gradient_hartree_per_bohr, [2.,2.,2.])
    np.testing.assert_array_equal(r.hessian_hartree_per_bohr2, 2*np.eye(3))
    assert r.execution['state_gradient_root_recalculated']


def test_native_apoc_selects_reordered_root_and_trials_do_not_advance(tmp_path, monkeypatch):
    import matrix_gfn2.stda as stda
    from matrix_apoc import ExcitedState, StateContinuityError
    x = np.zeros((1, 3))
    state = SimpleNamespace(coefficients=np.eye(2), overlap=np.eye(2))
    class Calc:
        chosen = []
        def evaluate(self, *args, **kwargs):
            return SimpleNamespace(orbital_state=state, gradient_hartree_per_bohr=np.zeros((1,3)), energy_hartree=-1.)
        def closed_shell_stda_hessian(self, s, *, excited, root, **kwargs):
            self.chosen.append(root)
            return SimpleNamespace(excitation_gradient_hartree_per_bohr=np.full((1,3), root+1),
                materialize=lambda **kw: np.eye(3)*(root+1))
    calc = Calc()
    import matrix_gfn2.response_reference as reference
    monkeypatch.setattr(reference, 'stationary_response_reference',
        lambda c,x: (c.evaluate(x), {'test_double': True}))
    # Two configurations yield orthogonal AO transition densities.
    excited = SimpleNamespace(converged=True, occupied_orbitals=np.array([0,1]),
        virtual_orbitals=np.array([1,0]), amplitudes=np.eye(2), excitation_energies_hartree=np.array([.1,.2]),
        selection=SimpleNamespace(shift_model='synthetic-state-following'),
        reference_model_id='synthetic-state-following', absolute_grimme_reference_compatible=False)
    monkeypatch.setattr(stda, 'grimme_xtb_stda', lambda *a, **k: excited)
    monkeypatch.setattr(stda, 'freeze_closed_shell_stda_selection', lambda s,e,**k: e)
    component = CappedQMComponent(QMScanBackend(name='matrix_gfn2', electronic_state=1),
        SimpleNamespace(_calculator=calc), tmp_path)
    component._cross_overlap = lambda a,b: np.eye(2)
    first = component.evaluate(x)
    assert component.reference is None
    component.accept(first)
    reference = component.reference
    excited.amplitudes = excited.amplitudes[::-1]
    trial = component.evaluate(x, compute_hessian=True)
    assert trial.execution['selected_electronic_state'] == 2
    assert calc.chosen[-1] == 1
    assert component.reference is reference
    assert trial.execution['state_assignment_overlap'] == pytest.approx(1.)
    component.accept(trial)
    assert component.reference[1].state_id == 2
    # An unrelated accepted character must be rejected, never silently energy-ranked.
    component.reference = (state, ExcitedState(1, np.eye(2)))
    with pytest.raises(StateContinuityError):
        component.evaluate(x)


def test_external_real_apoc_policy_and_transaction(tmp_path):
    class External:
        spec = None
        def __init__(self): self.count = 0; self.roots = []
        def evaluate(self, x, *, spec):
            self.roots.append(spec.electronic_state)
            vectors = np.eye(2) if x[0,0] == 0 else np.eye(2)[::-1]
            archive = tmp_path / f'manifold-{self.count}.npz'; self.count += 1
            np.savez(archive, state_ids=[1,2], excitation_energies_hartree=[.1,.2],
                vectors=vectors, representation=np.asarray('qmqm-test-orthonormal'))
            return PointEvaluationResult(0,0.,energy_hartree=-1.+.1*spec.electronic_state,
                gradient_hartree_per_bohr=np.full(3,spec.electronic_state),
                hessian_hartree_per_bohr2=np.eye(3)*spec.electronic_state,
                execution={'state_fingerprint_file':str(archive),'ground_energy_hartree':-1.})
    external = External()
    c = CappedQMComponent(QMScanBackend(name='gaussian',electronic_state=1),external,tmp_path)
    first = c.evaluate(np.zeros((1,3))); c.accept(first)
    ref = c.tracker._state_reference
    trial = c.evaluate(np.ones((1,3)),compute_hessian=True)
    assert trial.execution['selected_electronic_state'] == 2
    assert trial.energy_hartree == pytest.approx(-.8)
    assert c.tracker._state_reference is ref
    assert external.roots == [1,1,2]
    c.accept(trial)
    assert c.tracker._state_reference.state_id == 2


def test_invalid_component_does_not_partially_advance_session():
    class Component(Quadratic):
        def validate_accept(self, result):
            if self.scale == 2: raise ValueError('invalid accepted state')
    x=np.array([[0.,0.,0.],[1.,0.,0.]])
    calculators=[Component(k) for k in (1,2,3)]
    s=ResidentCappedSubtractiveSession(('H','H'),x,model_atom_indices=(0,),covalent_bonds=((0,1),),
        low_real_calculator=calculators[0],high_model_calculator=calculators[1],low_model_calculator=calculators[2])
    result=s.evaluate(x)
    with pytest.raises(ValueError,match='invalid accepted'):
        s.accept(result.component_results)
    assert all(c.accepted is None for c in calculators)


def test_missing_hessian_is_rejected():
    class Incomplete(Quadratic):
        def evaluate(self,x,**kwargs): return super().evaluate(x,compute_hessian=False)
    x=np.array([[0.,0.,0.],[1.,0.,0.]])
    s=ResidentCappedSubtractiveSession(('H','H'),x,model_atom_indices=(0,),covalent_bonds=((0,1),),
        low_real_calculator=Quadratic(1),high_model_calculator=Incomplete(2),low_model_calculator=Quadratic(3))
    with pytest.raises(RuntimeError,match='every QM/QM component'):
        s.evaluate(x,compute_hessian=True)


def test_optimizer_uses_analytic_composite_hessian_and_component_gap(monkeypatch):
    from matrix_link.optimizer import OptimizerEvaluation, _evaluate_final_cartesian_hessian, _electronic_state_gap_hartree
    import matrix_link.optimizer as optimizer
    low=QMScanBackend(name='matrix_gfn2',electronic_state=1)
    spec=QMScanBackend(name='capped_subtractive',oniom_high_atoms=(0,),topology_bonds=((0,1),),
        composite_terms=tuple(QMBackendTerm(k,v,low) for k,v in zip(
            ('low_real','high_model','low_model'),(1.,1.,-1.))))
    result=PointEvaluationResult(0,0.,energy_hartree=0.,gradient_hartree_per_bohr=np.zeros(6),
        hessian_hartree_per_bohr2=np.eye(6),execution={'component_states':[
            {'state_ids':[1,2],'selected_electronic_state':1,
             'excitation_energies_hartree':[.1,.1+gap]} for gap in (.1,.002,.03)]})
    current=OptimizerEvaluation(np.zeros(6),np.zeros((2,3)),result)
    class Service:
        backend=spec
        def evaluate(self,*args,**kwargs):
            assert kwargs['requested_properties'] == ('energy','gradient','hessian')
            return current
    def forbidden(*a,**kw): raise AssertionError('finite differences must not replace the analytic composite Hessian')
    monkeypatch.setattr(optimizer,'_finite_difference_final_cartesian_hessian',forbidden)
    assert _evaluate_final_cartesian_hessian(Service(),current,np.zeros(6),tag='final') is current
    assert _electronic_state_gap_hartree(current,spec) == pytest.approx(.002)


def test_gdv_hessian_route_requests_analytic_without_force_or_tight():
    from matrix_link.scan import _gaussian_route
    spec=QMScanBackend(name='gaussian',electronic_state=1,excited_states=6,
        route='#p B3LYP/6-31G(d) TDA=(NStates=6,Root=1) Force',
        properties=('energy','gradient','hessian'))
    route=_gaussian_route(spec)
    assert 'Freq=Analytic' in route
    assert 'Force' not in route and 'Tight' not in route
    assert 'B3LYP/6-31G(d)' in route and 'TDA=' in route
    assert 'Freq=(Analytic,HPModes)' in _gaussian_route(replace(spec,route=spec.route.replace('Force','Freq=(Analytic,HPModes)')))
    with pytest.raises(ValueError,match='analytic Hessian'):
        _gaussian_route(replace(spec,route=spec.route.replace('Force','Freq=Numer')))


def test_component_keeps_precise_derivative_job_energy(tmp_path):
    class External:
        spec=None
        def evaluate(self,x,*,spec):
            return PointEvaluationResult(0,0.,energy_hartree=-.812345678901,
                gradient_hartree_per_bohr=np.zeros(3))
    c=CappedQMComponent(QMScanBackend(name='gaussian',electronic_state=1),External(),tmp_path)
    class Tracker:
        def follow(self,r): return replace(r,energy_hartree=-.81234,execution={'selected_electronic_state':1})
    c.tracker=Tracker()
    r=c.evaluate(np.zeros((1,3)))
    assert r.energy_hartree == -.812345678901
    assert r.execution['state_energy_source'] == 'selected_root_derivative_job'


def test_component_response_convergence_preserves_explicit_choices():
    from matrix_link.scan import _gaussian_route_with_requested_excited_root as bind
    route=bind('#p B3LYP/6-31G(d) TDA',root=1,nstates=6,response_convergence_exponent=9)
    assert 'Conver=9' in route
    explicit=bind('#p B3LYP/6-31G(d) TDA=(Conver=7,Root=3)',root=2,nstates=8,response_convergence_exponent=9)
    assert 'Conver=7' in explicit and 'Conver=9' not in explicit
    assert 'Root=2' in explicit and 'NStates=8' in explicit


def test_response_grid_matches_main_and_respects_explicit_cphf():
    from matrix_link.qmqm_component import _matching_gaussian_response_grid as grid
    s=QMScanBackend(name='gaussian',route='#p B3LYP/6-31G(d) TDA')
    assert 'CPHF=(Grid=UltraFine)' in grid(s)
    assert 'Grid=FineGrid' in grid(replace(s,route=s.route+' Int=FineGrid'))
    assert 'Conver=8,Grid=UltraFine' in grid(replace(s,route=s.route+' CPHF=(Conver=8)'))
    explicit=replace(s,route=s.route+' CPHF=(Grid=Medium)')
    assert grid(explicit)==explicit.route
    no_equal=replace(s,route=s.route+' CPHF(Grid=Medium)')
    assert grid(no_equal)==no_equal.route
    assert 'Grid=FineGrid' in grid(replace(s,route=s.route+' Int(FineGrid)'))
    assert 'Grid=SG1Grid' in grid(replace(s,gaussian_accuracy_tier='coarse'))
    with pytest.raises(ValueError,match='explicit matching'):
        grid(replace(s,route=s.route+' Int=(Grid=99999)'))
