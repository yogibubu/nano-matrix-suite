"""Transverse HDC completion: weak limit, exact degeneracy and factorization."""
from itertools import permutations,product
import numpy as np
import pytest
from matrix_trinity import (
 TransitionStateField,solve_transition_state_normal_form,solve_transition_state_hdc,
 transition_state_channel_matrix,transition_state_hdc_operator,
)


def field(coupling=6.,omega=81.,scale=1.):
 cubic=np.zeros((3,)*3)
 for ids in set(permutations((1,1,2))):cubic[ids]=coupling*scale
 return TransitionStateField([-100.,40.,omega],cubic,np.zeros((3,)*4))


def test_pure_saddle_has_no_bounded_reactive_occupation():
 source=TransitionStateField([-10.],np.array([[[6.]]]),np.array([[[[24.]]]]),barrier_energy_cm=123.)
 nf=solve_transition_state_normal_form(source)
 for action in (-.2,0.,.3):
  result=solve_transition_state_hdc(nf,action,np.empty((1,0),int))
  np.testing.assert_allclose(result.energies_cm,transition_state_channel_matrix(nf,action,np.empty((1,0),int)).diagonal())
  assert not result.diagnostics['reactive_coordinate_is_bound']
 with pytest.raises(ValueError,match='alpha'):
  solve_transition_state_hdc(nf,0.,np.empty((1,0),int),alpha=0.)


def test_exact_degenerate_channels_remain_collective():
 nf=solve_transition_state_normal_form(field(omega=80.),resonance_window_cm=5.)
 basis=[[2,0],[0,1]];r=solve_transition_state_hdc(nf,0.,basis)
 np.testing.assert_allclose(r.energies_cm,np.linalg.eigvalsh(transition_state_channel_matrix(nf,0.,basis)),atol=1e-12)
 np.testing.assert_allclose(r.eigenvectors.conj().T@r.eigenvectors,np.eye(2),atol=1e-12)


def test_weak_coupling_limit_counts_retained_self_energy_once():
 errors=[]
 for epsilon in (.04,.02,.01):
  source=field(scale=epsilon)
  partial=solve_transition_state_normal_form(source,resonance_window_cm=5.)
  nonres=solve_transition_state_normal_form(source,resonance_window_cm=1e-8)
  result=solve_transition_state_hdc(partial,0.,[[2,0],[0,1]])
  reference=np.linalg.eigvalsh(transition_state_channel_matrix(nonres,0.,[[2,0],[0,1]]))
  errors.append(np.max(abs(result.energies_cm-reference)))
 assert errors[-1]<1e-6
 assert errors[0]/errors[1]>14 and errors[1]/errors[2]>14


def test_same_action_operator_adjoint_and_closure():
 result=solve_transition_state_hdc(solve_transition_state_normal_form(field(),resonance_window_cm=5.),.1,[[2,0],[0,1]])
 operator=np.array([[1.,2j],[3.,4.]])
 transformed=transition_state_hdc_operator(result,operator)
 np.testing.assert_allclose(transition_state_hdc_operator(result,operator.conj().T),transformed.conj().T,atol=1e-12)
 np.testing.assert_allclose(transformed.conj().T@transformed,transition_state_hdc_operator(result,operator.conj().T@operator),atol=1e-12)
 tensor=transition_state_hdc_operator(result,np.stack([operator,operator.conj().T],axis=-1))
 np.testing.assert_allclose(tensor[:,:,0],transformed,atol=1e-12)
 np.testing.assert_allclose(tensor[:,:,1],transformed.conj().T,atol=1e-12)


def test_noninteracting_bath_components_factorize_in_arbitrary_row_order():
 cubic=np.zeros((5,)*3)
 for ids,value in [((1,1,2),6.),((3,3,4),8.)]:
  for key in set(permutations(ids)):cubic[key]=value
 source=TransitionStateField([-100.,40.,81.,70.,141.],cubic,np.zeros((5,)*4))
 nf=solve_transition_state_normal_form(source,resonance_window_cm=5.)
 basis=[list(a+b) for a,b in product([(2,0),(0,1)],repeat=2)][::-1]
 result=solve_transition_state_hdc(nf,.2,basis)
 first=solve_transition_state_hdc(solve_transition_state_normal_form(field(),resonance_window_cm=5.),.2,[[2,0],[0,1]])
 c2=np.zeros((3,)*3)
 for key in set(permutations((1,1,2))):c2[key]=8.
 second=solve_transition_state_hdc(solve_transition_state_normal_form(TransitionStateField([-100.,70.,141.],c2,np.zeros((3,)*4)),resonance_window_cm=5.),.2,[[2,0],[0,1]])
 expected=np.sort((first.energies_cm[:,None]+second.energies_cm[None,:]-20.).ravel())
 np.testing.assert_allclose(result.energies_cm,expected,atol=1e-11)
 np.testing.assert_allclose(result.eigenvectors.conj().T@result.eigenvectors,np.eye(4),atol=1e-12)
 assert len(result.diagnostics['bath_components'])==2
 with pytest.raises(ValueError,match='Cartesian-product'):
  solve_transition_state_hdc(nf,0.,basis[:-1])


def test_hdc_rejects_combined_operator_without_order_provenance():
 from dataclasses import replace
 nf=replace(solve_transition_state_normal_form(field(),resonance_window_cm=5.),normal_cubic=None)
 with pytest.raises(ValueError,match='Z3/Z4'):
  solve_transition_state_hdc(nf,0.,[[2,0],[0,1]])


def test_hdc_native_workflow_and_transmission_gate():
 from pathlib import Path
 import json
 from matrix_trinity import run_transition_state_workflow
 path=Path(__file__).resolve().parents[1]/'examples/trinity/transition_state/hdc_fermi_channels.json'
 request=json.loads(path.read_text());result=run_transition_state_workflow(request)
 assert result['result']['hdc_channels']['diagnostics']['model_basis_size']==2
 request['transmission']={'energies_cm':[140.]}
 with pytest.raises(ValueError,match='not certified'):
  run_transition_state_workflow(request)
