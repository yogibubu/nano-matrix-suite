import numpy as np
import pytest
from scipy.linalg import cholesky,solve_triangular
from matrix_apoc.multiconfigurational_embedding import initial_orbitals,order_reference_transitions
from matrix_qm.multireference_embedding_workflow import prepare_native_embedding_inputs
from matrix_gaussian.multiconfigurational import read_native_cas_state


def test_projected_active_subspace_and_full_metric_are_preserved():
    rng=np.random.default_rng(42);a=rng.normal(size=(8,8));s=a@a.T+np.eye(8)
    canonical=solve_triangular(cholesky(s,lower=True).T,np.eye(8))
    active=canonical[:,[2,5]]@np.array([[1.3,.1],[0.,.8]])
    mo,report=initial_orbitals(s,canonical[:,:3],active,2)
    np.testing.assert_allclose(mo.T@s@mo,np.eye(8),atol=1e-12)
    singular=np.linalg.svd(canonical[:,[2,5]].T@s@mo[:,2:4],compute_uv=False)
    np.testing.assert_allclose(singular,1.,atol=1e-12)
    assert report['metric_orthonormality_residual']<1e-12


def test_qualified_vacuum_labels_are_recovered_before_matching():
    ref=dict(transitions=['root2','root3'])
    e=[-10.,-9.8,-9.9]
    result=dict(total_energies_hartree=e,excitation_energies_ev=dict(a=(e[2]-e[0])*27.211386245988,b=(e[1]-e[0])*27.211386245988))
    assert order_reference_transitions(ref,result,['a','b'])['transitions']==['root3','root2']


def test_input_preparation_preserves_geometry_basis_and_charges_and_rejects_rewrite(tmp_path):
    template=tmp_path/'source.gjf';body='H 0 0 0\nH 0 0 .7\n\n1 2 3 .1\n\nBASIS\n\n'
    template.write_text('#p TEST\n\ntitle\n\n0 1\n'+body)
    kwargs=dict(hf_route='#p HF/Gen',mc_route='#p CAS(2,2)/Gen',state_weights=[.5,.5],threads=8,hf_memory_gb=64,mc_memory_gb=256,link_substitutions={})
    hf,mc=prepare_native_embedding_inputs(template,tmp_path/'run',**kwargs)
    assert (hf/'gauin.gjf').read_text().split('\n0 1\n')[1]==body
    assert (mc/'gauin.gjf').read_text().split('\n0 1\n')[1].startswith(body.rstrip())
    kwargs['mc_route']='#p DIFFERENT'
    with pytest.raises(ValueError,match='cannot change'):prepare_native_embedding_inputs(template,tmp_path/'run',**kwargs)


def test_native_ci_reader_requires_complete_normalized_state(tmp_path):
    p=tmp_path/'state.dat';arrays=[np.eye(2).ravel(),np.zeros(4),np.zeros(16),np.zeros(6),np.eye(2).ravel()/np.sqrt(2),np.array([1.,2.])]
    values=np.concatenate(arrays)
    p.write_text('2 0 2 3 1 1 2\n-1 0 0 .3333333333333333 0\n'+' '.join(map(str,values)))
    assert read_native_cas_state(p)['ncas']==2
    p.write_text(p.read_text()+' 0')
    with pytest.raises(ValueError,match='complete finite'):read_native_cas_state(p)
