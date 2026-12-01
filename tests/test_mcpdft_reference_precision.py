"""Energy convergence must not stand in for force precision."""
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_pyscf import reference_precision as owner


def reference():
    xyz=np.array([[0.,0.,0.],[0.,0.,1.]])
    return SimpleNamespace(mol=SimpleNamespace(atom_coords=lambda:xyz.copy(),spin=1,groupname='C1'),
                           ncas=1,nelecas=(1,0))


def test_two_stationary_references_and_both_endpoint_forces_are_required(monkeypatch):
    calls=[]
    monkeypatch.setattr(owner,'_optimize_reference',
        lambda mc,tol,cycles,**kw: calls.append((tol,kw['energy_limit']))
        or dict(converged=True,orbital_gradient_norm=tol/20))
    gradients=[np.zeros((2,2,3)),np.full((2,2,3),2e-4),np.full((2,2,3),2e-4+1e-8)]
    monkeypatch.setattr(owner,'_endpoint_jets',lambda mc:(np.array([-1.,-.9]),gradients.pop(0),dict(converged=True)))
    _,_,proof=owner.force_qualified_endpoints(reference())
    assert len(calls)==3 and calls[-1][1]<calls[0][1]
    assert proof['qualified'] and proof['new_geometries']==0
    assert proof['stages'][1]['endpoint_force_change_hartree_per_bohr']==2e-4
    assert proof['stages'][2]['endpoint_force_change_hartree_per_bohr']<1e-6
    owner.verify_reference_force_precision(proof)
    proof['stages'][-1]['endpoint_force_change_hartree_per_bohr']=2e-4
    with pytest.raises(ValueError,match='precision requirements'):
        owner.verify_reference_force_precision(proof)


def test_force_instability_is_not_promoted(monkeypatch):
    monkeypatch.setattr(owner,'_optimize_reference',lambda *args,**kw:dict(converged=True,orbital_gradient_norm=1e-8))
    values=iter((0.,2e-4,-2e-4))
    monkeypatch.setattr(owner,'_endpoint_jets',lambda mc:(np.zeros(2),np.full((2,2,3),next(values)),{}))
    with pytest.raises(RuntimeError,match='not stable'):
        owner.force_qualified_endpoints(reference())


def test_stable_forces_alone_do_not_qualify_loose_orbitals(monkeypatch):
    norms=iter((5e-6,5e-7,1e-7))
    monkeypatch.setattr(owner,'_optimize_reference',
        lambda *args,**kw:dict(converged=True,orbital_gradient_norm=next(norms)))
    monkeypatch.setattr(owner,'_endpoint_jets',lambda mc:(np.zeros(2),np.zeros((2,2,3)),{}))
    _,_,proof=owner.force_qualified_endpoints(reference())
    assert len(proof['stages'])==3


def test_changed_geometry_is_rejected(monkeypatch):
    mc=reference()
    monkeypatch.setattr(owner,'_optimize_reference',lambda *args,**kw:dict(converged=True,orbital_gradient_norm=1e-8))
    def changed(reference):
        reference.mol.atom_coords=lambda:np.ones((2,3))
        return np.zeros(2),np.zeros((2,2,3)),{}
    monkeypatch.setattr(owner,'_endpoint_jets',changed)
    with pytest.raises(RuntimeError,match='changed the declared'):
        owner.force_qualified_endpoints(mc)


def test_native_convergence_flag_does_not_hide_nonstationary_orbitals():
    class Nonstationary:
        conv_tol=1e-7
        converged=True
        mo_coeff=np.eye(2)
        mo_energy=np.zeros(2)
        ci=np.ones((1,1))
        e_tot=-1.
        e_mcscf=-1.
        e_cas=-.5
        def kernel(self,**kwargs):
            np.testing.assert_array_equal(kwargs['mo_coeff'],self.mo_coeff)
        def get_grad(self,**kwargs):return np.array([1.2e-5])
        def newton(self):return self
        def compute_pdft_energy_(self):pass
    with pytest.raises(RuntimeError,match='orbital stationarity'):
        owner._optimize_reference(Nonstationary(),1e-6,10)
