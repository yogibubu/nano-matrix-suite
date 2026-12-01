"""Checkpoint safety of the local-torsion rate recalculation driver."""
import importlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.fixture
def driver(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
    module=importlib.import_module('recalculate_ethane_local_torsion_rates')
    monkeypatch.setattr(module,'OUT',tmp_path)
    return module


def channels():
    return dict(A=np.array([200.,220.]),B=np.array([50.,55.]),C=np.array([1.,1.]),
        values=np.array([[0.,10.],[20.,30.]]),R0=0.,states=np.array([[0],[1]]))


def test_wagner_completed_checkpoint_is_reused_without_overwriting(driver,monkeypatch):
    calls=[];energy=np.array([0.,100.,200.]);saddle=np.zeros((2,3))
    def run(*args,**kwargs):
        calls.append(1);folder=driver.OUT/'author_wagner'
        np.save(folder/'wagner.npy',np.full((2,3),.4))
        np.save(folder/'wagner_done.npy',np.ones(2,bool))
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(driver.subprocess,'run',run)
    first=driver.wagner(channels(),energy,saddle)
    second=driver.wagner(channels(),energy,np.ones_like(saddle))
    np.testing.assert_array_equal(first,second);assert len(calls)==1
    different=channels();different['A'][0]+=1
    with pytest.raises(ValueError,match='different channel inputs'):
        driver.wagner(different,energy,saddle)


def test_wagner_partial_checkpoint_preserves_finished_rows(driver,monkeypatch):
    folder=driver.OUT/'author_wagner';folder.mkdir()
    d=channels();energy=np.array([0.,100.,200.]);saddle=np.zeros((2,3))
    np.savez(folder/'wagner_request.npz',A=d['A'],B=d['B'],C=d['C'],E=energy,
        left=d['values'][0],right=d['values'][-1],R0=d['R0'])
    saved=np.array([[.2,.3,.4],[0.,0.,0.]])
    np.save(folder/'wagner.npy',saved);np.save(folder/'wagner_done.npy',[True,False])
    def run(*args,**kwargs):
        np.testing.assert_array_equal(np.load(folder/'wagner.npy'),saved)
        np.testing.assert_array_equal(np.load(folder/'wagner_done.npy'),[True,False])
        np.save(folder/'wagner_done.npy',[True,True]);return SimpleNamespace(returncode=0)
    monkeypatch.setattr(driver.subprocess,'run',run)
    np.testing.assert_array_equal(driver.wagner(d,energy,saddle),saved)


def test_wagner_failure_keeps_checkpoint_and_does_not_substitute(driver,monkeypatch):
    monkeypatch.setattr(driver.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=1))
    with pytest.raises(ValueError,match='checkpoint preserved'):
        driver.wagner(channels(),np.array([0.,100.,200.]),np.zeros((2,3)))
    assert (driver.OUT/'author_wagner/wagner_request.npz').exists()
