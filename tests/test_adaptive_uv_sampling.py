from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from adaptive_uv_sampling import pilot_scores
from compare_uv_conditional_polyads import stratified_draw


def test_pilot_allocates_to_rare_bright_class_without_removing_support():
    mass=np.array([.9,.1]);scores=pilot_scores(mass,[0,0,1,1],np.ones(4),[1,1,100,100])
    assert scores[1]>.7 and np.all(scores>0)
    np.testing.assert_allclose(scores.sum(),1.)


def test_adaptive_allocation_changes_work_but_preserves_target_mass():
    target=np.array([.1,.2,.3,.4]);proposal=np.array([.2,.4,.3/7,.4/7]);groups=np.array([[0],[0],[1],[1]])
    chosen,weight,labels=stratified_draw(target,proposal,groups,100,np.random.default_rng(17),np.array([.1,.9]))
    assert (labels==1).sum()>80
    observable=np.array([1.,1.,100.,100.])
    np.testing.assert_allclose(np.mean(weight*observable[chosen]),target@observable,rtol=1e-14)
