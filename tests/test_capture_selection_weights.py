import numpy as np
from matrix_architect.partitioned_residual import ResidualJets
from matrix_architect.capture_protocol import select_saved_capture_residual


def test_excluded_weights_and_targets_do_not_select_metric():
    x=np.linspace(-1,1,6)[:,None]
    jets=ResidualJets(x,np.ones((6,1,1)),np.ones((6,1)),np.zeros((6,1,1)))
    y=np.c_[np.sin(x[:,0]),np.cos(x[:,0])]
    settings=dict(length_groups=np.array([0]),initial_candidates=[[.7,1e-4]],
        log_bounds=np.log([[.3,1.5],[1e-6,.01]]),maximum_iterations=2)
    weights=np.linspace(.2,1.,6)
    first,report,_=select_saved_capture_residual(jets,y,np.zeros_like(y),np.array([5]),
        observation_weights=weights,**settings)
    changed=y.copy();changed[5]=[1e6,-1e6]
    weights[5]=1e10
    second,other,_=select_saved_capture_residual(jets,changed,np.zeros_like(y),np.array([5]),
        observation_weights=weights,**settings)
    np.testing.assert_array_equal(first.coefficients,second.coefficients)
    assert report['parameters']==other['parameters']
    assert report['conditional_configuration_exclusion_objective']==other['conditional_configuration_exclusion_objective']
