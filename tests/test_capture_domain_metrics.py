import numpy as np
from matrix_architect.partitioned_residual import ResidualJets,PartitionedResidualFit,residual_covariance


def jets(x):
    x=np.asarray(x,float)
    return ResidualJets(x,np.broadcast_to(np.eye(2),(len(x),2,2)),
        np.broadcast_to([.3,.7],(len(x),2)),np.zeros((len(x),2,2)))


def test_distinct_domain_metrics_preserve_energy_gradient_and_serialization():
    x=np.array([[-.4,.2],[.2,.8],[.7,-.1]])
    j=jets(x);y=np.c_[np.sin(x[:,0])+x[:,1]**2,np.cos(x[:,0]),2*x[:,1]]
    length=np.array([[.5,.8],[1.1,.4]])
    kernel=residual_covariance(j,j,length=length)
    assert np.linalg.eigvalsh(kernel).min()>-1e-12
    f=PartitionedResidualFit(j,y,length=length,noise=1e-6)
    query=jets([[.1,.3],[-.2,.4]])
    pred=f.predict(query)
    np.testing.assert_allclose(f.energy_values(query.descriptors,query.amplitudes),pred[:,0],atol=2e-12)
    h=1e-6
    for axis in range(2):
        step=np.eye(2)[axis]*h
        fd=(f.energy_values(query.descriptors+step,query.amplitudes)
            -f.energy_values(query.descriptors-step,query.amplitudes))/(2*h)
        np.testing.assert_allclose(fd,pred[:,axis+1],atol=2e-9)
    clone=PartitionedResidualFit.from_dict(f.to_dict())
    np.testing.assert_allclose(clone.predict(query),pred,atol=2e-12)
    bound=f.descriptor_slice_bound([1],[0.],amplitude_l1_bound=1.)
    line=jets(np.c_[np.linspace(-5,5,101),np.zeros(101)])
    assert np.max(abs(f.energy_values(line.descriptors,line.amplitudes)))<=bound


def test_repeated_metrics_equal_the_shared_metric():
    j=jets([[-.4,.2],[.2,.8],[.7,-.1]])
    common=residual_covariance(j,j,length=[.5,.8])
    split=residual_covariance(j,j,length=[[.5,.8],[.5,.8]])
    np.testing.assert_allclose(split,common,atol=2e-15)
