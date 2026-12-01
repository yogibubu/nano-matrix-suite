import numpy as np
from matrix_rovib.resolved_statistics import convolve_resolved_rotation,assemble_internal_counts
from matrix_rovib.statistical_convolution import convolve_discrete_measure


def test_preserving_J_reproduces_unsummed_original_state_measure():
    internal=assemble_internal_counts([0.,37.],[1.,2.],bin_width_cm=5.,maximum_energy_cm=100.,
        tail_anchor_energies_cm=[37.],tail_gaps_cm=[[23.,np.inf]],extra_spectra=[([0.,17.],[1.,.5])])
    e=np.array([0.,3.,4.,5.,9.,10.,11.,12.,13.]);j=np.array([0,1,1,1,2,2,2,2,2]);w=2*j+1.
    labels,counts=convolve_resolved_rotation(internal,5.,e,w,j)
    plain=convolve_discrete_measure(internal,5.,e,w,algorithm='positive_direct')
    np.testing.assert_allclose(counts.sum(axis=0),plain,atol=1e-13)
    np.testing.assert_array_equal(labels,[0,1,2])
