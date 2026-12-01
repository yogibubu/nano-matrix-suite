import numpy as np
from matrix_trinity.hdc_polynomial import HDCPolynomialEnergy
from matrix_trinity.mixed_statistical import occupation_shells
from matrix_trinity.statistical_partition import matched_occupation_partition,matched_occupation_energies


def test_native_matched_path_energies_reproduce_native_partition():
    model=HDCPolynomialEnergy(100.,np.array([800.,1000.]),np.array([[-30.,-8.],[-8.,-20.]]))
    beta=np.array([.004,.006]);matched=matched_occupation_partition(model,inverse_temperatures=beta,max_total_quanta=2)
    states=np.array(list(occupation_shells(2,14)),int)
    E=matched_occupation_energies(model,states,matched)
    direct=np.log(np.exp(-E[:,None]*beta).sum(axis=0))
    np.testing.assert_allclose(direct,matched['log_partition'],atol=1e-10)
    low=states.sum(axis=1)<=2
    np.testing.assert_array_equal(E[low],model.energies(states[low]))
    assert np.all(E[~low]>model.zero_point_cm)


def test_matched_path_energies_remove_a_quartic_turnover_without_deleting_states():
    model=HDCPolynomialEnergy(0.,np.array([500.,700.]),np.array([[-150.,-20.],[-20.,-40.]]))
    states=np.array(list(occupation_shells(2,12)),int)
    assert np.any(model.energies(states)<0)
    matched=matched_occupation_partition(model,inverse_temperatures=np.array([.002]),max_total_quanta=2)
    E=matched_occupation_energies(model,states,matched)
    assert len(E)==len(states)
    assert np.all(E[states.sum(axis=1)>0]>0)
    # Native disjoint cones certify their positive ray gaps, not a new
    # cross-cone monotonicity theorem. Every pure-mode high ray increases.
    lookup={tuple(n):i for i,n in enumerate(states)}
    for mode in range(2):
        ray=[]
        for quantum in range(13):
            n=np.zeros(2,dtype=int);n[mode]=quantum
            ray.append(E[lookup[tuple(n)]])
        assert np.all(np.diff(ray)>0)
