"""Numerical bookkeeping used by the scoped H2CO rate qualification."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from qualify_complete_h2co_rates import corrected_rates, rigid_rotor_tail_bound


def test_statistical_replacement_identity_and_zpe_once():
    old=np.array([1.,2.]);q=np.array([-20.,-10.]);rot=np.array([.2,.3])
    rates,factor=corrected_rates(old,q,q,rot,rot)
    np.testing.assert_array_equal(rates,old)
    np.testing.assert_array_equal(factor,np.ones(2))
    beta=np.array([.01,.02]);delta=50.
    rates,_=corrected_rates(old,q,q-beta*delta,rot,rot)
    np.testing.assert_allclose(rates,old*np.exp(beta*delta))


def test_rotational_symmetry_is_counted_once():
    rate,factor=corrected_rates([1.],[0.],[0.],[np.log(2.)],[0.])
    np.testing.assert_allclose(rate,[2.])
    np.testing.assert_allclose(factor,[2.])


@pytest.mark.parametrize('bad',[[np.nan],[np.inf],[1.,2.]])
def test_reject_mismatched_or_nonfinite_partition(bad):
    with pytest.raises(ValueError):corrected_rates([1.],[0.],bad,[0.],[0.])


def test_infinite_J_tail_is_a_true_upper_bound():
    beta=np.array([.001,.003,.01]);C=1.2;sigma=2
    for J in [40,100,180]:
        js=np.arange(J+1,5000)
        explicit=np.sum((2*js[None,:]+1)**2/sigma*
            np.exp(-beta[:,None]*C*js[None,:]*(js[None,:]+1)),axis=1)
        upper=rigid_rotor_tail_bound(J,C,beta,sigma)
        assert np.all(upper>=explicit*(1-1e-13))
        assert np.all(upper<=2*explicit+1e-300)


def test_rotor_tail_rejects_non_decreasing_envelope():
    with pytest.raises(ValueError):rigid_rotor_tail_bound(0,1.,np.array([.001]),1)
