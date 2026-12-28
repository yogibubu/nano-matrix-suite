from pathlib import Path
import sys
from math import comb
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from benchmark_harmonic_statistical_density import harmonic_counts,exact_shells


def test_unbounded_two_mode_counts_match_integer_enumeration():
    actual=harmonic_counts(np.array([2,3]),24)
    expected=np.zeros(25)
    for a in range(13):
        for b in range(9):
            if 2*a+3*b<=24:expected[2*a+3*b]+=1
    np.testing.assert_array_equal(actual,expected)


def test_degenerate_modes_and_lattice_refinement():
    actual=harmonic_counts(np.array([1,1,1]),10)
    np.testing.assert_array_equal(actual,[comb(n+2,2) for n in range(11)])
    a=exact_shells(np.array([2.,3.]),[6.,12.,18.],0.,1.)
    b=exact_shells(np.array([2.,3.]),[6.,12.,18.],0.,.5)
    np.testing.assert_array_equal(a,b)


def test_independent_pilot_control_recovers_linear_correlated_signal():
    from benchmark_harmonic_statistical_density import optimized_control
    pilot=np.array([[1.,3.],[2.,3.],[4.,3.]])
    measured=np.array([[2.,5.],[7.,5.]])
    y,c=optimized_control(measured,2*measured+4,pilot,2*pilot+4,np.array([3.,3.]))
    np.testing.assert_allclose(c,[2.,0.])
    np.testing.assert_allclose(y[:,0],10.)
    np.testing.assert_allclose(y[:,1],14.)


def test_weighted_shell_counts_include_endpoints_and_duplicate_energies():
    from benchmark_harmonic_statistical_density import weighted_shell_counts
    energies=np.array([5.,1.,3.,3.,9.]);weights=np.array([2.,4.,1.,7.,8.])
    centers=np.array([[3.,5.],[1.,20.]])
    counts=weighted_shell_counts(energies,weights,centers,np.array([4.,0.]))
    np.testing.assert_allclose(counts,[[14.,2.],[12.,0.]])
