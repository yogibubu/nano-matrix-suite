"""Virtual partner changes must preserve coherent retained-space projection."""
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from diagnose_fixed_column_partners import (
    linear_rectangle, partner_line_contributions, rate, shift_action, subset,
)


def test_fixed_catalog_partner_action_matches_explicit_extended_operator():
    states = np.array([[0,0],[1,0],[0,1],[2,0]])
    external = np.array([[1,1],[0,2]])
    first = np.array([[2.,3.],[1.,-2.],[.5,.4]])
    a = np.array([[0,0,.2,.4j],[.3,.1j,0,0]],complex)
    d = linear_rectangle(states,external,first)
    expected_d = np.zeros((3,4,2))
    expected_d[:,1,0]=first[:,1]/np.sqrt(2)
    expected_d[:,2,0]=first[:,0]/np.sqrt(2)
    expected_d[:,2,1]=first[:,1]
    rng=np.random.default_rng(2)
    ket=rng.normal(size=4)+1j*rng.normal(size=4)
    bra=rng.normal(size=4)+1j*rng.normal(size=4)
    expected=np.column_stack([(v@a+(v@a).conj().T)@ket for v in expected_d])
    np.testing.assert_allclose(shift_action(csr_matrix(a),d,ket),expected)
    pieces=partner_line_contributions(csr_matrix(a),d,bra,ket)
    np.testing.assert_allclose(pieces.sum(0),bra.conj()@expected)
    scaled=rate(np.array([100.,200.]),np.ones((2,6)))
    np.testing.assert_allclose(scaled[1],8*scaled[0])
    ids,norm=subset(np.array([0.,.8,0.,.6]),0.)
    np.testing.assert_array_equal(ids,[1,3])
    np.testing.assert_allclose(norm,1.)


def test_ranked_line_bound_contains_coherent_rates_and_resolves_collinear_case():
    from qualify_ranked_column_control import rate_interval
    rng = np.random.default_rng(125)

    def norm(v):
        return float(np.vdot(v,v).real)

    for _ in range(100):
        a,d,t = (rng.normal(size=3)+1j*rng.normal(size=3) for _ in range(3))
        lo,hi = rate_interval(norm(a+d),norm(a),d,t)
        assert lo-1e-12 <= norm(a+d-t) <= hi+1e-12
    a = np.array([1.,0.,0.])
    d = np.array([-.999,0.,0.])
    t = np.array([.002,0.,0.])
    np.testing.assert_allclose(rate_interval(norm(a+d),norm(a),d,t),norm(a+d-t),atol=1e-10)
