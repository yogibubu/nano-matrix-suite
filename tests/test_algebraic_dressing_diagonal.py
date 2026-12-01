"""A complete cubic promotion leaves no residual diagonal or spurious edges."""
import pytest
from matrix_trinity.algebraic_local_x import _operator,_multiply
from matrix_trinity.algebraic_dressing import subtract_promoted_diagonal


def complete_cubic_commutator():
    q=_operator(1,'q',0);w=_multiply(q,_multiply(q,q))
    s={key:-value/(key[0][0]-key[1][0]) for key,value in w.items()}
    ws,sw=_multiply(w,s),_multiply(s,w)
    return {key:(ws.get(key,0)-sw.get(key,0))/2 for key in set(ws)|set(sw)}


def test_complete_promotion_cannot_add_offdiagonal_commutator_terms():
    commutator=complete_cubic_commutator()
    assert any(a!=b and abs(v)>1e-10 for (a,b),v in commutator.items())
    x={key:value for key,value in commutator.items() if key[0]==key[1]}
    assert subtract_promoted_diagonal(x,commutator,audit=commutator)=={}


def test_unpromoted_number_coefficient_is_preserved_and_inputs_unchanged():
    x={((1,),(1,)):-3.,((2,),(2,)):-2.}
    promoted={((1,),(1,)):-1.,((2,),(0,)):7.,((0,),(2,)):7.}
    assert subtract_promoted_diagonal(x,promoted)=={((1,),(1,)):-2.,((2,),(2,)):-2.}
    assert len(promoted)==3 and x[((1,),(1,))]==-3.


def test_inconsistent_reference_is_rejected():
    with pytest.raises(ValueError,match='saved X'):
        subtract_promoted_diagonal({((1,),(1,)):-3.},{},audit={((1,),(1,)):-2.})
