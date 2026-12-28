"""The compact owner preserves p/q ordering with repeated coordinate indices."""
import numpy as np
from matrix_pdvci.algebraic import BosonPolynomial,coordinate_polynomial
from matrix_pdvci.boson_native import compact_coordinate_terms


def test_repeated_mode_kinetic_words_match_the_general_ordered_algebra():
    rng=np.random.default_rng(914);terms=[];reference=BosonPolynomial.zero(3)
    for _ in range(64):
        i,j,k=map(int,rng.integers(0,3,3));coefficient=float(rng.normal())
        word=((i,'p'),(j,'q'),(k,'q'),(i,'p'));terms.append((coefficient,word))
        product=BosonPolynomial.identity(3)
        for mode,tokens in word:product=product@coordinate_polynomial(3,mode,tokens)
        reference=reference+coefficient*product
    compact=compact_coordinate_terms(3,terms)
    assert compact is not None
    for key in set(reference.coefficients)|set(compact):
        np.testing.assert_allclose(compact.get(key,0),reference.coefficients.get(key,0),atol=2e-12)
