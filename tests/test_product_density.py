import itertools
import numpy as np
import pytest
from matrix_pdvci.product_density import reduced_product_factor


def test_product_density_keeps_coherences_complex_phases_and_original_norm():
    rng=np.random.default_rng(8204)
    full=np.array(list(itertools.product(range(2),range(3),range(2))))
    rows=full[np.arange(len(full))%3!=1]
    c=rng.normal(size=len(rows))+1j*rng.normal(size=len(rows))
    factor=reduced_product_factor(rows,c,(2,3,2),(1,0))
    overlap=rng.normal(size=(4,6))
    direct=np.zeros(4)
    for external in range(2):
        amplitude=np.zeros(4,dtype=complex)
        for row,value in zip(rows,c):
            if row[2]==external: amplitude+=overlap[:,row[1]*2+row[0]]*value
        direct+=abs(amplitude)**2
    np.testing.assert_allclose(np.sum(abs(factor@overlap.T)**2,axis=0),direct,atol=1e-12)
    assert np.sum(abs(factor)**2)==pytest.approx(np.sum(abs(c)**2))
    assert reduced_product_factor(rows,c,(2,3,2),()).shape==(len(rows),1)
    assert reduced_product_factor(rows,c,(2,3,2),(0,1,2)).shape==(1,12)
    with pytest.raises(MemoryError): reduced_product_factor(rows,c,(2,3,2),(1,),maximum_workspace_bytes=1)
    with pytest.raises(ValueError): reduced_product_factor(rows,c,(2,3,2),(1,1))
