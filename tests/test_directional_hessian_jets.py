import itertools
import unittest
import numpy as np
from matrix_architect.directional_hessian_jets import assemble_directional_hessian_jets


class DirectionalJetTests(unittest.TestCase):
    def test_batched_polynomial_identity(self):
        n=4;rng=np.random.default_rng(17)
        f3=np.zeros((n,)*3+(2,));f4=np.zeros((n,)*4+(2,))
        for tensor,degree in ((f3,3),(f4,4)):
            for ids in itertools.combinations_with_replacement(range(n),degree):
                value=rng.normal(size=2)
                for p in set(itertools.permutations(ids)):tensor[p]=value
        h0=np.zeros((n,n,2))
        def h(q):return h0+np.einsum('ijkc,k->ijc',f3,q)+.5*np.einsum('ijklc,k,l->ijc',f4,q,q)
        step=.13;axes=np.eye(n)*step;v=np.ones((1,n))
        a,b=assemble_directional_hessian_jets(h0,[h(q) for q in axes],[h(-q) for q in axes],
            [h(step*q) for q in v],[h(-step*q) for q in v],v,step,np.ones(n))
        np.testing.assert_allclose(a,f3,atol=1e-13)
        np.testing.assert_allclose(b,f4,atol=1e-13)

    def test_unresolved_four_distinct_rejected(self):
        h=np.zeros((4,4));axes=np.zeros((4,4,4));v=np.zeros((1,4))
        with self.assertRaisesRegex(ValueError,'does not resolve'):
            assemble_directional_hessian_jets(h,axes,axes,[h],[h],v,.1,np.ones(4))


if __name__=='__main__':unittest.main()
