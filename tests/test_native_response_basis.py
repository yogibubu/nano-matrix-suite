import numpy as np
from matrix_architect.native_response_basis import select_native_local_jet_columns

class PolynomialProbe:
    powers=[(3,0),(0,3),(2,1),(1,2),(4,0),(0,4),(3,1),(2,2),(1,3),(3,0)]
    terms=[((0,)*a+(1,)*b,()) for a,b in powers]
    def evaluate(self,q):
        x,y=np.asarray(q);e=[];g=[]
        for a,b in self.powers:
            e.append(x**a*y**b)
            g.append([a*x**(a-1)*y**b if a else 0.,b*x**a*y**(b-1) if b else 0.])
        return np.array(e),np.array(g).T,None

def test_model_only_jet_selection_retains_range_and_rejects_duplicate():
    r=select_native_local_jet_columns(PolynomialProbe(),lambda q:q,np.eye(2),directions=12,return_control_design=True,rank_tolerance=1e-7)
    assert len(r['columns'])==9
    assert r['model_only'] and not r['QM_values_consumed']
    a=r['control_design'];chosen=a[:,r['columns']]
    np.testing.assert_allclose(chosen@np.linalg.lstsq(chosen,a,rcond=1e-10)[0],a,atol=1e-10)


def test_observed_compression_preserves_native_span_and_prioritizes_lower_support():
    from matrix_architect.native_response_basis import select_observed_native_columns
    rng=np.random.default_rng(31);a=rng.normal(size=(24,3));design=np.c_[a,a[:,0]+2*a[:,1]]
    r=select_observed_native_columns(design,[(0,),(0,1),(0,1,2),(0,1,2,3)])
    assert r['columns']==[0,1,2]
    assert r['history'][-1]['retained_terms']==0
    assert r['requires_refit_and_validation'] and not r['targets_used']
    chosen=design[:,r['columns']]
    np.testing.assert_allclose(chosen@np.linalg.lstsq(chosen,design,rcond=1e-10)[0],design,atol=1e-12)
