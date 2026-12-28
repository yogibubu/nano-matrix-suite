"""A completed prefix plus an exact tail must recover the coherent action."""
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csc_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from ranked_fixed_partner_operator import covered_ranked_action, ranked_row
from sample_fixed_column_tail import remaining_targets, stratified_draws


def test_mirrored_prefix_and_tail_preserve_complex_amplitudes():
    states=np.array([[0],[1],[2],[3],[4]])
    source=np.array([1,4,0,3])
    targets=np.array([0,1,2,3])  # one source does not occur in the bra union
    rng=np.random.default_rng(54)
    k=np.zeros(len(states),complex)
    k[source]=rng.normal(size=len(source))+1j*rng.normal(size=len(source))
    mat=rng.normal(size=(5,5))+1j*rng.normal(size=(5,5))
    mat+=mat.conj().T
    sparse=(csc_matrix(mat),)
    p=np.full(len(states),-1);p[source]=np.arange(len(source))
    active=np.isin(np.arange(len(states)),targets)
    for first in (1,2,3):
        v=covered_ranked_action(sparse,k,source[:first],targets)[:,0]
        for i in source[first:]:
            j,_=remaining_targets(i,targets,states,states.sum(1),np.empty(0,np.uint64),
                                  np.ones(1,bool),p,active,first)
            v[j]+=k[i]*ranked_row(sparse,i,j)[:,0]
        np.testing.assert_allclose(v[targets],(mat@k)[targets])
    sample=stratified_draws(source,k,1,2,6,71)
    assert len(sample)==2 and sum(len(ids) for ids,_ in sample)==12
    assert all(np.all(p[ids]>=1) and np.all(prob>0) for ids,prob in sample)


def test_exact_audited_control_rearranges_but_does_not_change_selected_operator():
    from scipy.sparse import coo_matrix
    from diagnose_fixed_column_partners import linear_rectangle
    from ranked_fixed_partner_operator import audited_wave_operators, ranked_fixed_operators
    states=np.array([[0,0],[1,0],[0,1],[2,0]])
    external=np.array([[1,1],[0,2]])
    first=np.array([[2.,3.],[1.,-2.],[.5,.4]])
    terms=dict(external=external,cols=np.array([0,0,1]),rows=np.array([0,3,0]),
               wave=np.array([.1+.02j,-.4j,.22]),norm=np.array([.06,.23,-.02j]))
    ranking={'external_occupations':external[[1,0]]}
    a=coo_matrix((terms['wave'],(terms['cols'],terms['rows'])),shape=(2,4)).tocsr()
    before=[d@a+(d@a).getH() for d in linear_rectangle(states,external,first)]
    change,n=ranked_fixed_operators(states,first,terms,ranking,1)
    after=audited_wave_operators(states,first,terms,ranking,1)
    assert n==1
    for b,c,y in zip(before,change,after):
        np.testing.assert_allclose((b+c).toarray(),y.toarray(),atol=2e-15)
