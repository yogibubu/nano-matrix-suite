"""An exact old A2 pole must trigger fresh contractions, never clipping."""
from itertools import product
from types import SimpleNamespace
import numpy as np
import pytest
from refresh_pole_property_journal import affected_moment_keys
from even_projector_update import harmonic_dipoles


def occupations():
    return np.array(sorted((s for s in product(range(5),repeat=2) if sum(s)<=4),key=lambda s:(sum(s),s)),np.int64)


def test_affected_support_matches_independent_dense_products():
    states=occupations();lookup={tuple(s):i for i,s in enumerate(states)};n=int(np.count_nonzero(states.sum(1)<=3))
    pairs=np.array([[lookup[1,1],lookup[4,0]],[lookup[0,4],lookup[2,2]]]);first=np.array([[.2,0.],[.3,.5]])
    keys=set(affected_moment_keys(states,pairs,first,n));rng=np.random.default_rng(792)
    a=np.zeros((len(states),)*2,complex);norm=a.copy()
    for i,j in pairs:
        a[i,j]=rng.normal()+1j*rng.normal();a[j,i]=rng.normal()+1j*rng.normal()
        norm[i,j]=.5+.2j;norm[j,i]=.5-.2j
    expected=set()
    for sparse in harmonic_dipoles(states,first):
        d=sparse.toarray();part=d@a-.5*d@norm;delta=part+part.conj().T
        for i,j in zip(*np.nonzero(delta[:n,:n])):expected.add(min(i,j)*n+max(i,j))
    assert keys==expected


@pytest.mark.parametrize('reverse',[False,True])
def test_exact_pole_recontracts_only_affected_saved_rows(tmp_path,reverse):
    import refresh_even_property_journal as module
    states=occupations();lookup={tuple(s):i for i,s in enumerate(states)};n=int(np.count_nonzero(states.sum(1)<=3))
    pairs=np.array([[lookup[1,1],lookup[4,0]]]);first=np.array([[.1,.2],[.3,.4]])
    endpoints=np.column_stack(np.triu_indices(n));endpoints=endpoints[:,::-1] if reverse else endpoints
    rng=np.random.default_rng(288);old=rng.normal(size=(len(endpoints),3,len(first))).astype(complex)
    d=harmonic_dipoles(states,first);a=np.zeros((len(states),)*2);i,j=pairs[0];a[i,j]=.3;a[j,i]=-.5
    # Independent finite new reference differences stand in for a freshly
    # collected resonant operator; the old provider cannot be evaluated.
    correction=[]
    for dipole in d:
        part=dipole.toarray()@a;correction.append(part+part.T)
    calls=[]
    class Old:
        data=SimpleNamespace(omega=np.array([1000.,3000.]),tolerance=1e-8)
        def moments(self,*unused):raise AssertionError('Undefined old operator must not be evaluated')
    row_lookup={tuple(p):k for k,p in enumerate(endpoints)}
    class New:
        def moments(self,left,right):
            pp=[(lookup[tuple(a)],lookup[tuple(b)]) for a,b in zip(left,right)];calls.extend(pp)
            result=np.array([old[row_lookup[p]] for p in pp])
            for r,(i,j) in enumerate(pp):result[r,2]+=np.array([c[j,i] for c in correction])
            return result
    source=tmp_path/'source';source.mkdir();target=tmp_path/'target';path=source/'part_00000000.npz'
    np.savez_compressed(path,identity='old',pairs=endpoints,orders=old);original_bytes=path.read_bytes()
    report=module.refresh_even_property_journal(Old(),New(),states,pairs,first,source,target,'old','new',journal_state_count=n)
    assert report['kind']=='fresh-affected-rows-at-exact-even-poles' and report['verified']
    assert 0<len(calls)<len(endpoints) and report['fresh_pairs']==len(calls)
    with np.load(target/path.name) as z:
        expected=old.copy()
        for r,(i,j) in enumerate(endpoints):expected[r,2]+=np.array([c[j,i] for c in correction])
        np.testing.assert_array_equal(z['orders'],expected)
    assert path.read_bytes()==original_bytes
    # Repeating the same migration verifies and reuses the saved output.
    module.refresh_even_property_journal(Old(),New(),states,pairs,first,source,target,'old','new',journal_state_count=n)


def test_exact_quartic_resonance_matches_independent_reduced_operator(tmp_path):
    from itertools import permutations
    from matrix_trinity.reduced_resonant_transitions import PairReducedField,PairReducedProperty
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from refresh_even_property_journal import refresh_even_property_journal
    states=np.array([(0,0),(1,0),(0,1),(2,0),(3,0),(1,1),(4,0)],np.int64)
    lookup={tuple(s):i for i,s in enumerate(states)};n=len(states)
    support=[s for s in product(range(9),repeat=2) if sum(s)<=8]
    masks={s:set([s]) for s in support}
    # Explicit 1:3 resonance contacts in a sufficiently generous virtual box.
    for a in support:
        b=(a[0]+3,a[1]-1)
        if b in masks:masks[a].add(b);masks[b].add(a)
    masks={a:frozenset(b) for a,b in masks.items()};old_masks=masks.copy()
    old_masks[1,1]=frozenset([(1,1)]);old_masks[4,0]=frozenset([(4,0)])
    w=np.array([1000.,3000.]);f3=np.zeros((2,)*3);f4=np.zeros((2,)*4)
    for p in set(permutations((0,0,0,1))):f4[p]=.8
    first=np.array([[.1,.2]]);second=np.zeros((1,2,2));third=np.zeros((1,2,2,2))
    def field(mask):return PairReducedField(w,f3,f4,np.zeros_like(f3),np.zeros_like(f4),mask)
    before=NativeResonantProperty(field(old_masks),first,second,third)
    after=NativeResonantProperty(field(masks),first,second,third)
    independent=PairReducedProperty(field(masks),first,second,third)
    changed=np.array([[lookup[1,1],lookup[4,0]]]);endpoints=np.column_stack(np.triu_indices(n))
    expected=np.array([independent.moment(tuple(states[i]),tuple(states[j])) for i,j in endpoints])
    original=expected.copy();keys=affected_moment_keys(states,changed,first,n)
    affected=np.isin(endpoints[:,0]*n+endpoints[:,1],keys);original[affected,2]+=.123
    source=tmp_path/'source';source.mkdir();path=source/'part_00000000.npz'
    np.savez_compressed(path,identity='old',pairs=endpoints,orders=original)
    report=refresh_even_property_journal(before,after,states,changed,first,source,tmp_path/'new','old','new')
    assert report['kind']=='fresh-affected-rows-at-exact-even-poles'
    with np.load(tmp_path/'new'/path.name) as z:
        np.testing.assert_allclose(z['orders'],expected,atol=2e-11,rtol=2e-11)
