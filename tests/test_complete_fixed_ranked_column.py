"""Check the streamed pair inventory and coherent Hermitian reconstruction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
import complete_fixed_ranked_column as m


def test_streaming_counts_each_allowed_pair_and_projects_both_directions():
    states=np.array([[0,0],[1,0],[0,1],[1,1],[4,0],[0,5],[2,0]])
    targets=np.array([0,1,2,4,5,6])
    sources=np.array([4,1,3,6])
    rng=np.random.default_rng(12)
    matrix=rng.normal(size=(len(states),len(states)))+1j*rng.normal(size=(len(states),len(states)))
    matrix=matrix+matrix.conj().T
    ket=np.zeros(len(states),complex)
    ket[sources]=rng.normal(size=len(sources))+1j*rng.normal(size=len(sources))
    priority=np.full(len(states),-1)
    priority[sources]=np.arange(len(sources))
    is_target=np.isin(np.arange(len(states)),targets)
    labels=np.array([0,1,1,0,0,1,0],np.uint64)
    allowed=np.array([False,True])
    screen=states.sum(1),labels,allowed,priority,is_target
    used=set()
    expected=np.zeros(len(states),complex)
    for i in sources:
        for j in targets:
            delta=int(np.abs(states[i]-states[j]).sum())
            if delta>(7 if delta%2 else 4) or (delta!=1 and not allowed[labels[i]^labels[j]]):
                continue
            used.add(tuple(sorted((i,j))))
            expected[j]+=matrix[j,i]*ket[i]

    lookup={tuple(n):i for i,n in enumerate(states)}
    def orders(provider,initial,final,degrees):
        vals=np.array([matrix[lookup[tuple(f)],lookup[tuple(n)]] for n,f in zip(initial,final)])
        out=np.zeros((len(vals),3,1),complex)
        out[:,0,0]=vals
        return out
    provider=type('Provider',(),{'components':1})()
    with ThreadPoolExecutor(2) as pool:
        a,n=m.contract_packet(0,2,sources,targets,states,screen,ket,provider,pool,evaluate_orders=orders)
        b,k=m.contract_packet(2,4,sources,targets,states,screen,ket,provider,pool,evaluate_orders=orders)
    assert n+k==len(used)
    np.testing.assert_allclose(a[:,1,0]+b[:,1,0],expected)
    np.testing.assert_allclose(a[:,0,0]+b[:,0,0],expected)
