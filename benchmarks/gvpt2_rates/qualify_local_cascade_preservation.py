"""Qualify exact finite-graph preservation before high-energy extrapolation.

If every parent of every retained assigned root is below every local onset,
all diagonal energies, complete block eigenvectors and bare moment envelopes
are unchanged. Consequently all coherent rates and cascade observables on
that fixed graph are unchanged, without repeating moment acquisition.
This qualification says nothing about the activated extrapolation domain.
"""
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from continued_operators import read_continuation,energies,envelope


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--continuation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--compute-host',required=True);a=p.parse_args()
    if platform.node()!=a.compute_host:raise RuntimeError('unqualified compute host')
    start=time.perf_counter();source=json.loads((a.directory/'polyads.json').read_text())['result']
    states=np.asarray(source['states']);e=np.asarray(source['energies_cm']);blocks=source['blocks']
    with np.load(a.continuation) as z:L=z['linear_cm'];X=z['quadratic_cm']
    continuation=read_continuation(a.continuation,L,X)
    if len(continuation)!=4:raise ValueError('local continuation required')
    with np.load(a.directory/'resolved_graph.npz') as z:graph_states=z['states'];graph_e=z['energies_cm']
    lookup={tuple(s):i for i,s in enumerate(states)};graph_ix=np.array([lookup[tuple(s)] for s in graph_states])
    np.testing.assert_allclose(e[graph_ix],graph_e,rtol=0,atol=1e-9)
    parent=np.zeros(len(states),bool);parent[graph_ix]=True
    for block in blocks:
        ix=np.asarray(block['indices'],int)
        if parent[ix].any():parent[ix]=True
    active=np.any(states>continuation[2],axis=1)
    if np.any(active&parent):raise ArithmeticError('some retained parent operators change; full rate reprojection required')
    raw=states[parent]@L+np.einsum('bi,ij,bj->b',states[parent],X,states[parent],optimize=True)
    predicted=energies(states[parent],L,X,continuation)
    error=float(np.max(abs(raw-predicted)))
    if error>1e-8:raise ArithmeticError('retained diagonal changed')
    np.testing.assert_array_equal(envelope(states[parent],states[parent],*continuation),np.ones(parent.sum()))
    previous=json.loads((a.directory/'report.json').read_text())
    held=[r for r in previous['comparisons'] if r['preparation_window_cm'][0]>14000 and r['model']=='M+E']
    a.output.mkdir(parents=True,exist_ok=True)
    report=dict(host=platform.node(),seconds=time.perf_counter()-start,graph_roots=len(graph_states),full_parent_support=len(states),
        retained_parent_support=int(parent.sum()),active_parents_in_retained_support=int((active&parent).sum()),
        active_parents_outside_retained_support=int((active&~parent).sum()),maximum_diagonal_roundoff_cm=error,
        offdiagonal_and_moment_envelopes_exactly_one=True,all_original_graph_rates_preserved=True,
        inherited_held_out_observables=held,
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (a.continuation,a.directory/'polyads.json',a.directory/'report.json',Path(__file__))},
        scope='Exact preservation of the fixed 9550-root reference and its original preparation, not validation of regularized high-occupation rates. No rate acquisition or new dynamics calculation was needed.')
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
