"""Controlled solver comparison on 3--5 modes with a near-Fermi pair.

Reports solver+property times after common integral/matrix setup, tracked
allocation peaks (not total RSS), and exact finite-basis errors. No QM jobs.
"""
from pathlib import Path
from itertools import product
import argparse, json, time, tracemalloc, platform
import numpy as np
import scipy
import quimb
import quimb.tensor as qtn
from compare_contracted import model
from matrix_pdvci.basis import harmonic_mode
from matrix_pdvci.operators import ProductOperator, ProductTerm
from matrix_pdvci.selection import DressedSelectionSettings, solve_dressed_selected_vci, dressed_transition_matrix


def problem(n, mixed):
    h, props, _ = model(mixed)
    modes=list(h.modes)
    # 2*713 ~ 1427: the q0^2 q2 term drives a near-Fermi resonance.
    terms=list(h.terms)+[ProductTerm(35.,((0,'q2'),(2,'q1')))]
    for i in range(3,n):
        modes.append(harmonic_mode(1703.+i*119.,label=f'q{i}',active_size=4,virtual_size=4))
        terms += [ProductTerm(1.,((i,'h1d_cm'),)),ProductTerm(5.,((i,'q3'),)),
                  ProductTerm(2.,((i,'q4'),)),ProductTerm(8.,((i-1,'q1'),(i,'q1')))]
    modes=tuple(modes)
    return ProductOperator(modes,tuple(terms)),tuple(ProductOperator(modes,p.terms) for p in props),tuple(product(range(4),repeat=n))


def mpo_from_terms(h):
    total=None
    for term in h.terms:
        factors=dict(term.factors); arrays=[]
        for i,mode in enumerate(h.modes):
            a=np.asarray(mode.operators[factors.get(i,'identity')],dtype=complex)
            if i==0: a=a*term.coefficient
            arrays.append(a.reshape((1,4,4)) if i in (0,len(h.modes)-1) else a.reshape(1,1,4,4))
        part=qtn.MatrixProductOperator(arrays)
        total=part if total is None else total+part
    total.compress(cutoff=1e-13)
    return total


def measured(fun):
    # Warm the solver/JIT, then measure timing and allocation independently.
    fun()
    times=[]
    for _ in range(3):
        t=time.perf_counter(); result=fun(); times.append(time.perf_counter()-t)
    tracemalloc.start(); fun(); peak=tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return result,dict(seconds=float(np.median(times)),tracked_peak_bytes=peak,
                       timing_repeats=3,timing_allocation_tracking=False)


def run(n,mixed):
    h,props,states=problem(n,mixed); t=time.perf_counter()
    hs=h.sparse_matrix(states); _ps=[p.sparse_matrix(states) for p in props]
    setup=time.perf_counter()-t
    def full():
        local_h=h.sparse_matrix(states); local_ps=[p.sparse_matrix(states) for p in props]
        e,c=np.linalg.eigh(local_h.toarray()); e,c=e[:5],c[:,:5]
        return e,c,sum(abs(c.conj().T@p@c)**2 for p in local_ps)
    (e,c,ref),full_stats=measured(full)
    result=dict(modes=n,mixed_DVR=mixed,dimension=len(states),nnz=hs.nnz,
        sparse_matrix_bytes=hs.data.nbytes+hs.indices.nbytes+hs.indptr.nbytes,
        dense_matrix_bytes=16*len(states)**2,common_setup_seconds=setup,full=full_stats,solvers=[])
    def errors(en,st):
        return dict(energy_error_cm=float(max(abs(en-e))),strength_error=float(np.max(abs(st-ref))))
    initial=tuple(sorted(states,key=lambda s:sum(m.energies_cm[i] for m,i in zip(h.modes,s)))[:8])
    for threshold in (1e-2,1e-4):
        def selected():
            res=solve_dressed_selected_vci(h,states,initial,
                settings=DressedSelectionSettings(roots=5,maximum_iterations=24,promotion_batch=8,
                    energy_score_threshold_cm=threshold,wavefunction_weight_threshold=threshold*1e-3,
                    property_strength_threshold=threshold*1e-3),selection_properties=props)
            strength=sum(abs(dressed_transition_matrix(p,res))**2 for p in props)
            return res,strength
        (res,st),stats=measured(selected)
        result['solvers'].append(dict(method='PDVCI',threshold=threshold,selected=len(res.variational_indices),
            converged=res.converged,**stats,**errors(res.energies_cm,st)))
    mpo=mpo_from_terms(h)
    # This check is only part of the small benchmark, not the MPS solver.
    assert np.max(abs(mpo.to_dense()-hs.toarray()))<1e-8
    penalty=2*float(np.max(np.asarray(abs(hs).sum(axis=1))))
    for bond in (4,8):
        def dmrg_run():
            op=mpo_from_terms(h); local_ps=[p.sparse_matrix(states) for p in props]; vs=[]; es=[]
            for root in range(5):
                m=qtn.DMRG2(op,bond_dims=[bond],cutoffs=1e-13,
                    p0=qtn.MPS_rand_state(n,bond_dim=bond,phys_dim=4,seed=210+root))
                m.opts['local_eig_tol']=1e-11
                m.solve(tol=1e-9,max_sweeps=16,verbosity=0)
                v=np.asarray(m.state.to_dense()).ravel(); v/=np.linalg.norm(v)
                vs.append(v); es.append(float(np.vdot(v,hs@v).real))
                # Small benchmark only: projector conversion is explicitly timed.
                op=op+qtn.MatrixProductOperator.from_dense(penalty*np.outer(v,v.conj()),dims=[4]*n,cutoff=1e-13)
            order=np.argsort(es); en=np.asarray(es)[order]; vc=np.stack(vs,axis=1)[:,order]
            return en,vc,sum(abs(vc.conj().T@p@vc)**2 for p in local_ps)
        (en,vc,st),stats=measured(dmrg_run)
        result['solvers'].append(dict(method='MPS-DMRG',bond=bond,**stats,**errors(en,st),
            residual_cm=float(max(np.linalg.norm(hs@vc[:,i]-en[i]*vc[:,i]) for i in range(5)))))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--max-modes',type=int,default=4)
    parser.add_argument('--min-modes',type=int,default=3)
    args=parser.parse_args(); records=[]
    for n in range(args.min_modes,args.max_modes+1):
        for mixed in (False,True):
            record=run(n,mixed); records.append(record)
            print(json.dumps(record),flush=True)
            Path(__file__).with_name(f'scaling_accelerated_{args.min_modes}_{args.max_modes}.json').write_text(json.dumps(dict(
                python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                quimb=quimb.__version__,results=records),indent=2)+'\n')
