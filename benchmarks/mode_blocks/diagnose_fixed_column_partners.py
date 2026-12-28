"""Fixed-catalog dipole sensitivity to audited external projectors.

The reference Hamiltonian, its eigenvectors and all transition frequencies are
frozen, including the separate cold remainder. For audited R -> Q wave entries, switch W2 to the internal convention
and add its corresponding normalization term. The exact change on R is
D1_RQ (-W2_QR - N_QR/2) + adjoint. Q is only an index for intermediate
contractions: no new eigenstates or Hamiltonian elements are constructed.
Absolute rates are compared on explicitly evaluated reference controls only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
import inspect
import json
from pathlib import Path
import socket
from time import monotonic

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from compare_saved_polyad_lines import endpoint_block
from exact_property_selection import ExactPropertySelection
from extend_cached_cascade import native_pair_batches
from prepare_cascade_case import load_field
from requalify_cascade import atomic, result_from_reference, save, sha
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty, _field_value
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


@njit(nogil=True)
def norms(roots, external, data, memo):
    result = np.empty(len(roots), np.complex128)
    for k in range(len(roots)):
        n = roots[k]
        result[k] = _field_value(13,n,external[k]-n,data,np.zeros(1,np.int64),10**9,memo)
    return result


def linear_rectangle(states, external, first):
    index = {tuple(n):i for i,n in enumerate(states)}
    modes = np.flatnonzero(np.any(first != 0,axis=0))
    rows, cols, weights, active = [], [], [], []
    for j,n in enumerate(external):
        m = n.copy()
        for mode in modes:
            for step in (-1,1):
                m[mode] += step
                i = index.get(tuple(m))
                if i is not None:
                    rows.append(i)
                    cols.append(j)
                    active.append(mode)
                    weights.append(np.sqrt(max(m[mode],n[mode])/2.))
                m[mode] -= step
    active = np.asarray(active,np.int64)
    return tuple(coo_matrix((weights*d[active],(rows,cols)),
                 shape=(len(states),len(external))).tocsr() for d in first)


def shift_action(a, d, ket):
    return np.column_stack([v@(a@ket)+a.conj().T@(v.conj().T@ket) for v in d])


def partner_line_contributions(a, d, bra, ket):
    # Keep an individual external occupation separate on both sides of D1.
    aq = a@ket
    ab = a@bra
    return np.column_stack([np.conjugate(v.conj().T@bra)*aq
                           + np.conjugate(ab)*(v.conj().T@ket) for v in d])


def subset(c, norm_loss):
    nonzero = np.flatnonzero(c)
    order = nonzero[np.argsort(-abs(c[nonzero]),kind='stable')]
    count = len(order) if norm_loss == 0 else int(np.searchsorted(
        np.cumsum(abs(c[order])**2),(1.-norm_loss)*np.vdot(c,c).real))+1
    ids = np.sort(order[:count])
    return ids,float(np.vdot(c[ids],c[ids]).real)


def rate(gap, amplitude):
    return (EINSTEIN_PER_CM3_AU2*np.asarray(gap)[...,None]**3
            * np.sum(abs(amplitude.reshape(*amplitude.shape[:-1],-1,3))**2,axis=-1))


def prepare_operators(a, states, provider, records, first, output):
    index={tuple(n):i for i,n in enumerate(states)}
    external=sorted({tuple(r['occupations'][1]) for r in records})
    qindex={n:i for i,n in enumerate(external)}
    i=np.array([index[tuple(r['occupations'][0])] for r in records],np.int64)
    q=np.array([qindex[tuple(r['occupations'][1])] for r in records],np.int64)
    if set(external)&index.keys() or len(set(zip(i,q)))!=len(i):
        raise ValueError('Distinct directed retained-to-external contacts required')
    ext=np.asarray(external,np.int64)
    u=np.array([complex(*r['numerator_cm']) for r in records])
    gaps=np.array([r['gap_cm'] for r in records])
    if np.any(abs(gaps)<=provider.data.tolerance):
        raise ValueError('An external exact pole prevents a finite fixed-reference control')
    np.testing.assert_allclose(gaps,-(ext[q]-states[i])@provider.data.omega,atol=1e-9,rtol=0)
    w=u/gaps
    cached=output/'projector_terms.npz'
    if cached.exists():
        with np.load(cached) as z:
            np.testing.assert_array_equal(z['external'],ext)
            np.testing.assert_array_equal(z['rows'],i)
            np.testing.assert_array_equal(z['cols'],q)
            np.testing.assert_array_equal(z['wave'],w)
            n=z['norm']
    else:
        norms(states[i[:0]],ext[q[:0]],provider.data,provider._field_cache())
        def evaluate(k):
            ids=slice(k,k+128)
            return norms(states[i[ids]],ext[q[ids]],provider.data,provider._field_cache())
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            n=np.concatenate(list(pool.map(evaluate,range(0,len(i),128))))
        save(cached,external=ext,rows=i,cols=q,wave=w,norm=n)
    # Verify the archived signed quotients by independent native calls.
    take=np.unique(np.r_[np.linspace(0,len(i)-1,12,dtype=int),np.argmax(abs(w)),np.argmin(abs(gaps))])
    memo=provider._field_cache()
    fresh=[_field_value(10,states[i[k]],ext[q[k]]-states[i[k]],provider.data,
                        np.zeros(1,np.int64),10**9,memo) for k in take]
    np.testing.assert_allclose(fresh,w[take],atol=1e-11,rtol=1e-10)
    coeff=-(w+.5*n)
    if np.max(abs(coeff.imag),initial=0)>1e-10:
        raise ValueError('Real saved field expected for this control')
    projector=coo_matrix((coeff,(q,i)),shape=(len(ext),len(states))).tocsr()
    return projector,linear_rectangle(states,ext,first),ext,len(take)


def plan_controls(selection, roots, ket, vectors, total, per_line):
    """Prioritize exact controls; otherwise include two nested norm levels."""
    planned=[]
    for root in roots:
        bra=vectors[root]
        def request(loss):
            ki,kn=subset(ket,loss); bi,bn=subset(bra,loss)
            if len(ki)*len(bi)>2_000_000:
                return None
            pairs=np.column_stack((np.tile(ki,len(bi)),np.repeat(bi,len(ki))))
            pairs=pairs[~selection.zeros(pairs)]
            if len(pairs)>min(total,per_line):
                return None
            return loss,kn,bn,ki,bi,pairs
        exact=request(0.)
        if exact is not None:
            planned.append((root,exact))
            total-=len(exact[-1])
        else:
            levels=[x for loss in (1e-3,1e-4,1e-5) if (x:=request(loss)) is not None]
            if len(levels)>=2:
                # All tiers are independently contracted from the same field.
                for x in levels[-2:]:
                    if len(x[-1])<=total:
                        planned.append((root,x))
                        total-=len(x[-1])
    return planned


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('case','model','audit','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--workers',type=int,default=64)
    p.add_argument('--maximum-pairs',type=int,default=500000)
    p.add_argument('--maximum-pairs-per-control',type=int,default=100000)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if min(a.workers,a.maximum_pairs,a.maximum_pairs_per_control)<1:
        raise ValueError('Positive work limits required')
    t=monotonic(); a.output.mkdir(parents=True,exist_ok=True)
    owner=(a.output/'owner.lock').open('a')
    fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def status(phase,**kw):
        row=dict(phase=phase,elapsed_s=monotonic()-t,**kw)
        atomic(a.output/'status.json',row)
        print(json.dumps(row),flush=True)
    request=a.audit/'required_support.json'
    report=a.audit/'audit.json'
    files=(request,report,a.model/'reference.npz',a.case/'field.npz',a.case/'dipole.npz',
           Path(__file__),Path(inspect.getfile(NativeResonantProperty)))
    fixed={str(p.resolve()):sha(p) for p in files}
    config=dict(files=fixed,maximum_pairs=a.maximum_pairs,
                maximum_pairs_per_control=a.maximum_pairs_per_control)
    if (a.output/'inputs.json').exists():
        if json.loads((a.output/'inputs.json').read_text())!=config:
            raise ValueError('Inputs to fixed-reference test changed')
    else:
        atomic(a.output/'inputs.json',config)
    audit=json.loads(report.read_text())
    requests=json.loads(request.read_text())
    records=requests['records']
    if not audit['complete'] or audit['requests']!=len(records) or not records:
        raise ValueError('Complete nonempty audit required')
    ref=np.load(a.model/'reference.npz')
    source=audit['source']; identity=str(ref['identity']); states=ref['states']; e=ref['energies_cm']
    if audit['reference_identity']!=identity:
        raise ValueError('Audit and checkpoint identities differ')
    status('preparing-fixed-reference',states=len(e),source=source,contacts=len(records))
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    first=np.r_[d1,d1]
    prop=SonicPropertyDerivatives(first,np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),support_wave_limit=np.inf,maximum_work=10**9,
        moment_cache_bytes=0,field_cache_bytes=64*1024**2,structural_cache_bytes=64*1024**2)
    ids,c,j=endpoint_block(ref,source)
    ket=np.zeros(len(e),complex)
    ket[ids]=np.where(abs(c[:,j])>=1e-12,c[:,j],0)
    del c
    status('computing-virtual-projector-action',contacts=len(records))
    projector,d,external,checked=prepare_operators(a,states,provider,records,first,a.output)
    delta_bare=shift_action(projector,d,ket)
    harmonic=linear_rectangle(states,states,first)
    harmonic_bare=np.column_stack([v@ket for v in harmonic])
    down=e<e[source]; lower=np.flatnonzero(down); gap=e[source]-e[lower]
    delta=np.empty((len(e),6),complex); base=np.empty_like(delta)
    delta[:]=delta_bare;base[:]=harmonic_bare
    for k in range(int(ref['block_count'])):
        ids=ref[f'indices_{k}']
        take=np.flatnonzero(down[ids])
        if len(take):
            c=ref[f'c_{k}']
            for l in range(0,len(take),128):
                js=take[l:l+128]
                v=c[:,js];v[abs(v)<1e-12]=0
                delta[ids[js]]=v.conj().T@delta_bare[ids]
                base[ids[js]]=v.conj().T@harmonic_bare[ids]
    delta_power=rate(gap,delta[lower]); harmonic_power=rate(gap,base[lower])
    save(a.output/'column_sensitivity.npz',identity=identity,source=source,lower=lower,
         frequency_cm=gap,delta_moment_au=delta[lower],harmonic_moment_au=base[lower])
    whole=dict(source=source,states=len(e),lower_channels=len(lower),external=len(external),
        contacts=len(records),fresh_quotient_checks=checked,
        delta_amplitude_weighted_norm_squared_s_inverse=delta_power.sum(0).tolist(),
        harmonic_only_total_s_inverse=harmonic_power.sum(0).tolist(),
        strongest_changes=[dict(lower=int(lower[k]),frequency_cm=float(gap[k]),
                           delta_amplitude_norm_squared_s_inverse=float(delta_power[k,0]))
                           for k in np.argsort(-delta_power[:,0])[:20]])
    atomic(a.output/'column_sensitivity.json',whole)
    root_list=list(dict.fromkeys([int(np.argmin(e)),*lower[np.argsort(-harmonic_power[:,0])[:6]],
                   *lower[np.argsort(-delta_power[:,0])[:8]]]))
    vectors={}
    for r in root_list:
        ids,c,j=endpoint_block(ref,r)
        v=np.zeros(len(e),complex)
        v[ids]=np.where(abs(c[:,j])>=1e-12,c[:,j],0)
        vectors[r]=v
    selection=ExactPropertySelection(states,provider)
    plans=plan_controls(selection,root_list,ket,vectors,a.maximum_pairs,a.maximum_pairs_per_control)
    status('acquiring-control-rates',controls=len(plans),pairs=sum(len(q[-1]) for _,q in plans))
    controls=[]
    # Warm the native JIT outside the worker pool.
    nonempty=next((q[-1] for _,q in plans if len(q[-1])),None)
    if nonempty is not None:
        provider.moments(states[nonempty[:1,0]],states[nonempty[:1,1]])
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for index,(root,(loss,kn,bn,ki,bi,pairs)) in enumerate(plans):
            cache=a.output/f'control_{index:03d}.json'
            if cache.exists():
                controls.append(json.loads(cache.read_text()));continue
            bra=vectors[root]
            ca=np.zeros_like(ket); ca[ki]=ket[ki]
            cb=np.zeros_like(bra); cb[bi]=bra[bi]
            amp=np.zeros(6,complex)
            for pp,orders in native_pair_batches(provider,states,pairs,pool,a.workers,
                                                  completion_order=False,batch_size=32):
                amp+=np.einsum('n,n,nc->c',ca[pp[:,0]],cb[pp[:,1]].conj(),orders.sum(1))
            contributions=partner_line_contributions(projector,d,cb,ca)
            change=contributions.sum(0)
            np.testing.assert_allclose(change,cb.conj()@shift_action(projector,d,ca),atol=1e-11,rtol=1e-10)
            if loss==0:
                np.testing.assert_allclose(change,delta[root],atol=1e-11,rtol=1e-10)
            f=float(e[source]-e[root])
            r0=rate(f,amp);r1=rate(f,amp+change)
            weight=np.linalg.norm(contributions,axis=1)
            top=np.argsort(-weight)[:12]
            row=dict(lower=int(root),frequency_cm=f,coefficient_norm_loss=loss,
                retained_source_norm=kn,retained_target_norm=bn,pairs=len(pairs),
                baseline_s_inverse=r0.tolist(),modified_s_inverse=r1.tolist(),
                delta_s_inverse=(r1-r0).tolist(),
                top_external=[dict(occupation=external[k].tolist(),isolated_delta_moment_norm_au=float(weight[k]))
                              for k in top if weight[k]>0])
            atomic(cache,row);controls.append(row)
            status('control-complete',done=len(controls),total=len(plans),
                   lower=int(root),exact=loss==0,delta_s_inverse=row['delta_s_inverse'])
    for path,digest in fixed.items():
        if sha(Path(path))!=digest:
            raise ValueError('Fixed scientific input changed')
    atomic(a.output/'report.json',dict(whole,controls=controls,skipped=[int(r) for r in root_list
        if r not in {r for r,_ in plans}],elapsed_s=monotonic()-t,complete=True,
        scope='Fixed energies/eigenvectors and cold remainder; coherent dipole projection only; the unguarded baseline is a diagnostic'))
    status('finished',controls=len(controls))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
