"""Bounded stratified pilot of the remaining action of a saved fixed column.

The harmonic action, completed packets, ranked correction and cold control
are reused. Each correction is combined with its baseline on the same pairs. Samples estimate only the uncomputed nonharmonic coherent action.
The reported variance is a sampling diagnostic, not a certified tail bound.
No propagation-column file is produced.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import socket
from time import monotonic

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from complete_fixed_ranked_column import distance_if_allowed, fast_orders, retained_vectors
from diagnose_fixed_column_partners import endpoint_block, rate
from exact_property_selection import ExactPropertySelection
from prepare_cascade_case import load_field
from requalify_cascade import atomic, result_from_reference, save, sha
from ranked_fixed_partner_operator import audited_wave_operators, covered_ranked_action, ranked_fixed_operators, ranked_row
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


@njit(nogil=True)
def remaining_targets(i,targets,states,q,labels,allowed,priority,is_target,first):
    out=np.empty(len(targets),np.int64);degree=np.empty(len(targets),np.int8);n=0
    for j in targets:
        # If the reciprocal orientation existed, the early endpoint already
        # contributed both directions. Otherwise this row is still unknown.
        if is_target[i] and 0<=priority[j]<first:
            continue
        r=distance_if_allowed(i,j,states,q,labels,allowed)
        if r>=0:
            out[n],degree[n]=j,r;n+=1
    return out[:n],degree[:n]


def stratified_draws(sources,ket,first,strata,draws,seed):
    ids=sources[first:]
    w=abs(ket[ids])
    m=len(w)
    if not 0<strata<=m or draws<2 or not np.all(w>0):
        raise ValueError('Nonempty tail and replicated nonzero strata required')
    cumulative=np.cumsum(w)
    cuts=[0]
    for i in range(1,strata):
        cut=int(np.searchsorted(cumulative,cumulative[-1]*i/strata))+1
        cuts.append(min(max(cut,cuts[-1]+1),m-(strata-i)))
    cuts.append(m)
    rng=np.random.default_rng(seed)
    parts=[]
    for lo,hi in zip(cuts,cuts[1:]):
        values=w[lo:hi]
        p=values/values.sum()
        chosen=rng.choice(len(p),size=draws,replace=True,p=p)
        parts.append((ids[lo+chosen],p[chosen]))
    return parts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('case','model','diagnostic','checkpoint','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--strata',type=int,default=4)
    p.add_argument('--draws-per-stratum',type=int,default=6)
    p.add_argument('--seed',type=int,default=71251)
    p.add_argument('--audited-control',action='store_true')
    p.add_argument('--reuse-rows',type=Path)
    p.add_argument('--analysis-prefix',type=int,help='Extend the exact prefix, reusing the original sampling law')
    p.add_argument('--first-order-control',type=Path)
    p.add_argument('--window',action='append',nargs=3,default=[],metavar=('NAME','MIN_CM','MAX_CM'))
    p.add_argument('--prefix',type=int,default=96,help='Exact saved source-row prefix')
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if min(a.workers,a.prefix)<1 or a.draws_per_stratum<4 or a.draws_per_stratum%2:
        raise ValueError('Positive worker/prefix counts and an even replicated sample required')
    a.output.mkdir(parents=True,exist_ok=True);start=monotonic()
    c=a.checkpoint; d=a.diagnostic; model=a.model/'reference.npz'
    cfg=json.loads((c/'inputs.json').read_text())
    grid=cfg['packet_size']
    exact=a.prefix if a.analysis_prefix is None else a.analysis_prefix
    if a.prefix%grid or exact%grid or exact<a.prefix:
        raise ValueError('Prefixes must end at saved packet boundaries')
    paths=[c/'parts'/f'part_{k:06d}.npz' for k in range(0,a.prefix,grid)]
    known_paths=[c/'parts'/f'part_{k:06d}.npz' for k in range(0,exact,grid)]
    if not all(q.is_file() for q in known_paths):
        raise ValueError('Requested prefix is not saved')
    science=(model,a.case/'field.npz',a.case/'dipole.npz',d/'ranking_order.npz',
        d/'projector_terms.npz',d/'column_sensitivity.npz',d/'control_000.json',d/'qualified_688_2500.json')
    for path in science:
        if sha(path)!=cfg['files'][str(path.resolve())]:
            raise ValueError('Fixed physical inputs differ')
    context=dict(files={str(q.resolve()):sha(q) for q in (*paths,*science,c/'inventory.npz',Path(__file__),
                  Path(__file__).with_name('ranked_fixed_partner_operator.py'))},
                 prefix=a.prefix,seed=a.seed,strata=a.strata,draws_per_stratum=a.draws_per_stratum)
    # Both postprocessing variants reuse exactly the same stored sample rows.
    if a.reuse_rows is not None:
        prior=json.loads((a.reuse_rows/'inputs.json').read_text())
        def scientific(record):
            # A resumed calculation can hard-link its input packets from an
            # earlier directory. Match the same immutable files by digest.
            files=[(Path(k).name,v) for k,v in record['files'].items()
                   if Path(k).name not in {'sample_fixed_column_tail.py','ranked_fixed_partner_operator.py'}]
            result=dict(files)
            if len(result)!=len(files):
                raise ValueError('Ambiguous reused sample inputs')
            return result
        for key in ('prefix','seed','strata','draws_per_stratum'):
            if prior[key]!=context[key]:
                raise ValueError('Reused sample design differs')
        if scientific(prior)!=scientific(context):
            raise ValueError('Reused sample physical inputs differ')
        context['reused_rows']=str(a.reuse_rows.resolve())
    context['analysis_prefix']=exact
    if a.first_order_control is not None:
        context['first_order_control_sha256']=sha(a.first_order_control)
    context['additional_prefix_packets']={str(p.resolve()):sha(p) for p in known_paths[len(paths):]}
    inp=a.output/'inputs.json'
    if inp.exists():
        if json.loads(inp.read_text())!=context:
            raise ValueError('Pilot checkpoint belongs to another sample')
    else:
        atomic(inp,context)
    with np.load(c/'inventory.npz') as z:
        sources=z['sources'];targets=z['targets'];counts=z['counts']
    ref=np.load(model);states=ref['states'];e=ref['energies_cm'];ident=str(ref['identity'])
    with np.load(d/'column_sensitivity.npz') as z:
        if str(z['identity'])!=ident:
            raise ValueError('Fixed source identity differs')
        source=int(z['source']);lower=z['lower'];frequency=z['frequency_cm'];harmonic=z['harmonic_moment_au']
    idx,v,j=endpoint_block(ref,source)
    ket=np.zeros(len(e),complex);ket[idx]=np.where(abs(v[:,j])>=1e-12,v[:,j],0.);del v
    if set(sources)!=set(np.flatnonzero(ket)):
        raise ValueError('Ket support differs')
    prefix=np.zeros((len(states),6),complex)
    for k,path in enumerate(known_paths):
        with np.load(path) as z:
            lo=k*grid;hi=lo+grid
            if (str(z['identity'])!=ident or int(z['start'])!=lo or int(z['stop'])!=hi
                    or int(z['pairs'])!=int(counts[lo:hi].sum())):
                raise ValueError('Invalid exact prefix packet')
            ids=z['indices'];v=z['values']
            prefix[ids]+=v[:,1]-v[:,0]
    field=load_field(a.case)
    with np.load(a.case/'field.npz') as z:
        if 'quartic_coverage' in z:
            field=replace(field,quartic_coverage=str(z['quartic_coverage']))
    with np.load(a.case/'dipole.npz') as z:
        d1,d2,d3=(z[k] for k in ('D1','D2','D3_repeated_model'))
    first=np.r_[d1,d1]
    prop=SonicPropertyDerivatives(first,np.r_[d2,np.zeros_like(d2)],np.r_[d3,np.zeros_like(d3)])
    provider=NativeResonantProperty.from_gvpt2(result_from_reference(ref),field,prop,
        modalized=_modalize_sonic_field(field),support_wave_limit=np.inf,maximum_work=10**9,
        moment_cache_bytes=0,field_cache_bytes=64*1024**2,structural_cache_bytes=64*1024**2)
    with np.load(d/'projector_terms.npz') as terms,np.load(d/'ranking_order.npz') as ranking:
        correction,_=ranked_fixed_operators(states,first,terms,ranking,cfg['partners'])
        if a.audited_control:
            known=audited_wave_operators(states,first,terms,ranking,cfg['partners'])
            prefix+=np.column_stack([op@ket for op in known])
            prefix-=covered_ranked_action(known,ket,sources[:exact],targets)
    prefix+=covered_ranked_action(correction,ket,sources[:exact],targets)
    priority=np.full(len(states),-1,np.int64);priority[sources]=np.arange(len(sources))
    is_target=np.zeros(len(states),bool);is_target[targets]=True
    selection=ExactPropertySelection(states,provider)
    labels=selection.labels
    allowed=np.zeros(1<<int(int(np.max(np.r_[labels,selection.allowed])).bit_length()),bool)
    allowed[selection.allowed]=True
    screen=states.sum(1),labels,allowed,priority,is_target,a.prefix
    draws=stratified_draws(sources,ket,a.prefix,a.strata,a.draws_per_stratum,a.seed)
    unique=np.unique(np.concatenate([x for x,_ in draws]))
    js,degrees=remaining_targets(unique[0],targets,states,*screen)
    need_native=any(not (a.output/f'row_{int(i):06d}.npz').exists() and
                    (a.reuse_rows is None or not (a.reuse_rows/f'row_{int(i):06d}.npz').exists())
                    for i in unique)
    if len(js) and need_native:
        fast_orders(provider,np.repeat(states[unique[0]:unique[0]+1],min(4,len(js)),axis=0),
                    states[js[:4]],degrees[:4])
    def evaluate(i):
        out=a.output/f'row_{int(i):06d}.npz'
        js,degrees=remaining_targets(i,targets,states,*screen)
        cached=out
        if not cached.exists() and a.reuse_rows is not None:
            cached=a.reuse_rows/out.name
        if cached.exists():
            with np.load(cached) as z:
                np.testing.assert_array_equal(z['targets'],js)
                if int(z['source'])!=i or str(z['identity'])!=ident:
                    raise ValueError('Bad saved tail sample')
                value=z['values']
                if value.shape!=(len(js),6) or not np.all(np.isfinite(value)):
                    raise ValueError('Bad stored tail action')
                return i,js,value
        v=np.empty((len(js),6),complex)
        for k in range(0,len(js),128):
            b=js[k:k+128]
            orders=fast_orders(provider,np.repeat(states[i:i+1],len(b),axis=0),
                               states[b],degrees[k:k+len(b)])
            v[k:k+len(b)]=orders[:,1:].sum(1)
        v+=ranked_row(correction,i,js)
        if not np.all(np.isfinite(v)):
            raise ValueError('Nonfinite tail sample')
        save(out,identity=ident,source=i,targets=js,values=v)
        return i,js,v
    if a.first_order_control is not None:
        with np.load(a.first_order_control) as z:
            if (str(z['identity'])!=ident or int(z['source'])!=source or int(z['prefix'])!=exact):
                raise ValueError('First-order control belongs to a different prefix')
            np.testing.assert_array_equal(z['targets'],targets)
            prefix[targets]+=z['full_amplitude']-z['prefix_amplitude']
    print(json.dumps(dict(phase='sampling-tail',unique_rows=len(unique),exact_prefix=a.prefix)),flush=True)
    actions={}
    with ThreadPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(evaluate,i) for i in unique]):
            i,js,v=f.result();actions[i]=(js,v)
            print(json.dumps(dict(phase='sample-row-saved',done=len(actions),total=len(unique),
                                  source=int(i),pairs=len(js),elapsed_s=monotonic()-start)),flush=True)
    # Project one packet of all independent estimates. Matrix work is small
    # compared with the native contractions and is done only after sampling.
    bare=[prefix]
    first_order_rows={}
    for ids,p in draws:
        for i,probability in zip(ids,p):
            v=np.zeros_like(prefix)
            if priority[i]>=exact:
                js,a0=actions[i]
                if is_target[i]:
                    keep=(priority[js]<0)|(priority[js]>=exact)
                    js,a0=js[keep],a0[keep]
                if a.audited_control:
                    a0=a0-ranked_row(known,i,js)
                if a.first_order_control is not None:
                    if i not in first_order_rows:
                        change=np.abs(states[js]-states[i]).sum(1)
                        use=(change<=4)&(change%2==0)
                        p1=np.zeros_like(a0)
                        nj=js[use]
                        if len(nj):
                            p1[use]=provider.lower_order_moments(
                                np.repeat(states[i:i+1],len(nj),axis=0),states[nj])[:,1]
                        first_order_rows[i]=p1
                    a0=a0-first_order_rows[i]
                v[js]=ket[i]*a0/probability
            bare.append(v)
    proj=retained_vectors(ref,source,lower,np.column_stack(bare))
    base=proj[:,:6]+harmonic
    z=proj[:,6:].reshape(len(lower),a.strata,a.draws_per_stratum,6)
    cold=json.loads((d/'control_000.json').read_text())
    pos=int(np.searchsorted(lower,cold['lower']))
    weight=EINSTEIN_PER_CM3_AU2*frequency**3
    z[pos]=0.
    midpoint=a.draws_per_stratum//2
    amp=(base+z.mean(2).sum(1),base+z[:,:,:midpoint].mean(2).sum(1),
         base+z[:,:,midpoint:].mean(2).sum(1))
    rates=[rate(frequency,x) for x in (base,*amp)]
    for q in rates:q[pos]=cold['modified_s_inverse']
    branches=[q/q.sum(0) for q in rates]
    def l2(v):
        return np.sum(weight[:,None]*np.sum(abs(v.reshape(len(lower),2,3))**2,axis=2),axis=0)
    residual=z-z.mean(2,keepdims=True)
    ms=np.zeros(2)
    for i in range(a.strata):
        ms+=sum(l2(residual[:,i,j]) for j in range(a.draws_per_stratum))/(a.draws_per_stratum*(a.draws_per_stratum-1))
    hot=json.loads((d/'qualified_688_2500.json').read_text())
    h=int(np.searchsorted(lower,hot['target']))
    report=dict(complete=False,scope='Sampling pilot; empirical variance only; no propagated column',
        identity=ident,states=len(states),source=source,partners=cfg['partners'],exact_prefix=exact,
        original_sampling_prefix=a.prefix,
        exact_audited_wave_control=a.audited_control,
        exact_first_order_control=a.first_order_control is not None,
        exact_pairs=int(counts[:exact].sum()),sample_pairs=sum(len(js) for js,_ in actions.values()),
        unique_rows=len(unique),draws=a.strata*a.draws_per_stratum,
        total_rates_s_inverse=[q.sum(0).tolist() for q in rates],
        # The product of independent half-sample amplitudes removes the
        # positive square-of-noise bias. It is a total-rate diagnostic; it
        # cannot replace nonnegative individual branching probabilities.
        cross_sample_total_s_inverse=(2*rates[1].sum(0)-.5*(rates[2].sum(0)+rates[3].sum(0))).tolist(),
        prefix_to_sample_branching_tv=(.5*abs(branches[0]-branches[1]).sum(0)).tolist(),
        split_sample_branching_tv=(.5*abs(branches[2]-branches[3]).sum(0)).tolist(),
        weighted_amplitude_standard_error=np.sqrt(ms).tolist(),
        weighted_tail_norm=np.sqrt(l2(amp[0]-base)).tolist(),
        near_688_rates_s_inverse=[q[h].tolist() for q in rates],elapsed_s=monotonic()-start)
    report['windows']={}
    for name,lo,hi in a.window:
        lo,hi=float(lo),float(hi)
        if not 0<=lo<hi or name in report['windows']:
            raise ValueError('Expected a unique name and ascending wavenumber limits')
        keep=(frequency>=lo)&(frequency<=hi)
        totals=np.asarray([q[keep].sum(0) for q in rates])
        report['windows'][name]=dict(limits_cm=[lo,hi],channels=int(keep.sum()),
            prefix_s_inverse=totals[0].tolist(),split_s_inverse=totals[2:].tolist(),
            cross_sample_s_inverse=(2*totals[1]-.5*(totals[2]+totals[3])).tolist())
    atomic(a.output/'pilot.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
