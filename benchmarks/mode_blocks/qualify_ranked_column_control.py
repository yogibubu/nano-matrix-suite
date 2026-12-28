"""Check a ranked virtual subset against a fixed-column diagnostic.

Produces conservative total-rate and branching bounds, and a line-specific
rate interval on each completed coefficient support. No full rate column is
imputed from the amplitude differences or the line controls.
"""
import argparse
import json
from pathlib import Path
import socket

import numpy as np
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from diagnose_fixed_column_partners import endpoint_block, linear_rectangle, rate, shift_action, subset
from requalify_cascade import atomic, sha


def relative_bound(s, lower):
    x = np.sqrt(np.asarray(s)/lower)
    return 2*x + x*x


def rate_interval(full_rate, base_rate, delta, tail):
    """Bound |A+delta-tail|² using |A|² and |A+delta|².

    All moments are already frequency weighted. The real inner product of
    A+delta with delta follows from the two rates. Only the component
    perpendicular to delta needs Cauchy--Schwarz.
    """
    dd = float(np.vdot(delta,delta).real)
    tt = float(np.vdot(tail,tail).real)
    safe = 128*np.finfo(float).eps*max(full_rate,base_rate,dd,tt)
    if dd <= safe:
        radius = 2*np.sqrt(full_rate*tt)
        middle = full_rate+tt
    else:
        bd = (full_rate-base_rate+dd)/2
        dt = float(np.vdot(delta,tail).real)
        bb_perp = max(0.,full_rate-bd**2/dd)+safe
        tt_perp = max(0.,tt-dt**2/dd)+safe
        radius = 2*np.sqrt(bb_perp*tt_perp)+safe
        middle = full_rate+tt-2*bd*dt/dd
    return [max(0.,middle-radius),max(0.,middle+radius)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('case','model','diagnostic','output'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--target-root',required=True,type=int)
    p.add_argument('--partners',type=int,default=2500)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    d=a.diagnostic; model=a.model/'reference.npz'; dipole=a.case/'dipole.npz'
    fixed=json.loads((d/'inputs.json').read_text())['files']
    if any(sha(q)!=fixed[str(q.resolve())] for q in (model,dipole)):
        raise ValueError('Fixed diagnostic inputs changed')
    ranking=json.loads((d/'ranking_verified.json').read_text())
    r=next(row for row in ranking['subsets'] if row['external_occupations']==a.partners)
    with np.load(model) as ref,np.load(d/'column_sensitivity.npz') as col, \
            np.load(d/'projector_terms.npz') as term,np.load(d/'ranking_order.npz') as order:
        if (str(ref['identity'])!=str(col['identity']) or
                fixed[str(model.resolve())]!=str(order['model_sha256'])):
            raise ValueError('Ranking and column must belong to the fixed model')
        source=int(col['source']); lower=col['lower']; i=int(np.searchsorted(lower,a.target_root))
        if i>=len(lower) or lower[i]!=a.target_root or source!=int(order['source']):
            raise ValueError('Expected a downward transition of the audited source')
        gap=float(col['frequency_cm'][i])
        states=ref['states'];ext=term['external']
        winners=set(map(tuple,order['external_occupations'][:a.partners]))
        take=np.array([tuple(n) in winners for n in ext])
        if take.sum()!=a.partners:
            raise ValueError('Invalid ranking')
        weights=-(term['wave']+.5*term['norm'])
        rows=term['rows'];cols=term['cols']; shape=(len(ext),len(states))
        all_a=coo_matrix((weights,(cols,rows)),shape=shape).tocsr()
        chosen=take[cols]
        reduced=coo_matrix((weights[chosen],(cols[chosen],rows[chosen])),shape=shape).tocsr()
        with np.load(dipole) as z: first=z['D1']
        dip=linear_rectangle(states,ext,np.r_[first,first])
        def root(index):
            ids,c,j=endpoint_block(ref,index)
            v=np.zeros(len(states),complex)
            v[ids]=np.where(abs(c[:,j])>=1e-12,c[:,j],0.)
            return v
        ket=root(source);bra=root(a.target_root)
        all_delta=bra.conj()@shift_action(all_a,dip,ket)
        delta_ranked=bra.conj()@shift_action(reduced,dip,ket)
        np.testing.assert_allclose(all_delta,col['delta_moment_au'][i],atol=1e-11,rtol=1e-10)
        controls=[json.loads(q.read_text()) for q in sorted(d.glob('control_*.json'))]
        exact=[q for q in controls if q['coefficient_norm_loss']==0 and q['delta_s_inverse']==[0.,0.]]
        # Controls are disjoint downward lines unchanged in both conventions.
        floor=np.sum([q['baseline_s_inverse'] for q in exact],axis=0)
        if np.any(floor<=0):
            raise ValueError('An exact unchanged line is required for the rate floor')
        lines=[]
        for row in controls:
            if row['lower']!=a.target_root:
                continue
            loss=row['coefficient_norm_loss']
            ki,kn=subset(ket,loss);bi,bn=subset(bra,loss)
            np.testing.assert_allclose([kn,bn],[row['retained_source_norm'],row['retained_target_norm']],
                                       atol=1e-12,rtol=1e-10)
            x=np.zeros_like(ket);x[ki]=ket[ki]
            y=np.zeros_like(bra);y[bi]=bra[bi]
            delta=y.conj()@shift_action(all_a,dip,x)
            tail=delta-y.conj()@shift_action(reduced,dip,x)
            from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
            s=np.sqrt(EINSTEIN_PER_CM3_AU2*gap**3)
            lines.append(dict(row,ranked_rate_interval_s_inverse=[
                rate_interval(row['modified_s_inverse'][k],row['baseline_s_inverse'][k],
                              s*delta[3*k:3*k+3],s*tail[3*k:3*k+3]) for k in range(2)],
                subset_tail_squared_weighted_norm_s_inverse=rate(gap,tail).tolist()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.output,dict(states=len(states),source=source,target=a.target_root,frequency_cm=gap,
        ranked_partners=a.partners,exact_unchanged_rate_floor_s_inverse=floor.tolist(),
        total_rate_relative_bound=relative_bound(r['weighted_residual_norm_squared'],floor).tolist(),
        branching_tv_bound=relative_bound(r['weighted_residual_norm_squared'],floor).tolist(),
        exact_target_tail_squared_weighted_norm_s_inverse=rate(gap,all_delta-delta_ranked).tolist(),
        exact_target_full_squared_weighted_norm_s_inverse=rate(gap,all_delta).tolist(),
        line_controls=lines,full_column_certified=False,
        scope='Fixed catalog; bounds compare ranked and complete dipole changes. No Hamiltonian mixing or complete baseline rate column.'))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
