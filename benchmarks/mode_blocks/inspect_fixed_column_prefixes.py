"""Project saved coherent-action prefixes to assess a bounded faster route.

These are diagnostic rates from incomplete bare-pair coverage. In each prefix
all saved contributions, including the reciprocal ones, are retained. The
ranked dipole correction uses the unchanged full saved ket. No prefix is ever
exported as a propagation column.
"""
import argparse
import json
from pathlib import Path
import socket

import numpy as np
from threadpoolctl import threadpool_limits

from complete_fixed_ranked_column import retained_vectors
from ranked_fixed_partner_operator import audited_wave_operators, covered_ranked_action, ranked_fixed_operators
from diagnose_fixed_column_partners import endpoint_block, rate
from requalify_cascade import atomic, save, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('case','model','diagnostic','checkpoint','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--max-prefixes',type=int,default=6)
    p.add_argument('--audited-control',action='store_true')
    p.add_argument('--profiles',type=Path)
    p.add_argument('--first-order-control',type=Path,
                   help='Complete the first-order action on the final saved prefix')
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    d=a.diagnostic; c=a.checkpoint
    config=json.loads((c/'inputs.json').read_text())
    model=a.model/'reference.npz';dip=a.case/'dipole.npz'
    names=('ranking_order.npz','projector_terms.npz','column_sensitivity.npz','qualified_688_2500.json','control_000.json')
    for path in (model,dip,*(d/x for x in names)):
        if sha(path)!=config['files'][str(path.resolve())]:
            raise ValueError('Checkpoint and diagnostic inputs differ')
    if config['partners']!=2500:
        raise ValueError('Expected the previously qualified ranked partner set')
    paths=sorted((c/'parts').glob('part_*.npz'))[:a.max_prefixes]
    paths=[q for q in paths if q.stem.removeprefix('part_').isdigit()]
    if not paths:
        raise ValueError('At least one complete action packet is needed')
    with np.load(model) as ref,np.load(d/'column_sensitivity.npz') as sens, \
            np.load(c/'inventory.npz') as inv:
        e=ref['energies_cm'];states=ref['states'];ident=str(ref['identity'])
        if str(sens['identity'])!=ident:
            raise ValueError('Mismatched checkpoint reference')
        source=int(sens['source']);lower=sens['lower'];frequency=sens['frequency_cm']
        np.testing.assert_array_equal(lower,np.flatnonzero(e<e[source]))
        ids,vec,j=endpoint_block(ref,source)
        ket=np.zeros(len(e),complex);ket[ids]=np.where(abs(vec[:,j])>=1e-12,vec[:,j],0.)
        del vec
        sources=inv['sources'];counts=inv['counts'];targets=inv['targets']
        with np.load(dip) as z:d1=z['D1']
        with np.load(d/'projector_terms.npz') as terms,np.load(d/'ranking_order.npz') as ranking:
            correction,contacts=ranked_fixed_operators(states,np.r_[d1,d1],terms,ranking,config['partners'])
            if a.audited_control:
                known=audited_wave_operators(states,np.r_[d1,d1],terms,ranking,config['partners'])
                entire=np.column_stack([op@ket for op in known])
        prefix=[];bare=np.zeros((len(states),6),complex);rows=[];previous=0;done=0
        for path in paths:
            with np.load(path) as z:
                start=int(z['start']);stop=int(z['stop']);pairs=int(z['pairs'])
                if (start!=previous or str(z['identity'])!=ident or
                        pairs!=int(counts[start:stop].sum())):
                    raise ValueError('Noncontiguous or invalid saved action')
                bare[z['indices']]+=z['values'][:,1]-z['values'][:,0]
            previous=stop;done+=pairs
            rows.append(dict(pairs=done,source_rows=stop,
                             retained_source_norm=float(np.sum(abs(ket[sources[:stop]])**2))))
            x=bare+covered_ranked_action(correction,ket,sources[:stop],targets)
            if a.audited_control:
                x+=entire-covered_ranked_action(known,ket,sources[:stop],targets)
            prefix.append(x)
        if a.first_order_control is not None:
            with np.load(a.first_order_control) as z:
                if (str(z['identity'])!=ident or int(z['source'])!=source or
                        int(z['prefix'])!=previous):
                    raise ValueError('First-order control differs from the last saved prefix')
                np.testing.assert_array_equal(z['targets'],targets)
                delta=z['full_amplitude']-z['prefix_amplitude']
            if delta.shape!=(len(targets),6) or not np.all(np.isfinite(delta)):
                raise ValueError('Invalid complete first-order action')
            finished=prefix[-1].copy()
            finished[targets]+=delta
            prefix.append(finished)
            rows.append(dict(rows[-1],exact_first_order_control=True))
        projected=retained_vectors(ref,source,lower,np.column_stack(prefix))
        harmonic=sens['harmonic_moment_au']
    amps=np.split(projected,len(rows),axis=1)
    cold=json.loads((d/'control_000.json').read_text())
    red=json.loads((d/'qualified_688_2500.json').read_text())
    ground=int(np.searchsorted(lower,cold['lower']))
    hit=int(np.searchsorted(lower,red['target']))
    old=None;profiles=[]
    control_path=d/'report.json'
    checks={}
    if control_path.exists():
        measured=json.loads(control_path.read_text())
        for x in measured['controls']:
            group=checks.setdefault(x['lower'],[])
            group.append(x)
    for row,amp in zip(rows,amps):
        rates=rate(frequency,amp+harmonic)
        r0=rates[ground].copy()
        rates[ground]=cold['modified_s_inverse']
        prob=rates/rates.sum(0)
        row.update(total_with_exact_cold_s_inverse=rates.sum(0).tolist(),
            raw_cold_s_inverse=r0.tolist(),near_688_s_inverse=rates[hit].tolist(),
            previous_prefix_branching_tv=(None if old is None else (.5*abs(prob-old).sum(0)).tolist()))
        independent=[]
        for k,controls in sorted(checks.items()):
            controls=sorted(controls,key=lambda x:x['coefficient_norm_loss'])
            idx=int(np.searchsorted(lower,k))
            if idx>=len(lower) or int(lower[idx])!=k:
                raise ValueError('Independent control outside the source column')
            best=controls[0]
            expected=np.array(best['modified_s_inverse'])
            if k==red['target']:
                expected=np.array([np.mean(v) for v in red['line_controls'][-1]['ranked_rate_interval_s_inverse']])
            # Previously computed controls other than the cold line are often
            # coefficient-converged estimates, not exact full-vector rates.
            independent.append(dict(lower=int(k),frequency_cm=float(frequency[idx]),
                prefix_s_inverse=rates[idx].tolist(),control_s_inverse=expected.tolist(),
                absolute_difference_s_inverse=abs(rates[idx]-expected).tolist(),
                norm_loss=best['coefficient_norm_loss']))
        row['independent_controls']=independent
        row['checked_absolute_error_fraction']=(np.sum(
            [q['absolute_difference_s_inverse'] for q in independent],axis=0)/rates.sum(0)).tolist()
        profiles.append(rates)
        old=prob
    report=dict(identity=ident,source=source,states=len(e),channels=len(lower),
                total_exact_inventory=int(counts.sum()),ranked_partners=config['partners'],
                selected_contacts=contacts,prefixes=rows,complete=False,
                exact_audited_wave_control=a.audited_control,
                scope='Incomplete action diagnostic; ranked correction paired with the same baseline terms, exact harmonic and cold')
    if a.first_order_control is not None:
        report['first_order_control_sha256']=sha(a.first_order_control)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.profiles is not None:
        a.profiles.parent.mkdir(parents=True,exist_ok=True)
        save(a.profiles,identity=ident,source=source,lower=lower,frequency_cm=frequency,
             diagnostic_rates_s_inverse=np.asarray(profiles),source_rows=np.asarray([r['source_rows'] for r in rows]))
    atomic(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
