"""Compare coherent rates and cascade observables in nested selected spaces.

Changes are numerical sensitivity measures within the fixed saved reference;
they do not estimate electronic errors or validate omitted virtual partners.
"""
import argparse
import json
from pathlib import Path
import socket
import numpy as np
from requalify_cascade import atomic


def compare_arrays(old, new):
    e0,e1=old['energies_cm'],new['energies_cm']
    if e0.shape!=e1.shape:raise ValueError('Different root inventories')
    if not np.array_equal(old['initial_population'],new['initial_population']):
        raise ValueError('Different initial preparations')
    if not np.array_equal(old['grid_cm'],new['grid_cm']):raise ValueError('Different spectral grids')
    records=[]
    for m,name in enumerate(('M+E','M')):
        a,b=old['rates_s_inverse'][m],new['rates_s_inverse'][m]
        def rate_summary(mask):
            x,y=a[mask],b[mask];scale=float(y.sum())
            bright=y>max(float(y.max(initial=0.))*1e-6,1e-30)
            return dict(positive_pairs=int(np.count_nonzero(y>0)),
                relative_l1=float(abs(x-y).sum()/scale) if scale else 0.,
                maximum_relative_bright=float(np.max(abs(x[bright]-y[bright])/y[bright],initial=0.)))
        total_a,total_b=a.sum(axis=0),b.sum(axis=0)
        pa=np.divide(a,total_a[None,:],out=np.zeros_like(a),where=total_a[None,:]>0)
        pb=np.divide(b,total_b[None,:],out=np.zeros_like(b),where=total_b[None,:]>0)
        column_tv=.5*abs(pa-pb).sum(axis=0)
        f0,f1=old['photon_profiles'][m],new['photon_profiles'][m]
        p0,p1=f0/f0.sum(),f1/f1.sum()
        cold=np.zeros(a.shape,bool);cold[0,:]=True
        hot=np.triu(np.ones(a.shape,bool),1)&~cold
        records.append(dict(model=name,cold_rates=rate_summary(cold),hot_rates=rate_summary(hot),
            maximum_branching_tv=float(column_tv.max()),
            photon_profile_tv=float(.5*abs(p0-p1).sum()),
            photon_profile_relative_l1=float(abs(f0-f1).sum()/f1.sum())))
    return dict(maximum_energy_change_cm=float(abs(e0-e1).max(initial=0.)),models=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coarse',type=Path,required=True);p.add_argument('--fine',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--compute-host',required=True)
    a=p.parse_args()
    if socket.gethostname()!=a.compute_host or a.compute_host!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    reports=[json.loads((d/'report.json').read_text()) for d in (a.coarse,a.fine)]
    if reports[0]['reference_identity']!=reports[1]['reference_identity']:raise ValueError('Different full reference')
    with np.load(a.coarse/'cascade.npz') as x,np.load(a.fine/'cascade.npz') as y:
        result=compare_arrays(x,y)
    for i,item in enumerate(result['models']):
        s0,s1=(r['summary'][i] for r in reports)
        for key in ('resolved_photons_per_preparation','mean_time_until_terminal_or_unresolved_s'):
            item[key]=dict(coarse=s0[key],fine=s1[key],relative_change=s0[key]/s1[key]-1.)
    result.update(reference_identity=reports[0]['reference_identity'],
        coarse=str(a.coarse),fine=str(a.fine),
        virtual_support_policies=[r.get('virtual_support_policy','guarded') for r in reports],
        scope='Selected-space sensitivity within a fixed effective property partition; no global support certificate')
    atomic(a.output,result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
