"""Check how many external occupations reproduce a frozen column correction."""
import argparse
import json
from pathlib import Path
import socket

import numpy as np
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from diagnose_fixed_column_partners import endpoint_block, linear_rectangle, rate, shift_action
from requalify_cascade import atomic, save, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','case','diagnostic','output'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--compute-host',required=True)
    p.add_argument('--order-output',type=Path,help='Save every ranked external occupation and score')
    args=p.parse_args()
    if socket.gethostname()!=args.compute_host or args.compute_host!='oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    diag=args.diagnostic
    model=args.model/'reference.npz'
    dipole=args.case/'dipole.npz'
    fixed=json.loads((diag/'inputs.json').read_text())['files']
    for path in (model,dipole):
        if sha(path)!=fixed[str(path.resolve())]:
            raise ValueError('Fixed column diagnostic input changed')
    with np.load(model) as ref,np.load(diag/'column_sensitivity.npz') as sensitivity, \
            np.load(diag/'projector_terms.npz') as terms,np.load(dipole) as dip:
        if str(ref['identity'])!=str(sensitivity['identity']):
            raise ValueError('Diagnostic and fixed catalog identities differ')
        states=ref['states']
        source=int(sensitivity['source'])
        lower=sensitivity['lower']
        gap=sensitivity['frequency_cm']
        full=sensitivity['delta_moment_au']
        ext=terms['external']; i=terms['rows']; q=terms['cols']
        coefficient=-(terms['wave']+.5*terms['norm'])
        d1=dip['D1']
        d=linear_rectangle(states,ext,np.r_[d1,d1])
        ids,c,j=endpoint_block(ref,source)
        ket=np.zeros(len(states),complex)
        ket[ids]=np.where(abs(c[:,j])>=1e-12,c[:,j],0.)
        del c
        def operator(take):
            return coo_matrix((coefficient[take],(q[take],i[take])),
                              shape=(len(ext),len(states))).tocsr()
        a=operator(np.ones(len(q),bool))
        norm_a=np.sqrt(np.asarray(abs(a).power(2).sum(1)).ravel())
        aq=abs(a@ket)
        score=np.sqrt(sum((aq*np.sqrt(np.asarray(abs(v).power(2).sum(0)).ravel())
                           +norm_a*abs(v.conj().T@ket))**2 for v in d[:3]))
        order=np.argsort(-score,kind='stable')
        rank=np.empty(len(ext),np.int64);rank[order]=np.arange(len(ext))
        sizes=sorted({min(len(ext),k) for k in (10,50,100,500,1000,2500,5000,10000,20000,len(ext))})
        bare=np.column_stack([shift_action(operator(rank[q]<k),d,ket)[:,:3] for k in sizes])
        projected=bare.copy();down=np.zeros(len(states),bool);down[lower]=True
        for k in range(int(ref['block_count'])):
            ids=ref[f'indices_{k}']; take=np.flatnonzero(down[ids])
            if len(take):
                c=ref[f'c_{k}']
                for l in range(0,len(take),128):
                    js=take[l:l+128];v=c[:,js];v[abs(v)<1e-12]=0
                    projected[ids[js]]=v.conj().T@bare[ids]
        numerical_error=float(np.max(abs(projected[lower,-3:]-full[:,:3]),initial=0))
        np.testing.assert_allclose(projected[lower,-3:],full[:,:3],atol=1e-11,rtol=1e-10)
        full_norm=float(rate(gap,full[:,:3]).sum())
        rows=[]
        for i,k in enumerate(sizes):
            diff=projected[lower,3*i:3*(i+1)]-full[:,:3]
            residual=float(rate(gap,diff).sum())
            rows.append(dict(external_occupations=k,weighted_residual_norm_squared=residual,
                relative_weighted_amplitude_residual=(np.sqrt(residual/full_norm) if full_norm else None)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.order_output is not None:
        args.order_output.parent.mkdir(parents=True,exist_ok=True)
        save(args.order_output,source=source,external_occupations=ext[order],score_au=score[order],
             model_sha256=fixed[str(model.resolve())])
    atomic(args.output,dict(source=source,external=len(ext),ranked=[
        dict(occupation=ext[k].tolist(),score_au=float(score[k])) for k in order[:20]],
        subsets=rows,maximum_full_action_error_au=numerical_error,
        scope='Rank by a per-partner bare-space norm bound; subset residuals tested in the full fixed lower-state eigenbasis'))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
