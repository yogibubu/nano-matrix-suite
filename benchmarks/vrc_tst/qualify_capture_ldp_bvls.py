"""Synthetic qualification of native BVLS for the same whitened capture QP.

No molecular fit or new PES is run. Lawson--Hanson LDP reduces
min ||z||²/2 subject to A z >= b to one nonnegative least-squares problem.
Only the existing SciPy BVLS backend is used; every inequality is rechecked.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
from two_molecular_reactions import host_identity


def least_distance_bvls(a,b,maxiter=500):
    from matrix_kinetics.capture_constrained_global import constraint_residuals
    a=np.asarray(a,float);b=np.asarray(b,float);n=a.shape[1]
    scale=abs(a).max(1)
    if np.any((scale==0)&(b>0)):raise ValueError('incompatible zero constraint')
    scale=np.where(scale>0,scale,1.);g=a/scale[:,None];h=b/scale
    e=np.vstack((g.T,h));f=np.r_[np.zeros(n),1.]
    norms=np.linalg.norm(e,axis=0);norms=np.where(norms>0,norms,1.)
    result=lsq_linear(e/norms,f,bounds=(0.,np.inf),method='bvls',tol=1e-13,max_iter=maxiter)
    lam=result.x/norms;delta=float(1.-h@lam);residual=e@lam-f
    report=dict(success=bool(result.success),iterations=int(result.nit),message=str(result.message),
        denominator=delta,nnls_optimality=float(result.optimality),nnls_residual=float(np.linalg.norm(residual)),
        coefficients_pruned=0,inequalities=len(b),variables=n,
        no_molecular_fit=True,method='Lawson-Hanson LDP with scipy.optimize.lsq_linear BVLS')
    error_bound=32*np.finfo(float).eps*(1.+abs(h*lam).sum())
    if delta<=error_bound:
        report.update(numerically_converged=False,state='NO_STABLE_PRIMAL_RECOVERY',
            dual_nonnegative=bool(np.all(lam>=0)),farkas_direction_norm=float(np.linalg.norm(g.T@lam)),
            farkas_positive_bound=float(h@lam))
        return None,report
    x=(g.T@lam)/delta;dual=(lam/delta)/scale
    checked=constraint_residuals(a,b,x,x,dual,0)
    report.update(checked,state='PRIMAL_RECOVERED',solution=x.tolist())
    report['numerically_converged']=bool(result.success and checked['numerically_converged'])
    return x,report


def run(output):
    host=host_identity();rows=[]
    fixtures=[('two_positive_bounds',np.eye(2),np.array([1.,2.]),np.array([1.,2.])),
              ('small_coefficients',np.array([[1e-12]]),np.array([2e-12]),np.array([2.]))]
    rng=np.random.default_rng(42);extra=abs(rng.normal(size=(80,2)));truth=np.array([1.,2.])
    a=np.vstack((np.tile(np.eye(2),(20,1)),extra));b=np.r_[np.tile(truth,20),extra@truth-.1]
    fixtures.append(('redundant_active_constraints',a,b,truth))
    for name,a,b,truth in fixtures:
        x,report=least_distance_bvls(a,b)
        report.update(case=name,expected_error=float(abs(x-truth).max()) if x is not None else None)
        report['passed']=bool(report['numerically_converged'] and report['expected_error']<1e-8)
        rows.append(report)
    _,bad=least_distance_bvls(np.array([[1.],[-1.]]),np.array([1.,0.]))
    bad.update(case='incompatible_inequalities',passed=bool(bad['state']=='NO_STABLE_PRIMAL_RECOVERY' and bad['farkas_direction_norm']<1e-8 and bad['farkas_positive_bound']>0))
    rows.append(bad)
    record=dict(host=host,passed=all(r['passed'] for r in rows),cases=rows,
        source='https://netlib.org/lawson-hanson/all',new_qm=0,molecular_fit_started=False)
    output.write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);args=p.parse_args();run(args.output)
