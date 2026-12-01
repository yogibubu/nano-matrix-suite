#!/usr/bin/env python3
"""Describe any saved LAM fit without changing its data, model or parameters."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr


def analyze(request, result, linearization):
    observations = {r['label']:r for r in request['observations']}
    rows = result['comparisons']
    if len(observations) != len(rows) or {r['label'] for r in rows} != set(observations):
        raise ValueError('request/result observation labels differ or are not unique')
    for r in rows:
        o=observations[r['label']]
        if r['observed_MHz'] != o['frequency_MHz'] or r['role'] != o.get('role','training'):
            raise ValueError('request/result observation values or roles differ')
    errors=np.array([r['calculated_minus_observed_MHz'] for r in rows])
    standardized=np.array([r['standardized_residual'] for r in rows])
    training=np.array([r['role']=='training' for r in rows])
    jupper=np.array([observations[r['label']]['upper']['J'] for r in rows])
    def summary(indices):
        e=errors[indices]*1000.;z=standardized[indices]
        return dict(count=len(e),mean_kHz=float(np.mean(e)),rms_kHz=float(np.sqrt(np.mean(e*e))),
                    maximum_absolute_kHz=float(np.max(abs(e))),mean_standardized=float(np.mean(z)),
                    rms_standardized=float(np.sqrt(np.mean(z*z))),count_beyond_3sigma=int(np.sum(abs(z)>3)))
    groups={}
    for key in ('role','upper_J','upper_Ka','symmetry_pair','delta_J'):
        buckets={}
        for i,r in enumerate(rows):
            o=observations[r['label']];lo,up=o['lower'],o['upper']
            value={'role':r['role'],'upper_J':up['J'],'upper_Ka':up.get('Ka'),
                   'symmetry_pair':f"{lo.get('lam_symmetry')}->{up.get('lam_symmetry')}",
                   'delta_J':up['J']-lo['J']}[key]
            buckets.setdefault(str(value),[]).append(i)
        groups[key]={key:summary(indices) for key,indices in buckets.items()}
    variables=result['variables'];names=[v['name'] for v in variables]
    covariance=np.asarray(result['covariance']);correlation=np.asarray(result['correlation'])
    pairs=sorted((dict(first=names[i],second=names[k],correlation=float(correlation[i,k]))
                  for i in range(len(names)) for k in range(i+1,len(names))),key=lambda r:-abs(r['correlation']))
    jac=linearization['jacobian'];n=int(linearization['data_count'])
    if n!=int(np.sum(training)) or jac.shape[1]!=len(names):
        raise ValueError('linearization dimensions differ from the fit')
    modes={}
    for label,matrix in (('training',jac[:n]),('augmented',jac)):
        norms=np.linalg.norm(matrix,axis=0);scaled=matrix/np.where(norms>0,norms,1.)
        _,singular,vh=np.linalg.svd(scaled,full_matrices=False)
        modes[label]=dict(singular_values=singular.tolist(),column_norms=norms.tolist(),
            condition_number=float(singular[0]/singular[-1]) if singular[-1]>0 else None,
            weakest_directions=[dict(singular_value=float(singular[-k]),
                dominant_components=[dict(parameter=names[i],component=float(vh[-k,i]))
                                     for i in np.argsort(abs(vh[-k]))[::-1][:6]]) for k in range(1,min(4,len(names))+1)])
    shifts=[]
    bypath={v['path']:v for v in variables}
    for predicate in result.get('predicates',[]):
        v=bypath[predicate['path']]
        shifts.append(dict(parameter=v['name'],path=v['path'],qm_value=predicate['value'],
            qm_sigma=predicate['sigma'],fitted_value=v['value'],conditional_standard_error=v['standard_error'],
            shift_in_qm_sigma=predicate['standardized_residual'],source=predicate['source']))
    trends={}
    for role in ('training','validation'):
        mask=np.array([r['role']==role for r in rows])
        if mask.sum()>2 and len(np.unique(jupper[mask]))>1:
            trends[role]=dict(count=int(mask.sum()),spearman_residual_vs_J=float(spearmanr(jupper[mask],errors[mask]).statistic))
    return dict(schema='matrix.lock.lam_fit_residual_analysis.v1',status=result['status'],
        overall=summary(np.arange(len(rows))),groups=groups,J_trends=trends,
        largest_standardized_residuals=[dict(rows[i],upper_J=int(jupper[i])) for i in np.argsort(abs(standardized))[::-1][:12]],
        strongest_correlations=pairs[:20],count_correlations_above_095=sum(abs(p['correlation'])>.95 for p in pairs),
        qm_to_fit=shifts,weak_modes=modes,
        parameter_uncertainties=[dict(parameter=v['name'],value=v['value'],conditional_standard_error=v['standard_error'],
             relative_standard_error=(v['standard_error']/abs(v['value']) if v['value'] else None)) for v in variables],
        covariance_symmetry_max=float(np.max(abs(covariance-covariance.T))),
        interpretation='Descriptive diagnostics, with no refit or automated parameter deletion. Covariances are conditional on the declared model, weights, priors and QM predicates. A full numerical rank does not imply small individual errors. Validation was inspected during development and is not a new prospective test; no independent-error significance claim is made for shared-level transitions.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('request','result','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--linearization',type=Path);p.add_argument('--figure',type=Path)
    a=p.parse_args();request=json.loads(a.request.read_text());result=json.loads(a.result.read_text())
    linearization=a.linearization or Path(result['linearization']['path'])
    with np.load(linearization) as data:report=analyze(request,result,data)
    report['source']={key:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                      for key,path in (('request',a.request),('result',a.result),('linearization',linearization))}
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    if a.figure:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        observations={r['label']:r for r in request['observations']};fig,axes=plt.subplots(1,2,figsize=(8,3.1))
        extent=max(5.,float(np.ceil(max(abs(r['standardized_residual']) for r in result['comparisons']))))
        for role,color,marker in (('training','#1765a6','o'),('validation','#b94b22','x')):
            rows=[r for r in result['comparisons'] if r['role']==role]
            if not rows:continue
            j=[observations[r['label']]['upper']['J'] for r in rows]
            e=[1000*r['calculated_minus_observed_MHz'] for r in rows]
            axes[0].scatter(j,e,s=11,alpha=.5,color=color,marker=marker,label=role.title())
            axes[1].hist([r['standardized_residual'] for r in rows],bins=np.linspace(-extent,extent,41),
                         histtype='step',density=True,color=color,label=role.title())
        axes[0].axhline(0,color='.4',lw=.6);axes[0].set(xlabel=r'Upper-state $J$',ylabel='Calculated − observed (kHz)')
        axes[1].set(xlabel=r'Residual / $\sigma$',ylabel='Probability density')
        for ax in axes:ax.legend(frameon=False,fontsize=8)
        fig.tight_layout();fig.savefig(a.figure);plt.close(fig)
    print(json.dumps(dict(status=report['status'],overall=report['overall'],groups=report['groups']['role'],qm_to_fit=report['qm_to_fit'],correlations=report['strongest_correlations'][:4]),indent=2))


if __name__=='__main__':main()
