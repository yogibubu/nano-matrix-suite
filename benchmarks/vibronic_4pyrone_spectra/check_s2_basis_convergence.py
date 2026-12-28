"""Compare saved four-line S2 basis controls, matching states by full overlap.

No new eigensolve or electronic point. Run on verified Oracle, where the
checkpoints reside. Absolute origins, intervals and FC+HT strengths are checked
separately; low-window convergence never implies full-spectrum closure.
"""
import json
from pathlib import Path
import socket
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path('/local/scratch/home/enzo/matrix_jobs/vibronic_4pyrone_S2_TDA_path_20261028/complete-conditional-bath-v4')


def compare(old,new,optical_old,optical_new):
    a,b=np.load(old),np.load(new)
    na,nb=a['inversion_basis'].shape[1],b['inversion_basis'].shape[1]
    shared=min(len(a['inversion_basis']),len(b['inversion_basis']))
    core=b['inversion_basis'][:shared].conj().T@a['inversion_basis'][:shared]
    ua=np.einsum('ab,bnk->ank',core,a['vectors'].reshape(na,-1,4))
    lookup={tuple(word):i for i,word in enumerate(b['bath_occupations'])}
    if not all(tuple(word) in lookup for word in a['bath_occupations']):
        raise ValueError('New basis does not contain the old bath words')
    indices=[lookup[tuple(word)] for word in a['bath_occupations']]
    ub=b['vectors'].reshape(nb,-1,4)[:,indices,:]
    overlaps=abs(ua.reshape(-1,4).conj().T@ub.reshape(-1,4))
    rows,cols=linear_sum_assignment(-overlaps)
    if not np.array_equal(rows,np.arange(4)):raise ValueError('Incomplete state match')
    ea=a['energies_cm'];eb=b['energies_cm'][cols]
    shifts=eb-ea;gaps=(eb-eb[0])-(ea-ea[0])
    result=dict(old=str(old.relative_to(ROOT)),new=str(new.relative_to(ROOT)),
        state_assignment=cols.tolist(),absolute_state_overlap_matrix=overlaps.tolist(),
        minimum_matched_overlap=float(min(overlaps[rows,cols])),
        absolute_line_changes_cm=shifts.tolist(),excitation_interval_changes_cm=gaps.tolist(),
        absolute_lines_within_1cm=bool(max(abs(shifts))<1),
        intervals_within_1cm=bool(max(abs(gaps))<1),optical_completed=False,passed=False)
    if optical_old.exists() and optical_new.exists():
        def strength(path,name):
            cases=json.loads(path.read_text())['cases']
            row=next(c for c in cases if c['checkpoint']==name)
            if not row['passed']:raise ValueError('Optical transfer is not qualified')
            return np.array(row['strengths']['FCHT'])
        sa=strength(optical_old,old.name);sb=strength(optical_new,new.name)[cols]
        if min(sa)<=0:raise ValueError('Positive selected FC+HT strengths required')
        change=(sb-sa)/sa
        result.update(optical_completed=True,relative_FCHT_strength_changes=change.tolist(),
            strengths_within_1percent=bool(max(abs(change))<.01))
        result['passed']=bool(result['minimum_matched_overlap']>.8 and
            result['absolute_lines_within_1cm'] and result['intervals_within_1cm'] and
            result['strengths_within_1percent'])
    return result


def main():
    if socket.getfqdn()!='oracle.sns.it':raise RuntimeError('Verified Oracle required')
    base=('variational-v1',3,24,'optical-bath3-v1')
    fourth=('variational-warm-v1',4,24,'optical-bath4-warm-v1')
    primitive=('basis-primitive128-q320-v1',3,24,None)
    contracted=('basis-contracted32-bath4-v1',4,32,None)
    weighted=[('basis-weighted-'+label+'-v1',q,24,None) for label,q in
        [('q5-E3000',5),('q6-E3000',6),('q6-E4000',6)]]
    def paths(case):
        directory,q,active,optical=case
        return (ROOT/directory/f'active{active}-bath{q}.npz',
            ROOT/(optical or f'optical-bath{q}-{directory}')/'result.json')
    controls=[];pending=[]
    for label,old,new in [('primitive-and-quadrature',base,primitive),
            ('contracted-inversion',fourth,contracted),('full-shell-3-to-4',base,fourth)]+[
            ('weighted-'+str(i),a,b) for i,(a,b) in enumerate(zip([fourth]+weighted,weighted))]:
        a,oa=paths(old);b,ob=paths(new)
        if not a.exists() or not b.exists():pending.append(label);continue
        controls.append(dict(control=label,**compare(a,b,oa,ob)))
    result=dict(host=socket.getfqdn(),controls=controls,pending_controls=pending,
        energy_tolerance_cm=1,intensity_relative_tolerance=.01,
        full_spectrum_convergence_claimed=False,new_electronic_points=0,new_eigensolves=0)
    out=ROOT/'basis-convergence.json';out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
