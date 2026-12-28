"""Independent spectator test: a stable coupling can hide false detuning."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.linalg import eigh
from full_metric_benchmark_common import require_compute_host,product_configurations
from balanced_rovib_candidates import translated_correlation_space


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host()
    q=np.zeros((13,13))
    for k in range(12):q[k,k+1]=q[k+1,k]=np.sqrt((k+1)/2)
    quartic=np.linalg.matrix_power(q,4)[:7,:7]
    initial=set(map(tuple,product_configurations([7]*3,5)))
    catalogs=[np.arange(7)[:,None] for _ in range(3)];groups=((0,),(1,),(2,))
    targets=[(0,0,0),(1,0,0),(0,2,0)]
    balanced=initial|translated_correlation_space(catalogs,groups,targets,4)
    def analyze(states):
        def level(target):
            available=sorted(row[2] for row in states if row[:2]==target)
            values,u=eigh(bath[np.ix_(available,available)])
            vector=np.zeros(7);vector[available]=u[:,0]
            if vector[0]<0:vector*=-1
            return values[0]+1000*target[0]+500*target[1],vector
        e0,c0=level((0,0));ea,ca=level((1,0));eb,cb=level((0,2))
        coupling=.25*np.dot(ca,cb)
        matrix=np.array([[ea,coupling],[coupling,eb]])
        energies,u=eigh(matrix);strengths=abs(u[0])**2*abs(np.dot(c0,ca))**2
        return dict(basis_size=len(states),bright_origin_cm=ea-e0,dark_origin_cm=eb-e0,
            false_detuning_cm=eb-ea,effective_coupling_cm=coupling,reduced_line_strengths=strengths.tolist())
    cases=[]
    for strength in (25.,100.,200.,400.):
        bath=np.diag(1200*(np.arange(7)+.5))+strength*quartic
        before=analyze(initial);after=analyze(balanced)
        if abs(after['false_detuning_cm'])>1e-9 or abs(after['dark_origin_cm']-1000)>1e-9 or before['false_detuning_cm']< -1e-9:
            raise AssertionError((strength,before,after))
        cases.append(dict(spectator_quartic_cm=strength,unbalanced=before,balanced=after))
    if max(case['unbalanced']['false_detuning_cm'] for case in cases)<.01:
        raise AssertionError('fixtures do not expose the missing spectator correlation')
    report=dict(host=host,passed=True,fixture='uncoupled 1000/500 cm^-1 target modes and 1200 cm^-1 quartic spectator; retained J=1 coupling 0.25 cm^-1',
        cases=cases,illustration_spectator_quartic_cm=400.,
        unbalanced=before,balanced=after,coupling_relative_change=after['effective_coupling_cm']/before['effective_coupling_cm']-1,
        scope='synthetic spectator/retained-channel regression, not a molecular HW or H31 result',electronic_evaluations=0)
    (a.campaign/'balanced_candidate_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
