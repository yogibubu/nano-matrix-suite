"""Check second-order projector compatibility after gap-only replacement.

Verification of a necessary condition, not a proposed HDCPT2 closure.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def coefficients(energies,v,gap_filter):
    n=len(energies); p0=[];p1=[];p2=[]
    for i in range(n):
        p=np.zeros((n,n));p[i,i]=1.
        differences=energies[i]-energies
        inverse=np.zeros(n);mask=np.arange(n)!=i
        inverse[mask]=gap_filter(differences[mask])
        r=np.diag(inverse);r2=r@r
        p0.append(p)
        p1.append(p@v@r+r@v@p)
        p2.append(p@v@r@v@r+r@v@p@v@r+r@v@r@v@p
                  -p@v@p@v@r2-p@v@r2@v@p-r2@v@p@v@p)
    return np.array(p0),np.array(p1),np.array(p2)


def defects(coeff):
    p0,p1,p2=coeff;n=len(p0)
    cross=[]
    for i in range(n):
        for j in range(n):
            error=p0[i]@p2[j]+p1[i]@p1[j]+p2[i]@p0[j]
            if i==j: error-=p2[i]
            cross.append(float(np.linalg.norm(error,'fro')))
    return dict(first_order_completeness=float(np.linalg.norm(sum(p1),'fro')),
                second_order_completeness=float(np.linalg.norm(sum(p2),'fro')),
                second_order_orthogonality=max(cross))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    energies=np.array([0.,2.,5.])
    v=np.array([[0.,.4,0.],[.4,0.,.3],[0.,.3,0.]])
    exact=defects(coefficients(energies,v,lambda d:1/d))
    bounded=defects(coefficients(energies,v,lambda d:d/(d*d+1)))
    assert max(exact.values())<1e-14
    assert bounded['second_order_completeness']>1e-4
    report=dict(schema='matrix.trinity.gap_only_projector_obstruction.v1',
        status='necessary_condition_verified; no new closure derived',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        energies=energies.tolist(),coupling=v.tolist(),
        reciprocal_gap_reference=exact,
        bounded_gap_replacement=dict(filter='d/(d²+1)',defects=bounded),
        required_functional_identity='f(x+y)*(f(x)+f(y))=f(x)*f(y)',
        interpretation='gap-only substitution with otherwise unchanged RS projector formulas fails collective compatibility at second order',
        production_change=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
