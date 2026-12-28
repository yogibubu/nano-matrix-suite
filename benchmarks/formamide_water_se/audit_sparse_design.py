"""Remote algebraic identifiability of an origin-anchored even quartic field."""
from pathlib import Path
import json,itertools,os
import numpy as np

def main():
 if os.uname().nodename not in ['Mac.homenet.telecomitalia.it','oracle.sns.it']:raise RuntimeError('Scientific numerical audit is remote only')
 root=Path(os.environ['IA_CAMPAIGN_ROOT']);plan=json.loads((root/'acquisition_plan.json').read_text());points=plan['points']
 q=np.array([p['q'] for p in points if p['role']=='training']);dimension=q.shape[1]
 powers=[p for p in itertools.product(range(5),repeat=dimension) if sum(p)==4]
 orders=[tuple([0]*dimension)]+[tuple(int(i==j) for i in range(dimension)) for j in range(dimension)]+[tuple(int(k==i)+int(k==j) for k in range(dimension)) for i in range(dimension) for j in range(i,dimension)]
 rows=[]
 for x in q:
  for d in orders:
   row=[]
   for p in powers:
    factor=1.
    for pi,di,xi in zip(p,d,x):
     if di>pi:factor=0.;break
     for k in range(di):factor*=pi-k
     factor*=xi**(pi-di)
    row.append(factor)
   rows.append(row)
 A=np.array(rows);singular=np.linalg.svd(A,compute_uv=False);rank=int(np.linalg.matrix_rank(A))
 report=dict(source_budget=plan['QM_budget'],training=len(q),held_out=sum(p['role']=='held_out' for p in points),quartic_coefficients=len(powers),Hermite_design_rank=rank,Hermite_condition=float(singular[0]/singular[-1]),not_a_surface_validation=True,new_QM_for_audit=0)
 (root/'reduced_design_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert rank==len(powers)
if __name__=='__main__':main()
