"""Independent dense-exponential check of saved retained contact generators."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.linalg import expm
from full_metric_benchmark_common import require_compute_host


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,required=True);a=p.parse_args();host=require_compute_host();rows=[]
 for chart in ('rectilinear','curvilinear'):
  for j in (1,3):
   raw=np.load(a.directory/f'{chart}_reference_stage_J{j}.npz')['orders'];final=np.load(a.directory/f'{chart}_A_Ir_final_J{j}.npz');h=final['orders'];S=final['second_generator'];errors=[]
   for value in (.2,.1,.05):
    u=expm(value**2*S);exact=u.conj().T@sum(value**k*v for k,v in enumerate(raw))@u
    approx=sum(value**k*v for k,v in enumerate(h));errors.append(float(np.max(abs(exact-approx))))
   ratios=[errors[i]/errors[i+1] for i in range(2)]
   if min(ratios)<7.5 or max(ratios)>8.5:raise ValueError(('contact truncation does not scale cubically',chart,j,errors,ratios))
   rows.append(dict(chart=chart,J=j,lambda_values=[.2,.1,.05],max_matrix_errors_cm=errors,error_ratios=ratios))
 result=dict(host=host,method='independent SciPy dense exponential, compared to order-two owner transform',passed=True,rows=rows,
  operator_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.directory.glob('*A_Ir_final_J*.npz')})
 (a.directory/'independent_contact_check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
