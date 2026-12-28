"""Fix the occupation-crossover exponent to the user-selected integer six."""
import argparse
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
from fit_static_occupation_law import read,sha,stats
from fit_occupation_crossover import coefficient


def main():
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    assert platform.system()=='Darwin'
    assert subprocess.check_output(['sysctl','-n','hw.model'],text=True).strip()=='Mac15,14'
    fitted_file=args.data/'occupation_crossover.json';fitted=read(fitted_file)
    groups=fitted['descriptors']['I_ND'];anchor=groups['indole'];power=6.
    rows=read(args.data/'statewise_diagnostic_rejected.json')['rows']
    coefficients={g:float(coefficient(d,anchor,power)) for g,d in groups.items()}
    predictions=[]
    for r in rows:
        group=r['lower'].rsplit('/',1)[0];b=coefficients[group]
        value=r['baseline_bos0_ev']+b*sum(r['response_ev'])
        predictions.append(dict(id=r['id'],common_b=b,predicted_ev=value,error_ev=value-r['target_ev']))
    errors=np.array([r['error_ev'] for r in predictions]);weights=np.array([r['weight'] for r in rows])
    np.testing.assert_allclose(coefficients['indole'],.30,rtol=0,atol=1e-14)
    result=dict(request=dict(driver_sha256=sha(Path(__file__)),source_sha256=sha(fitted_file),
                             rows_sha256=sha(args.data/'statewise_diagnostic_rejected.json'),
                             law='b(D)=.20+.10*min(1,(D/Dstar)**6)',power_selected_by='Explicit user instruction: use exponent 6',
                             power_fitting=False,Dstar_calibration='Indole S0/Lb/La 30% anchor retained',double_hybrid_data_used=False),
                host=platform.node(),descriptor='I_ND',Dstar=anchor,power=power,ensemble_coefficients=coefficients,
                training_statistics=stats(errors,weights),predictions=predictions,
                limitation='Integer-power supervised occupation rule. Indole is a calibration anchor, not held out. No independent validation or size-consistency proof. Previously fitted exponent diagnostics remain archived separately.')
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['training_statistics'],indent=2));print(coefficients)


if __name__=='__main__':main()
