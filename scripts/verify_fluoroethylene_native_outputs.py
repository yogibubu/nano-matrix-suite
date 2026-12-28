"""Cross-check native Gaussian text E/forces against checkpoint E/gradient."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
from full_metric_benchmark_common import require_compute_host
from matrix_gaussian.fchk import read_gaussian_fchk_point_result


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign
    original=json.loads((root/'vpt2_acquisition_plan.json').read_text())
    extension=json.loads((root/'proposed_mixed_completion.json').read_text())
    points=[row for row in original['points'] if row['role']!='reference']+extension['points']
    results=[]
    pattern=r'^\s*\d+\s+\d+\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*$'
    for point in points:
        name=point['name'];text=(root/(name+'.log')).read_text(errors='replace')
        if 'Normal termination of Gaussian' not in text[-4000:]:raise ValueError('unfinished source job '+name)
        energies=re.findall(r'E\(revDSDPBEP86D3\)\s*=\s*([-+0-9.DEded]+)',text)
        if not energies:raise ValueError('native double-hybrid total energy missing '+name)
        energy=float(energies[-1].replace('D','E').replace('d','e'))
        orientation=text.split('Input orientation:')[-1].split('Standard orientation:')[0]
        coords=re.findall(r'^\s*\d+\s+\d+\s+\d+\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*$',orientation,re.M)[:6]
        forces=re.findall(pattern,text.split('Forces (Hartrees/Bohr)')[-1],re.M)[:6]
        if len(coords)!=6 or len(forces)!=6:raise ValueError('unambiguous native input frame/forces required '+name)
        source=np.array(coords,float);force=np.array(forces,float)
        f=read_gaussian_fchk_point_result(root/(name+'.fchk'));target=f.cartesian_coordinates_bohr
        u,_,vt=np.linalg.svd((source-source.mean(0)).T@(target-target.mean(0)))
        rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
        gradient=f.cartesian_gradient_hartree_per_bohr.reshape(6,3)@rotation.T
        # Input coordinates have only six decimals in the text; their rounded
        # alignment slightly limits this independent text-format comparison.
        error=float(np.max(abs(gradient+force)))
        results.append(dict(name=name,total_energy_text_minus_fchk_hartree=energy-f.total_energy_hartree,
            maximum_gradient_plus_native_force_hartree_bohr=error))
    maximum_e=max(abs(row['total_energy_text_minus_fchk_hartree']) for row in results)
    maximum_g=max(row['maximum_gradient_plus_native_force_hartree_bohr'] for row in results)
    passed=bool(maximum_e<1e-10 and maximum_g<2e-8)
    report=dict(host=host,passed=passed,independent_native_text_points=len(results),
        maximum_energy_difference_hartree=maximum_e,maximum_gradient_difference_hartree_bohr=maximum_g,
        points=results,scope='text/FCHK energy, sign, atom order and rotation-frame consistency; no assertion about the electronic engine accuracy')
    (root/'native_output_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('NATIVE TEXT/FCHK CHECK',passed,'points',len(results),'max E',maximum_e,'max G',maximum_g,flush=True)
    if not passed:raise SystemExit('native output cross-check failed')


if __name__=='__main__':main()
