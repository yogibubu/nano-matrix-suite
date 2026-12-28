"""Collect completed molecular records without restarting any calculation."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
from full_metric_benchmark_common import require_compute_host


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();host=require_compute_host()
    def read(path):return json.loads(path.read_text())
    outer=read(a.run/'hdo_outer/hdo_full_metric_producer.json')
    hdo=read(a.run/'hdo/hdo_full_metric_producer.json')
    ref=read(a.campaign/'full_metric_reference/fine_middle_g36_v64_c64_lines.json')
    products=[]
    for r in hdo['products']:
        deltas=[]
        for old in ref['lines']:
            if old['lower_J']!=0:continue
            new=next(x for x in r['lines'] if x['upper_vibration']==old['vib_root'] and x['upper_level']==old['upper_level'] and x['lower_level']==old['lower_level'])
            deltas.append(dict(upper_vibration=old['vib_root'],upper_level=old['upper_level'],
                frequency_error_cm=new['frequency_cm']-old['frequency_cm'],relative_strength_error=new['strength_D2']/old['strength_D2']-1))
        products.append(dict(total_quanta=r['total_quanta'],basis_count=r['basis_count'],
            first8_origin_errors_cm=r['first8_origin_errors_cm'],line_errors=deltas,
            maximum_line_frequency_error_cm=max(abs(d['frequency_error_cm']) for d in deltas),
            maximum_relative_line_strength_error=max(abs(d['relative_strength_error']) for d in deltas)))
    directory=a.run/'h2co'
    names=['normal_pairs_h2co_N4_p18_s701','normal_pairs_h2co_N4_p18_s703',
        'normal_pairs_h2co_N4_p20_s701','normal_pairs_h2co_N6_p20_s701',
        'normal_pairs_h2co_N6_p20_s703','normal_pairs_wide_h2co_N6_p18_s701',
        'normal_pairs_wide_h2co_N6_p20_s701','normal_pairs_wide_g26_h2co_N6_p18_s701']
    records={name:read(directory/(name+'.json')) for name in names}
    def difference(left,right):
        delta=(np.array(records[right]['origins_cm'])-records[left]['origins_cm'])[1:5]
        return dict(first=left,second=right,first4_excitation_changes_cm=delta.tolist(),maximum_cm=float(np.max(abs(delta))))
    controls=dict(
        independent_replicas=difference(names[3],names[4]),
        product_basis_210_to_924=difference(names[2],names[3]),
        domain_expansion=difference(names[3],names[6]),
        primitive_grid_22_to_26_at_fixed_samples=difference(names[5],names[7]),
        quadrature_262144_to_1048576=difference(names[5],names[6]))
    tests=(a.run/'tests.log').read_text()
    match=re.search(r'(\d+) passed',tests)
    passed=bool(outer['passed'] and products[-1]['maximum_line_frequency_error_cm']<1e-5
        and products[-1]['maximum_relative_line_strength_error']<1e-6 and match)
    source_root=a.run/'packages'
    files=[source_root/'matrix-trinity/src/matrix_trinity/full_metric_weak_form.py',
        source_root/'matrix-rovib/src/matrix_rovib/full_metric_rovib.py']
    result=dict(schema='matrix.full_metric_weak_form.validation.v1',date='2026-11-20',execution_host=host,
        implementation_and_hdo_validation_passed=passed,unit_and_regression_tests_passed=int(match.group(1)) if match else None,
        tests_log_sha256=hashlib.sha256(tests.encode()).hexdigest(),
        implementation_sha256={str(f.relative_to(source_root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        hdo_adopted_outer_checkpoint=dict(source=outer['source_reference'],errors=outer['errors'],line_errors=outer['line_differences']),
        hdo_independent_contracted_products=products,
        larger_molecule=dict(molecule='H2CO',modes=6,reference=read(directory/'reference.json'),
            controls=controls,records=records,all_modes_participate=True,dipole_surface_supplied=False,
            status='completed six-mode scalability/convergence pilot; not a fully converged molecular IR prediction',
            limitations=['no DMS in this archived PES','basis and domain shifts near 1 cm-1 remain for the four lowest excitations',
                         'replica differences are observed controls, not confidence intervals',
                         'WHB2017/POTLIB PES test, not a new revDSD/3F12- spectrum']),
        checkpoints_preserved=str(a.run),new_electronic_jobs=0,effective_h31_added=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print('VALIDATION',passed,'TESTS',result['unit_and_regression_tests_passed'],'H2CO CONTROLS',controls)
    if not passed:raise SystemExit('Implementation/HDO acceptance conditions failed')

if __name__=='__main__':main()
