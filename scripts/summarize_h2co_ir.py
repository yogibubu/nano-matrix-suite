"""Compact reproducibility record and distinct H2CO error controls (remote only)."""
from pathlib import Path
import argparse
import hashlib
import json
from full_metric_benchmark_common import require_compute_host,REPO


def main():
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();host=require_compute_host();root=a.campaign
    names=dict(basis4='h2co_ir_N4_p18_s701_dcv2',sample18='h2co_ir_N6_p18_s701_dcv2',
        replica18='h2co_ir_N6_p18_s703_dcv2',sample20='h2co_ir_N6_p20_s701_dcv2',
        wide18='h2co_ir_N6_p18_s701_wide_dcv2')
    direct={key:json.loads((root/(name+'_direct.json')).read_text()) for key,name in names.items()}
    def compare(left,right):
        lookup={(r['upper_vibration'],r['upper_level']):r for r in right['lines']}
        rows=[]
        for r in left['lines']:
            key=(r['upper_vibration'],r['upper_level'])
            if key not in lookup or r['strength_D2']<1e-8:continue
            other=lookup[key]
            rows.append(dict(upper_vibration=key[0],upper_level=key[1],
                frequency_change_cm=other['frequency_cm']-r['frequency_cm'],
                relative_strength_change=other['strength_D2']/r['strength_D2']-1))
        low=[r for r in rows if r['upper_vibration']<=4]
        return dict(lines=rows,first_four_max_frequency_change_cm=max(abs(r['frequency_change_cm']) for r in low),
            first_four_max_relative_strength_change=max(abs(r['relative_strength_change']) for r in low),
            all_lines_max_frequency_change_cm=max(abs(r['frequency_change_cm']) for r in rows),
            all_lines_max_relative_strength_change=max(abs(r['relative_strength_change']) for r in rows))
    controls={key:compare(direct[left],direct[right]) for key,left,right in [
        ('basis_210_to_924','basis4','sample18'),('samples_18_to_20','sample18','sample20'),
        ('independent_replicas_power18','sample18','replica18'),('expanded_box_power18','sample18','wide18')]}
    adaptive={}
    for key in ('sample18','sample20'):
        s=json.loads((root/(names[key]+'_coupled_summary.json')).read_text())
        # Preserve every iteration's metrics/counts in the compact record.
        # Full state lists and target energies remain in named checkpoints.
        for c in s['cases']:
            for space in c['spaces']:
                for item in space['iterations']:
                    for name in ('promoted_states','resonance_promoted_states'):
                        item[name+'_count']=len(item.pop(name))
                    item.pop('energies_cm')
        adaptive[key]=s
    paths=[REPO/'scripts'/name for name in ['h2co_published_dipole.py','qualify_h2co_published_dipole.py',
        'validate_full_metric_h2co_ir.py','validate_coupled_adaptive_h2co_ir.py','analyze_h2co_ir.py','summarize_h2co_ir.py']]
    paths+=[REPO/'packages/matrix-pdvci/src/matrix_pdvci'/name for name in ['grouped.py','targeted.py','effective.py']]
    result=dict(date='2026-11-20',host=host,
        dipole_qualification=json.loads((root/'dipole_qualification.json').read_text()),
        numerical_model='WHB2017/POTLIB PES plus unchanged AYTY2015 journal supplementary DMS; no new QM',
        direct=direct,controls=controls,adaptive_coupled=adaptive,
        raw_provenance={key:json.loads((root/(name+'_raw.json')).read_text()) for key,name in names.items()},
        source_sha256={str(path.relative_to(REPO)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        regression_tests=dict(passed=55,log='h2co_ir_tests.log',overlap_with_earlier_suites=True),
        checkpoints=str(root.resolve()),
        scope='complete finite-candidate adaptive rovibrational validation; low-band HW/H31 diagnostics; CH-region strengths remain basis/domain sensitive; no converged experimental-spectrum or speedup claim')
    assert result['dipole_qualification']['passed']
    assert all(s['passed'] for s in adaptive.values())
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    for key,value in controls.items():print(key,{k:v for k,v in value.items() if k!='lines'})
    for key,value in direct.items():
        print(key,'H31 low',[(r['upper_vibration'],100*r['bare_H31_removed_relative_strength_change'])
            for r in value.get('bare_H31',{}).get('line_sensitivities',[]) if r['upper_vibration']<=4])


if __name__=='__main__':main()
