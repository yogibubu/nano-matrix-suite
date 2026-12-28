"""Summarize saved remote solver outputs; no numerical solve is performed."""
import json
from pathlib import Path
import re
root=Path(__file__).resolve().parent
old=json.loads((root/'baseline.json').read_text())
new=json.loads((root/'optimized.json').read_text())
frequency=max(abs(a[key]-b[key])*1e6 for a,b in zip(old['lines'],new['lines'],strict=True)
              for key in ('nu_A_MHz','nu_E_MHz','nu_Eminus_MHz'))
def peak(name):
    return int(re.search(r'Maximum resident set size \(kbytes\): (\d+)',
                         (root/(name+'.time')).read_text()).group(1))/1024**2
record=dict(host=old['identity']['host'], threads=16, geometry='methoxyacetaldehyde',
    baseline_internal_seconds=old['timings']['internal_solve_seconds'],
    optimized_internal_seconds=new['timings']['internal_solve_seconds'],
    baseline_rotation_seconds=old['timings']['rotation_seconds'],
    optimized_rotation_seconds=new['timings']['rotation_seconds'],
    baseline_peak_GiB=peak('baseline'), optimized_peak_GiB=peak('optimized'),
    maximum_line_difference_Hz=frequency,
    ground_gap_difference_Hz=abs(old['gap_MHz']-new['gap_MHz'])*1e6,
    electronic_jobs=0, passed=bool(frequency<1 and abs(old['gap_MHz']-new['gap_MHz'])*1e6<1))
record['memory_reduction_percent']=100*(1-record['optimized_peak_GiB']/record['baseline_peak_GiB'])
record['internal_speedup']=record['baseline_internal_seconds']/record['optimized_internal_seconds']
(root/'comparison.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
