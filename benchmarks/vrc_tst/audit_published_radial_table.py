"""Check a published radial coefficient against its tabulated fitted energies.

This lightweight source audit acquires no geometries or electronic points.
It records an inferred effective unit separately from printed source units.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def audit(case_path, text_path, table):
    case=json.loads(case_path.read_text())
    text=text_path.read_text()
    section=text.split('Table '+table+':',1)[1].split('\f',1)[0]
    rows=[]
    for line in section.splitlines():
        match=re.match(r'^\s*(\d+\.\d+)\s+([-−]?\d+\.\d+)\s+([-−]?\d+\.\d+)',line)
        if not match:
            continue
        radius,quantum,fitted=[float(t.replace('−','-')) for t in match.groups()]
        if radius<.5:
            continue
        raw=-sum(c/radius**p for c,p in zip(case['coefficients_hartree_angstrom_n'],case['powers']))
        rows.append(dict(radius_angstrom=radius,published_quantum_kj_mol=quantum,
            published_fit_kj_mol=fitted,raw_coefficient_evaluation=raw,
            effective_hartree_prediction_kj_mol=raw*2625.4996394799))
    if not rows:
        raise ValueError('no radial rows found in the declared source table')
    rms=lambda values:math.sqrt(sum(v*v for v in values)/len(values))
    return dict(case=case['id'],source_table=table,
        source_text_sha256=hashlib.sha256(text_path.read_bytes()).hexdigest(),
        source_pdf_sha256=case['reference_si_sha256'],
        printed_coefficient_units='kJ mol^-1 angstrom^n',
        inferred_effective_coefficient_units='hartree angstrom^n',
        inference_basis='comparison with published fitted-energy column at rounded distances',
        rms_as_printed_kj_mol=rms([r['raw_coefficient_evaluation']-r['published_fit_kj_mol'] for r in rows]),
        rms_with_effective_hartree_units_kj_mol=rms([r['effective_hartree_prediction_kj_mol']-r['published_fit_kj_mol'] for r in rows]),
        published_quantum_to_fit_rms_kj_mol=rms([r['published_quantum_kj_mol']-r['published_fit_kj_mol'] for r in rows]),
        tabulated_interval_angstrom=[rows[0]['radius_angstrom'],rows[-1]['radius_angstrom']],
        geometrically_normalized_interval_angstrom=case['published_radial_limits_angstrom'],
        relaxed_scan_geometries_available=False,rigid_path_correspondence_established=False,
        calibrated_multidimensional_field_authorized=False,rows=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',type=Path);parser.add_argument('text',type=Path)
    parser.add_argument('table');parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(audit(args.case,args.text,args.table),indent=2)+'\n')
