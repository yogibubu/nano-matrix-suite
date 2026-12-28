"""Apply numerical checks to the saved molecular comparison without a solve."""
def verify(record):
    full=record['runs']['full']; optimized=record['runs']['sectors']
    # The peak follows from the saved fixed-basis absolute/relative error pair.
    fixed=record['fixed_eigenvectors']
    fraction=fixed['max_strength_error_relative_to_peak']
    peak=fixed['max_strength_absolute_error']/fraction if fraction else 1.
    spans=record['projector_strengths']; raw=record['raw_eigenvector_lines']
    checks=dict(
        frequencies=record['level_maximum_error_Hz']<1 and raw['max_frequency_error_Hz']<1,
        dipoles=record['dipole_maximum_error_au']<1e-10,
        fixed_basis_strength=fixed['max_strength_absolute_error']<1e-10*peak,
        independent_strengths=raw['max_strength_absolute_error']<1e-10*peak,
        matched_lines=raw['unmatched_groups']==0 and full['transitions']==optimized['transitions'],
        projectors=spans['minimum_principal_overlap']>1-1e-10,
        projector_strengths=max(spans['max_resolved_strength_error'],spans['max_self_block_strength_error'])<1e-10*peak,
        total_thermal_intensity=abs(full['total_intensity']-optimized['total_intensity'])<1e-10*abs(full['total_intensity']),
    )
    return checks

if __name__=='__main__':
    import json
    import sys
    from pathlib import Path
    path=Path(sys.argv[1]); record=json.loads(path.read_text())
    record['verification']=verify(record)
    record['passed']=all(record['verification'].values())
    path.write_text(json.dumps(record,indent=2)+'\n')
    print(record['verification'])
