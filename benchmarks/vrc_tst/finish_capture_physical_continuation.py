"""Rebuild approved radial means and refit the unchanged 672-candidate grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from two_molecular_reactions import host_identity


def run_case(name,root,reference_root,*,source_override=None,expected_control_count=32):
    host_identity()
    from matrix_core import atomic_json_write,sha256_file
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    from build_shared_radial_capture import build
    from compare_radial_gram_capture import run as compare
    from audit_gram_training_candidates import run as audit
    from select_admissible_gram_capture import run as select
    target=root/name
    deadline=time.monotonic()+43200
    while not (target/'result.json').exists():
        if time.monotonic()>deadline:raise RuntimeError('physical result not available; saved optimizer checkpoint retained')
        time.sleep(10)
    source=(Path(source_override) if source_override is not None else
        Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')/name/'with_fixed_radial_scans')
    case=source.parent.parent/(name+'.json')
    old=Path('/Users/vincenzobarone/CodexRuns/bane-gram-admissible-20261211')/name/'selected_parent_field.json'
    template=PairResidualInteraction.from_dict(json.loads(old.read_text()))
    mean=MappedExpPEGaussianModel.from_dict(json.loads((target/'physical_field.json').read_text()))
    template.pair.parent.pair=mean
    if np.any(template.pair.parent.residual.coefficients!=0):raise ValueError('physical mean template has a nonzero residual')
    template_path=target/'new_mean_radial_template.json'
    atomic_json_write(template_path,template.to_dict(),allow_nan=False)
    baseline=target/'baseline'
    if not (baseline/'checks.json').exists():
        build(source,template_path,baseline,radial_continuation='quintic-c2')
    if not json.loads((baseline/'checks.json').read_text())['passed']:
        raise ValueError('rebuilt radial mean failed derivative checks')
    stages=dict(physical_result_sha256=sha256_file(target/'result.json'),
        physical_field_sha256=sha256_file(target/'physical_field.json'),
        baseline_sha256=sha256_file(baseline/'model.json'),
        original_angular_metric_frozen=True,radial_width_fractions=[.015,.03,.06,.12,.25,.5,1.],
        all_other_grids_unchanged=True,acquired_parent_knots_included=True,new_qm_points=0)
    atomic_json_write(target/'continuation_pipeline.json',stages,allow_nan=False)
    proof=reference_root/'reference_regression/pair_residual_scan_monotone/validation.json'
    native=target/'native'
    if not (native/'radial_angular/validation.json').exists():
        try:
            compare(case,source,baseline/'model.json',native,proof,include_acquired_knots=True,
                radial_width_fractions=[.015,.03,.06,.12,.25,.5,1.],expected_control_count=expected_control_count)
        except RuntimeError:
            if not (native/'radial_angular/validation.json').exists():raise
    if not (native/'radial_angular/training_audit/summary.json').exists():audit(native)
    try:
        select(case,source,native,baseline/'model.json',target/'selected',proof,include_acquired_knots=True,expected_control_count=expected_control_count)
        status=dict(completed=True,passed=True)
    except (RuntimeError,ValueError) as exc:
        status=dict(completed=True,passed=False,error=str(exc))
    atomic_json_write(target/'pipeline_status.json',status,allow_nan=False)
    print(json.dumps(dict(case=name,stage='pipeline_complete',**status)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('reference_root',type=Path)
    a=p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda name:run_case(name,a.root.resolve(),a.reference_root.resolve()),('h2s_oh','syn_vinyl_alcohol_cn')))
