"""Run the demonstrated methanol fitting chain verbatim in an isolated replay.

Original algorithms, runtime, E/G roles and finished coefficient checkpoints
are retained. The source archive is never overwritten. The native original
validation program is the acceptance gate, including every Cartesian check.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from two_molecular_reactions import host_identity


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(reference,output):
    host_identity()
    expected=json.loads((reference/'pair_residual_scan_monotone/validation.json').read_text())
    source=reference/'independent_capture/qm_observations.npz'
    if sha(source)!=expected['source_qm_sha256']:
        raise ValueError('demonstrated electronic observations changed')
    for relative,digest in expected['implementation_sha256'].items():
        if sha(reference/relative)!=digest:
            raise ValueError('demonstrated implementation changed: '+relative)
    if output.exists():raise FileExistsError('preserve the previous replay; use an empty output directory')
    output.mkdir(parents=True)
    for name in ('pair_runtime','independent_capture','pair_field_flexible'):
        (output/name).symlink_to(reference/name,target_is_directory=True)
    shutil.copytree(reference/'pair_residual_all_pairs',output/'pair_residual_all_pairs')
    # These are byte-for-byte copies of the successful programs, not ports.
    names=('correct_pair_residual.py','complete_pair_scans.py','validate_corrected_pair.py')
    for name in names:shutil.copyfile(reference/name,output/name)
    environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                     VECLIB_MAXIMUM_THREADS='1',PAIR_DISTANCE_CHART='all')
    for name in names:
        with (output/(name+'.log')).open('w') as log:
            subprocess.run([sys.executable,str(output/name)],cwd=output,env=environment,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    actual=json.loads((output/'pair_residual_scan_monotone/validation.json').read_text())
    parent=json.loads((output/'pair_residual_all_pairs/report.json').read_text())
    expected_parent=json.loads((reference/'pair_residual_all_pairs/report.json').read_text())
    model=output/'pair_residual_scan_monotone/model.json'
    checks=dict(parent_potential_id_identical=parent['potential_id']==expected_parent['potential_id'],
        final_potential_id_identical=actual['potential_id']==expected['potential_id'],
        model_bytes_identical=sha(model)==sha(reference/'pair_residual_scan_monotone/model.json'),
        observations_unchanged=sha(source)==expected['source_qm_sha256'],
        all_43_controls_pass=actual['validation_count']==43 and actual['sample_accuracy_pass'],
        original_derivative_checks_pass=actual['derivative_identity_checks_pass'])
    report=dict(schema='matrix.vrc.demonstrated-methanol-replay.v1',checks=checks,
        passed=all(checks.values()),training_count=actual['training_count'],
        control_count=actual['validation_count'],control_max_energy_hartree=actual['validation_E'],
        control_max_projected_gradient_au=actual['validation_G'],
        maximum_cartesian_derivative_discrepancy_au=actual['derivative_identity_checks']['cartesian_fd_max'],
        potential_id=actual['potential_id'],source_sha256=sha(source),
        original_program_sha256={name:sha(reference/name) for name in names},
        source_archive_modified=False,new_electronic_points=0,
        new_coefficient_search=False,physical_domain_qualified=False)
    (output/'demonstrated_replay.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if not report['passed']:raise ValueError('the demonstrated reference was not reproduced')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();replay(args.reference.resolve(),args.output.resolve())
