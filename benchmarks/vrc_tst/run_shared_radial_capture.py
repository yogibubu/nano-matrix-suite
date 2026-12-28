"""Resume the approved shared-baseline comparison with unchanged native gates."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
from two_molecular_reactions import host_identity


def run(root):
    host_identity()
    root.mkdir(parents=True, exist_ok=True)
    old = Path('/Users/vincenzobarone/CodexRuns/bane-gram-admissible-20261211')
    data = Path('/Users/vincenzobarone/CodexRuns/bane-generality-20261210')
    drivers = Path(__file__).parent
    proof = root/'reference_regression'
    if not proof.exists():
        shutil.copytree(old/'reference_regression', proof, symlinks=True)
        (proof/'pair_runtime').unlink()
        (proof/'pair_runtime').symlink_to(root/'runtime/src')
    validation = proof/'pair_residual_scan_monotone/validation.json'
    marker = proof/'current_runtime_verified.json'
    if not marker.exists():
        with (proof/'current_runtime.log').open('w') as log:
            subprocess.run([sys.executable, str(proof/'validate_corrected_pair.py')],
                           cwd=proof, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads(validation.read_text())
        if (result['potential_id'] != '4114f737f595a61ec747784cc796dbd3a488895d7e8e4599cd1a22f5963026c6'
                or not result['sample_accuracy_pass'] or not result['derivative_identity_checks_pass']):
            raise ValueError('original reference regression failed')
        marker.write_text(json.dumps(dict(potential_id=result['potential_id'], passed=True)))
    print('Original CH3OH/OH reference verified on current runtime', flush=True)

    def case(name):
        output = root/name; output.mkdir(exist_ok=True)
        source = data/name/'with_fixed_radial_scans'
        baseline = output/'baseline'
        def command(program, *args):
            with (output/(program+'.log')).open('a') as log:
                subprocess.run([sys.executable, '-u', str(drivers/(program+'.py')), *map(str, args)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        try:
            checks = baseline/'checks.json'
            if not checks.exists() or not json.loads(checks.read_text())['passed']:
                command('build_shared_radial_capture', source, old/name/'selected_parent_field.json', baseline)
            # The comparison adapter only binds inputs; fit/checkpoints are native.
            native = output/'native'
            if not (native/'radial_angular/validation.json').exists():
                try:
                    command('compare_radial_gram_capture', data/(name+'.json'), source,
                            baseline/'model.json', native, validation)
                except subprocess.CalledProcessError:
                    if not (native/'radial_angular/validation.json').exists(): raise
                    # An unfiltered preliminary candidate may fail the validator.
            command('audit_gram_training_candidates', native)
            command('select_admissible_gram_capture', data/(name+'.json'), source, native,
                    baseline/'model.json', output/'selected', validation)
            status = dict(completed=True, passed=True)
        except Exception as exc:
            status = dict(completed=True, passed=False, error=str(exc))
        (output/'pipeline_status.json').write_text(json.dumps(status, indent=2)+'\n')
        print(json.dumps(dict(case=name, **status)), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(case, ('h2s_oh', 'syn_vinyl_alcohol_cn')))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('root', type=Path)
    run(p.parse_args().root.resolve())
